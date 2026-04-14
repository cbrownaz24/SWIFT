"""Swift world-model backbone.

Mini-transformer-encoder (CLS tokens) + STU temporal backbone + decoder
transformer. Architecture unchanged from the standalone swift/ project —
only the class now subclasses :class:`WorldModelBase` and reuses the
shared :class:`WorldModelOutput`.
"""
from typing import Any, Optional, Tuple

from einops import rearrange
import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.distributions.categorical import Categorical

from dataset import Batch
from models.tokenizer import Tokenizer
from models.world_models.base import AttentionCapture, WorldModelBase, WorldModelOutput
from utils import init_weights, LossWithIntermediateLosses

from .transformer import TransformerConfig, MiniTransformerEncoder, DecoderTransformer
from .stu import STUBackbone


class STUCache:
    """Cache for incremental generation with the mini-transformer + STU architecture."""

    def __init__(self, n: int, max_blocks: int, stu_input_dim: int,
                 tokens_per_block: int, embed_dim: int, num_obs_tokens: int,
                 device: torch.device) -> None:
        self.n = n
        self.max_blocks = max_blocks
        self.tokens_per_block = tokens_per_block
        self.device = device

        self.block_inputs = torch.zeros(n, max_blocks, stu_input_dim, device=device)
        self.num_blocks = 0

        self.pending_obs_enc: Optional[torch.Tensor] = None   # (B, num_cls * embed_dim)
        self.pending_obs_emb: Optional[torch.Tensor] = None   # (B, K, embed_dim)

    @property
    def size(self) -> int:
        return self.num_blocks * self.tokens_per_block

    def reset(self) -> None:
        self.block_inputs.zero_()
        self.num_blocks = 0
        self.pending_obs_enc = None
        self.pending_obs_emb = None

    def prune(self, mask: np.ndarray) -> None:
        self.block_inputs = self.block_inputs[mask]
        self.n = self.block_inputs.shape[0]
        if self.pending_obs_enc is not None:
            self.pending_obs_enc = self.pending_obs_enc[mask]
        if self.pending_obs_emb is not None:
            self.pending_obs_emb = self.pending_obs_emb[mask]

    def add_block(self, block_vec: torch.Tensor) -> None:
        self.block_inputs[:, self.num_blocks] = block_vec
        self.num_blocks += 1


class WorldModel(WorldModelBase):
    def __init__(self, obs_vocab_size: int, act_vocab_size: int, config: TransformerConfig) -> None:
        super().__init__()
        self.obs_vocab_size, self.act_vocab_size = obs_vocab_size, act_vocab_size
        self.config = config

        K = config.tokens_per_block - 1
        self.num_obs_tokens = K
        d = config.embed_dim
        d_in = config.stu_input_dim
        d_out = config.stu_output_dim

        self.obs_embed = nn.Embedding(obs_vocab_size, d)

        self.mini_encoder = MiniTransformerEncoder(
            num_layers=config.num_encoder_layers,
            num_heads=config.num_encoder_heads,
            embed_dim=d,
            num_obs_tokens=K,
            num_cls_tokens=config.num_cls_tokens,
            dropout=config.attn_pdrop,
        )

        mlp_in_dim = config.num_cls_tokens * d + act_vocab_size
        self.mlp_in = nn.Sequential(
            nn.Linear(mlp_in_dim, d_in),
            nn.GELU(),
            nn.Linear(d_in, d_in),
        )

        self.stu = STUBackbone(
            d_in=d_in,
            d_out=d_out,
            num_layers=config.num_stu_layers,
            num_filters=config.num_filters,
            max_seq_len=config.max_blocks,
        )

        self.mlp_out = nn.Sequential(
            nn.Linear(d_out, d_out),
            nn.GELU(),
            nn.Linear(d_out, d),
        )

        self.act_embed = nn.Embedding(act_vocab_size, d)

        self.decoder = DecoderTransformer(
            num_layers=config.num_decoder_layers,
            num_heads=config.num_decoder_heads,
            embed_dim=d,
            num_tokens=K + 2,
            dropout=config.attn_pdrop,
        )

        self.head_observations = nn.Sequential(
            nn.Linear(d, d),
            nn.ReLU(),
            nn.Linear(d, obs_vocab_size),
        )
        self.head_rewards = nn.Sequential(
            nn.Linear(d, d),
            nn.ReLU(),
            nn.Linear(d, 3),
        )
        self.head_ends = nn.Sequential(
            nn.Linear(d, d),
            nn.ReLU(),
            nn.Linear(d, 2),
        )

        self.apply(init_weights)

    # ------------------------------------------------------------------
    # Internal helpers
    # ------------------------------------------------------------------

    def _embed_and_project_obs(self, obs_tokens: torch.LongTensor) -> torch.Tensor:
        return self.obs_embed(obs_tokens)

    def _encode_obs(self, obs_emb: torch.Tensor) -> torch.Tensor:
        cls = self.mini_encoder(obs_emb)
        return cls.flatten(1)

    def _encode_obs_batched(self, obs_emb: torch.Tensor) -> torch.Tensor:
        B, L, K, E = obs_emb.shape
        cls = self.mini_encoder(obs_emb.reshape(B * L, K, E))
        return cls.flatten(1).view(B, L, -1)

    def _build_block_inputs(self, obs_enc: torch.Tensor, act_tokens: torch.LongTensor) -> torch.Tensor:
        act_onehot = F.one_hot(act_tokens, self.act_vocab_size).float()
        block_input = torch.cat([obs_enc, act_onehot], dim=-1)
        return self.mlp_in(block_input)

    def _decode(self, obs_emb: torch.Tensor, temporal: torch.Tensor,
                act_tokens: torch.LongTensor) -> tuple:
        B, L, K, E = obs_emb.shape
        act_emb = self.act_embed(act_tokens)
        obs_flat = obs_emb.reshape(B * L, K, E)
        temp_flat = temporal.reshape(B * L, 1, E)
        act_flat = act_emb.reshape(B * L, 1, E)
        dec_in = torch.cat([obs_flat, temp_flat, act_flat], dim=1)
        dec_out = self.decoder(dec_in)
        obs_decoded = dec_out[:, :K].view(B, L, K, E)
        logits_obs = self.head_observations(obs_decoded)
        pooled = obs_decoded.mean(dim=2)
        logits_rew = self.head_rewards(pooled)
        logits_end = self.head_ends(pooled)
        return logits_obs, logits_rew, logits_end

    # ------------------------------------------------------------------
    # Training forward
    # ------------------------------------------------------------------

    def forward(self, tokens: torch.LongTensor) -> WorldModelOutput:
        B, T = tokens.shape
        tpb = self.config.tokens_per_block
        L = T // tpb
        K = self.num_obs_tokens

        block_tokens = tokens.view(B, L, tpb)
        obs_tokens = block_tokens[:, :, :K]
        act_tokens = block_tokens[:, :, K]

        obs_emb = self._embed_and_project_obs(obs_tokens)
        obs_enc = self._encode_obs_batched(obs_emb)
        block_vec = self._build_block_inputs(obs_enc, act_tokens)
        stu_out = self.stu(block_vec)
        temporal = self.mlp_out(stu_out)

        logits_obs, logits_rew, logits_end = self._decode(obs_emb, temporal, act_tokens)
        return WorldModelOutput(temporal, logits_obs, logits_rew, logits_end)

    # ------------------------------------------------------------------
    # Loss
    # ------------------------------------------------------------------

    def compute_loss(self, batch: Batch, tokenizer: Tokenizer, **kwargs: Any) -> LossWithIntermediateLosses:
        with torch.no_grad():
            obs_tokens = tokenizer.encode(batch['observations'], should_preprocess=True).tokens  # (B, L, K)

        act_tokens = rearrange(batch['actions'], 'b l -> b l 1')
        tokens = rearrange(torch.cat((obs_tokens, act_tokens), dim=2), 'b l k1 -> b (l k1)')

        outputs = self(tokens)

        mask_padding = batch['mask_padding']
        mask_fill = torch.logical_not(mask_padding)

        pred_obs = outputs.logits_observations[:, :-1]
        target_obs = obs_tokens[:, 1:]

        valid = (mask_padding[:, :-1] & mask_padding[:, 1:]).unsqueeze(-1).expand_as(target_obs)
        target_obs_masked = target_obs.clone()
        target_obs_masked[~valid] = -100

        loss_obs = F.cross_entropy(
            pred_obs.reshape(-1, self.obs_vocab_size),
            target_obs_masked.reshape(-1),
        )

        labels_rewards = (batch['rewards'].sign() + 1).masked_fill(mask_fill, -100).long()
        loss_rewards = F.cross_entropy(
            outputs.logits_rewards.reshape(-1, 3),
            labels_rewards.reshape(-1),
        )

        labels_ends = batch['ends'].masked_fill(mask_fill, -100).long()
        loss_ends = F.cross_entropy(
            outputs.logits_ends.reshape(-1, 2),
            labels_ends.reshape(-1),
        )

        return LossWithIntermediateLosses(loss_obs=loss_obs, loss_rewards=loss_rewards, loss_ends=loss_ends)

    # ------------------------------------------------------------------
    # Unified generation API
    # ------------------------------------------------------------------

    def generate_empty_cache(self, n: int) -> STUCache:
        device = next(self.parameters()).device
        return STUCache(n, self.config.max_blocks, self.config.stu_input_dim,
                        self.config.tokens_per_block, self.config.embed_dim,
                        self.num_obs_tokens, device)

    def _encode_and_store_obs(self, obs_tokens: torch.LongTensor, cache: STUCache) -> None:
        obs_emb = self._embed_and_project_obs(obs_tokens)
        cache.pending_obs_emb = obs_emb
        cache.pending_obs_enc = self._encode_obs(obs_emb)

    def reset_cache_with_obs(self, obs_tokens: torch.LongTensor, cache: STUCache) -> None:
        cache.reset()
        self._encode_and_store_obs(obs_tokens, cache)

    def cache_needs_refresh(self, cache: STUCache) -> bool:
        return cache.num_blocks >= self.config.max_blocks

    @torch.no_grad()
    def teacher_force_block(
        self,
        next_obs_tokens: torch.LongTensor,
        action: torch.LongTensor,
        cache: STUCache,
    ) -> None:
        # Commit a block using whatever is currently pending (interpreted as
        # the ground-truth "current frame") + the given action, then prime
        # pending with the provided ground-truth next frame.
        assert cache.pending_obs_enc is not None, \
            "teacher_force_block requires the cache to be primed — call reset_cache_with_obs first"
        act = action.view(-1).unsqueeze(1)
        obs_enc = cache.pending_obs_enc.unsqueeze(1)
        block_vec = self._build_block_inputs(obs_enc, act).squeeze(1)
        cache.add_block(block_vec)
        self._encode_and_store_obs(next_obs_tokens, cache)

    @torch.no_grad()
    def generate_next_block(
        self,
        action: torch.LongTensor,
        cache: STUCache,
    ) -> Tuple[torch.LongTensor, torch.FloatTensor, torch.FloatTensor, torch.FloatTensor]:
        action = action.view(-1)

        obs_enc = cache.pending_obs_enc.unsqueeze(1)
        act_tokens = action.unsqueeze(1)
        block_vec = self._build_block_inputs(obs_enc, act_tokens).squeeze(1)

        cache.add_block(block_vec)

        stu_input = cache.block_inputs[:, :cache.num_blocks]
        stu_out = self.stu(stu_input)
        last_stu = stu_out[:, -1:]
        temporal = self.mlp_out(last_stu)

        obs_emb = cache.pending_obs_emb.unsqueeze(1)
        logits_obs, logits_rew, logits_end = self._decode(obs_emb, temporal, act_tokens)

        obs_logits = logits_obs.squeeze(1)                          # (B, K, obs_vocab)
        sampled_obs = Categorical(logits=obs_logits).sample()       # (B, K)
        self._encode_and_store_obs(sampled_obs, cache)

        return sampled_obs, obs_logits, logits_rew.squeeze(1), logits_end.squeeze(1)

    # ---- attention inspection -----------------------------------------
    def register_attention_capture(self) -> AttentionCapture:
        return _SwiftAttentionCapture(self.decoder, self.num_obs_tokens)


class _SwiftAttentionCapture(AttentionCapture):
    """Hook-based capture of decoder self-attention weights.

    The decoder input is ``[obs_tokens(K), temporal(1), action(1)]`` = ``K+2``
    tokens. We record the post-softmax attention matrix from each decoder
    layer after every generation step. Aggregates to:

    - ``obs_to_temporal``: (steps, num_layers, num_heads) mean attention from
      obs query positions (0..K-1) to the temporal key position (K).
    - ``mean_matrix``: (K+2, K+2) matrix averaged over all steps, layers,
      heads, queries.
    """

    def __init__(self, decoder, num_obs_tokens: int) -> None:
        import numpy as _np
        self._np = _np
        self._K = num_obs_tokens
        self._per_step_layers: list = []
        self._buf: list = []
        self._hooks = []
        for block in decoder.blocks:
            self._hooks.append(block.attn.register_forward_hook(self._hook))

    def _hook(self, module, inputs, output):
        # Re-derive attention from q, k (matches SelfAttention.forward).
        x = inputs[0]
        B, T, C = x.shape
        nh = module.num_heads
        hd = module.head_dim
        qkv = module.qkv(x).reshape(B, T, 3, nh, hd).permute(2, 0, 3, 1, 4)
        q, k = qkv[0], qkv[1]
        att = (q @ k.transpose(-2, -1)) * ((hd) ** -0.5)
        att = torch.softmax(att, dim=-1)  # (B, nh, T, T)
        self._buf.append(att.detach().cpu())

    def step(self) -> None:
        if self._buf:
            self._per_step_layers.append(self._buf)
            self._buf = []

    def finalize(self):
        if not self._per_step_layers:
            return None
        np = self._np
        K = self._K

        obs_to_temporal = []  # (steps, layers, heads)
        mean_matrices = []
        for layers in self._per_step_layers:
            layer_rows = []
            for att in layers:
                # att: (1, nh, K+2, K+2)
                obs_to_temp = att[0, :, :K, K].mean(dim=-1)  # (nh,)
                layer_rows.append(obs_to_temp.numpy())
                mean_matrices.append(att[0].mean(dim=0).numpy())
            obs_to_temporal.append(np.stack(layer_rows))

        return {
            'obs_to_temporal': np.array(obs_to_temporal),
            'mean_matrix': np.mean(mean_matrices, axis=0),
        }

    def close(self) -> None:
        for h in self._hooks:
            h.remove()
        self._hooks.clear()
