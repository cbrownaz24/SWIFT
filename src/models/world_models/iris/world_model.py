"""IRIS baseline world-model backbone.

This is the original IRIS world model — a single causal transformer over
interleaved (obs, action) tokens — adapted to the shared
:class:`WorldModelBase` interface. The underlying architecture is
unchanged; only thin wrapper methods for the unified generation API have
been added.
"""
from dataclasses import dataclass
from typing import Any, Optional, Tuple

from einops import rearrange
import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.distributions.categorical import Categorical

from dataset import Batch
from models.kv_caching import KeysValues
from models.slicer import Embedder, Head
from models.tokenizer import Tokenizer
from models.world_models.base import WorldModelBase, WorldModelOutput
from utils import init_weights, LossWithIntermediateLosses

from .transformer import Transformer, TransformerConfig


@dataclass
class IrisCache:
    """Thin wrapper around a KeysValues object + stored initial obs tokens."""
    kv: KeysValues
    num_observations_tokens: int
    initial_obs_tokens: Optional[torch.LongTensor] = None


class WorldModel(WorldModelBase):
    def __init__(self, obs_vocab_size: int, act_vocab_size: int, config: TransformerConfig) -> None:
        super().__init__()
        self.obs_vocab_size, self.act_vocab_size = obs_vocab_size, act_vocab_size
        self.config = config
        self.transformer = Transformer(config)

        all_but_last_obs_tokens_pattern = torch.ones(config.tokens_per_block)
        all_but_last_obs_tokens_pattern[-2] = 0
        act_tokens_pattern = torch.zeros(self.config.tokens_per_block)
        act_tokens_pattern[-1] = 1
        obs_tokens_pattern = 1 - act_tokens_pattern

        self.pos_emb = nn.Embedding(config.max_tokens, config.embed_dim)

        self.embedder = Embedder(
            max_blocks=config.max_blocks,
            block_masks=[act_tokens_pattern, obs_tokens_pattern],
            embedding_tables=nn.ModuleList([nn.Embedding(act_vocab_size, config.embed_dim), nn.Embedding(obs_vocab_size, config.embed_dim)])
        )

        self.head_observations = Head(
            max_blocks=config.max_blocks,
            block_mask=all_but_last_obs_tokens_pattern,
            head_module=nn.Sequential(
                nn.Linear(config.embed_dim, config.embed_dim),
                nn.ReLU(),
                nn.Linear(config.embed_dim, obs_vocab_size)
            )
        )

        self.head_rewards = Head(
            max_blocks=config.max_blocks,
            block_mask=act_tokens_pattern,
            head_module=nn.Sequential(
                nn.Linear(config.embed_dim, config.embed_dim),
                nn.ReLU(),
                nn.Linear(config.embed_dim, 3)
            )
        )

        self.head_ends = Head(
            max_blocks=config.max_blocks,
            block_mask=act_tokens_pattern,
            head_module=nn.Sequential(
                nn.Linear(config.embed_dim, config.embed_dim),
                nn.ReLU(),
                nn.Linear(config.embed_dim, 2)
            )
        )

        self.apply(init_weights)

    def forward(self, tokens: torch.LongTensor, past_keys_values: Optional[KeysValues] = None) -> WorldModelOutput:
        num_steps = tokens.size(1)  # (B, T)
        assert num_steps <= self.config.max_tokens
        prev_steps = 0 if past_keys_values is None else past_keys_values.size

        sequences = self.embedder(tokens, num_steps, prev_steps) + self.pos_emb(prev_steps + torch.arange(num_steps, device=tokens.device))

        x = self.transformer(sequences, past_keys_values)

        logits_observations = self.head_observations(x, num_steps=num_steps, prev_steps=prev_steps)
        logits_rewards = self.head_rewards(x, num_steps=num_steps, prev_steps=prev_steps)
        logits_ends = self.head_ends(x, num_steps=num_steps, prev_steps=prev_steps)

        return WorldModelOutput(x, logits_observations, logits_rewards, logits_ends)

    def compute_loss(self, batch: Batch, tokenizer: Tokenizer, **kwargs: Any) -> LossWithIntermediateLosses:
        with torch.no_grad():
            obs_tokens = tokenizer.encode(batch['observations'], should_preprocess=True).tokens  # (BL, K)

        act_tokens = rearrange(batch['actions'], 'b l -> b l 1')
        tokens = rearrange(torch.cat((obs_tokens, act_tokens), dim=2), 'b l k1 -> b (l k1)')  # (B, L(K+1))

        outputs = self(tokens)

        labels_observations, labels_rewards, labels_ends = self.compute_labels_world_model(obs_tokens, batch['rewards'], batch['ends'], batch['mask_padding'])

        logits_observations = rearrange(outputs.logits_observations[:, :-1], 'b t o -> (b t) o')
        loss_obs = F.cross_entropy(logits_observations, labels_observations)
        loss_rewards = F.cross_entropy(rearrange(outputs.logits_rewards, 'b t e -> (b t) e'), labels_rewards)
        loss_ends = F.cross_entropy(rearrange(outputs.logits_ends, 'b t e -> (b t) e'), labels_ends)

        return LossWithIntermediateLosses(loss_obs=loss_obs, loss_rewards=loss_rewards, loss_ends=loss_ends)

    def compute_labels_world_model(self, obs_tokens: torch.Tensor, rewards: torch.Tensor, ends: torch.Tensor, mask_padding: torch.BoolTensor) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
        assert torch.all(ends.sum(dim=1) <= 1)  # at most 1 done
        mask_fill = torch.logical_not(mask_padding)
        labels_observations = rearrange(obs_tokens.masked_fill(mask_fill.unsqueeze(-1).expand_as(obs_tokens), -100), 'b t k -> b (t k)')[:, 1:]
        labels_rewards = (rewards.sign() + 1).masked_fill(mask_fill, -100).long()  # Rewards clipped to {-1, 0, 1}
        labels_ends = ends.masked_fill(mask_fill, -100)
        return labels_observations.reshape(-1), labels_rewards.reshape(-1), labels_ends.reshape(-1)

    # ------------------------------------------------------------------
    # Unified generation API — wrappers around the existing KV-cache flow.
    # Called by WorldModelEnv; semantics match the original iris code path.
    # ------------------------------------------------------------------

    def generate_empty_cache(self, n: int) -> IrisCache:
        kv = self.transformer.generate_empty_keys_values(n=n, max_tokens=self.config.max_tokens)
        # tokens_per_block = K + 1 (K obs tokens + 1 action token)
        return IrisCache(kv=kv, num_observations_tokens=self.config.tokens_per_block - 1)

    def reset_cache_with_obs(self, obs_tokens: torch.LongTensor, cache: IrisCache) -> None:
        cache.kv.reset()
        _ = self(obs_tokens, past_keys_values=cache.kv)
        cache.initial_obs_tokens = obs_tokens

    def cache_needs_refresh(self, cache: IrisCache) -> bool:
        # Need room for: 1 action token + K obs tokens on the next step.
        num_passes = 1 + cache.num_observations_tokens
        return cache.kv.size + num_passes > self.config.max_tokens

    @torch.no_grad()
    def teacher_force_block(
        self,
        next_obs_tokens: torch.LongTensor,
        action: torch.LongTensor,
        cache: IrisCache,
    ) -> None:
        # Append (action, next_obs) to the KV cache in one forward pass.
        B = next_obs_tokens.shape[0]
        seq = torch.cat([
            action.reshape(B, 1),
            next_obs_tokens.reshape(B, -1),
        ], dim=1)
        self(seq, past_keys_values=cache.kv)
        cache.initial_obs_tokens = next_obs_tokens

    @torch.no_grad()
    def generate_next_block(
        self,
        action: torch.LongTensor,
        cache: IrisCache,
    ) -> Tuple[torch.LongTensor, torch.FloatTensor, torch.FloatTensor, torch.FloatTensor]:
        K = cache.num_observations_tokens
        token = action.reshape(-1, 1)  # (B, 1)

        obs_tokens = []
        obs_logits = []
        logits_rewards = None
        logits_ends = None

        for k in range(1 + K):
            outputs = self(token, past_keys_values=cache.kv)
            if k == 0:
                logits_rewards = outputs.logits_rewards  # (B, 1, 3)
                logits_ends = outputs.logits_ends        # (B, 1, 2)
            if k < K:
                obs_logits.append(outputs.logits_observations)  # (B, 1, vocab)
                token = Categorical(logits=outputs.logits_observations).sample()  # (B, 1)
                obs_tokens.append(token)

        sampled_obs = torch.cat(obs_tokens, dim=1)       # (B, K)
        stacked_logits = torch.cat(obs_logits, dim=1)    # (B, K, vocab)
        return sampled_obs, stacked_logits, logits_rewards.squeeze(1), logits_ends.squeeze(1)

    # Note: iris does not override ``register_attention_capture``. Attention
    # inspection across the K+1 autoregressive per-token forward passes is
    # not analogous to swift's single-pass decoder attention, so analysis
    # scripts get the no-op base handle and skip attention plots for iris.
