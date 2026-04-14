"""Shared interface and dataclasses for world-model backbones.

Every backbone dropped under ``src/models/world_models/<name>/`` must
subclass :class:`WorldModelBase` so that :class:`WorldModelEnv`, the
trainer, and the actor-critic can interact with it uniformly.
"""
from __future__ import annotations

from abc import abstractmethod
from dataclasses import dataclass
from typing import Any, List, Optional, Tuple

import torch
import torch.nn as nn

from dataset import Batch
from models.tokenizer import Tokenizer
from utils import LossWithIntermediateLosses


class AttentionCapture:
    """Handle returned by :meth:`WorldModelBase.register_attention_capture`.

    Subclasses of :class:`WorldModelBase` that want to expose decoder / transformer
    attention weights to analysis scripts should return a concrete implementation.
    The default (no-op) handle produced by the base class is used by backbones
    that don't support inspection.
    """

    def step(self) -> None:
        """Called after each generate_next_block to finalize one rollout step."""

    def finalize(self) -> Optional[dict]:
        """Return aggregated attention data (or None if unsupported)."""
        return None

    def close(self) -> None:
        """Remove any registered hooks."""


@dataclass
class WorldModelOutput:
    output_sequence: torch.FloatTensor
    logits_observations: torch.FloatTensor
    logits_rewards: torch.FloatTensor
    logits_ends: torch.FloatTensor


class WorldModelBase(nn.Module):
    """Abstract world model.

    The constructor signature and method contracts below are the single
    pluggability boundary between the trainer / env / actor-critic and any
    concrete backbone (IRIS, swift, …).
    """

    obs_vocab_size: int
    act_vocab_size: int
    config: Any  # backbone-specific config dataclass

    def __repr__(self) -> str:
        return "world_model"

    # ---- training -----------------------------------------------------
    @abstractmethod
    def forward(self, tokens: torch.LongTensor) -> WorldModelOutput: ...

    @abstractmethod
    def compute_loss(self, batch: Batch, tokenizer: Tokenizer, **kwargs: Any) -> LossWithIntermediateLosses: ...

    # ---- generation (used by WorldModelEnv) ---------------------------
    @abstractmethod
    def generate_empty_cache(self, n: int) -> Any: ...

    @abstractmethod
    def reset_cache_with_obs(self, obs_tokens: torch.LongTensor, cache: Any) -> None:
        """Prime ``cache`` with the initial observation tokens (B, K)."""

    @abstractmethod
    def generate_next_block(
        self,
        action: torch.LongTensor,
        cache: Any,
    ) -> Tuple[torch.LongTensor, torch.FloatTensor, torch.FloatTensor, torch.FloatTensor]:
        """Advance by one block.

        Returns
        -------
        obs_tokens : (B, K) long — sampled next-frame tokens
        logits_observations : (B, K, obs_vocab) float — logits the obs tokens were sampled from
        logits_rewards : (B, 3) float
        logits_ends : (B, 2) float
        """

    @abstractmethod
    def cache_needs_refresh(self, cache: Any) -> bool:
        """True iff ``cache`` is full and must be rebuilt before the next step."""

    @abstractmethod
    def teacher_force_block(
        self,
        next_obs_tokens: torch.LongTensor,
        action: torch.LongTensor,
        cache: Any,
    ) -> None:
        """Advance ``cache`` by one block using a ground-truth next frame.

        Semantics: the cache is currently "looking at" some frame F. This
        call commits ``(F, action)`` to the cache's history and leaves the
        cache primed with ``next_obs_tokens`` as the new F. No sampling is
        performed — it is the teacher-forcing counterpart of
        ``generate_next_block``.

        Used by analysis / rollout scripts that want to burn in a prefix of
        ground-truth frames before starting autoregressive prediction.
        """

    # ---- analysis (optional) ------------------------------------------
    def register_attention_capture(self) -> AttentionCapture:
        """Install hooks to record attention weights during subsequent rollouts.

        Default: returns a no-op handle. Backbones with an introspectable
        attention stack should override this.
        """
        return AttentionCapture()
