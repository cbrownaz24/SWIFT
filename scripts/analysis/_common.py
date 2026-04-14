"""Shared helpers for the analysis scripts.

Everything that depends on unified's ``src/`` layout lives here so the
individual scripts stay focused on their task.

Key design points:

* **Snapshot isolation** — every trained run contains its own ``src/`` copy
  (written by ``Trainer.__init__``). We load that snapshot via
  :func:`model_context`, so analysis keeps working even if you later evolve
  the framework.
* **Backbone-agnostic** — we rely only on the unified world-model interface
  (``generate_next_block``, ``reset_cache_with_obs``, ``cache_needs_refresh``)
  and on ``build_world_model`` for construction. No isinstance checks, no
  per-backbone branching in the rollout loop.
* **Run discovery** — a "run" is any directory containing both
  ``checkpoints/last.pt`` and ``config/trainer.yaml``. Metadata (game,
  backbone name, max_blocks, seed, label) is pulled from the snapshot
  config, not from folder-name conventions.
"""
from __future__ import annotations

import sys
from collections import OrderedDict
from contextlib import contextmanager
from dataclasses import dataclass
from pathlib import Path
from typing import Iterator, List, Optional

import yaml

# Modules that register irreversible global state (meta kernels, caches) and
# must not be evicted when a snapshot context exits.
_KEEP_PREFIXES = (
    'torch', 'torchvision', 'numpy', 'PIL', 'einops', 'cv2', 'yaml',
    'hydra', 'omegaconf', 'matplotlib',
)


@contextmanager
def model_context(src_dir: Path) -> Iterator[None]:
    """Temporarily expose ``src_dir`` on ``sys.path``.

    On exit, every module imported under this context is removed from
    ``sys.modules`` so a subsequent context (different run folder) re-imports
    against its own snapshot. Modules listed in ``_KEEP_PREFIXES`` are left
    alone because re-importing them would fail or corrupt global state.
    """
    src_dir = str(Path(src_dir).resolve())
    saved_path = sys.path[:]
    saved_modules = set(sys.modules.keys())
    sys.path.insert(0, src_dir)
    try:
        yield
    finally:
        for mod_name in set(sys.modules.keys()) - saved_modules:
            if not any(mod_name.startswith(p) for p in _KEEP_PREFIXES):
                sys.modules.pop(mod_name, None)
        sys.path[:] = saved_path


def extract_state_dict(state_dict: dict, module_name: str) -> OrderedDict:
    prefix = module_name + '.'
    return OrderedDict(
        (k[len(prefix):], v) for k, v in state_dict.items() if k.startswith(prefix)
    )


# --------------------------------------------------------------------------
# Run metadata
# --------------------------------------------------------------------------

@dataclass
class RunInfo:
    """Metadata about a single training run, read from its snapshot config."""
    path: Path
    game: str                 # e.g. "BreakoutNoFrameskip-v4" or a short alias
    backbone: str             # last package component of cfg.world_model.backbone
    max_blocks: int
    seed: Optional[int]
    label: str                # human-readable label for plot legends
    wandb_name: Optional[str]

    @property
    def short_game(self) -> str:
        """Lowercased game id with 'NoFrameskip-v4' stripped, for output paths."""
        g = self.game.replace('NoFrameskip-v4', '').replace('-v4', '')
        return g.lower()


def _backbone_short_name(backbone_target: str) -> str:
    """``models.world_models.swift.WorldModel`` -> ``swift``."""
    parts = backbone_target.split('.')
    # Walk back past trailing class names to the package component.
    for p in reversed(parts[:-1]):
        if p not in ('world_model',):
            return p
    return parts[-1]


def read_run_info(run_dir: Path) -> RunInfo:
    cfg_path = run_dir / 'config' / 'trainer.yaml'
    if not cfg_path.is_file():
        raise FileNotFoundError(f"no config/trainer.yaml under {run_dir}")
    with cfg_path.open() as f:
        cfg = yaml.safe_load(f)

    wm_cfg = cfg.get('world_model', {})
    if 'backbone' not in wm_cfg or 'config' not in wm_cfg:
        raise ValueError(
            f"{cfg_path} does not look like a unified run (missing "
            f"world_model.backbone / world_model.config). Scripts require "
            f"the unified/ layout."
        )
    backbone = _backbone_short_name(wm_cfg['backbone'])
    max_blocks = int(wm_cfg['config']['max_blocks'])
    game = cfg.get('env', {}).get('train', {}).get('id', 'unknown')
    seed = cfg.get('common', {}).get('seed', None)
    wandb_name = cfg.get('wandb', {}).get('name', None)

    label = wandb_name or f"{backbone}-b{max_blocks}" + (f"-s{seed}" if seed is not None else "")
    return RunInfo(
        path=run_dir.resolve(),
        game=game,
        backbone=backbone,
        max_blocks=max_blocks,
        seed=seed,
        label=label,
        wandb_name=wandb_name,
    )


def discover_runs(root: Path) -> List[RunInfo]:
    """Return every run directory under ``root`` with a loadable checkpoint."""
    runs: List[RunInfo] = []
    # Accept either a single run directory or a parent of multiple runs.
    candidates: List[Path]
    if (root / 'checkpoints' / 'last.pt').exists():
        candidates = [root]
    else:
        candidates = sorted([
            d for d in root.rglob('checkpoints/last.pt') if d.is_file()
        ])
        candidates = [p.parent.parent for p in candidates]

    for run_dir in candidates:
        try:
            runs.append(read_run_info(run_dir))
        except (FileNotFoundError, ValueError) as e:
            print(f"  skipping {run_dir}: {e}")
    return runs


# --------------------------------------------------------------------------
# Loading checkpoints (tokenizer / world model / actor-critic)
# --------------------------------------------------------------------------

def load_tokenizer(run_dir: Path, device):
    """Load just the tokenizer from a run (for pre-tokenizing observations).

    Expects to be called *inside* a :func:`model_context` covering
    ``run_dir / 'src'``.
    """
    import torch  # local so tests don't require torch at import time
    from models.tokenizer import Tokenizer, Encoder, Decoder, EncoderDecoderConfig

    with (run_dir / 'config' / 'trainer.yaml').open() as f:
        cfg = yaml.safe_load(f)

    enc_cfg = {k: v for k, v in cfg['tokenizer']['encoder']['config'].items()
               if k != '_target_'}
    tokenizer = Tokenizer(
        vocab_size=cfg['tokenizer']['vocab_size'],
        embed_dim=cfg['tokenizer']['embed_dim'],
        encoder=Encoder(EncoderDecoderConfig(**enc_cfg)),
        decoder=Decoder(EncoderDecoderConfig(**enc_cfg)),
        with_lpips=False,
    )

    state_dict = torch.load(
        run_dir / 'checkpoints' / 'last.pt',
        map_location=device,
        weights_only=False,
    )
    tok_sd = {k: v for k, v in extract_state_dict(state_dict, 'tokenizer').items()
              if not k.startswith('lpips')}
    tokenizer.load_state_dict(tok_sd)
    tokenizer.to(device).eval()
    return tokenizer


def load_actor_critic(run_dir: Path, device):
    """Load the actor-critic from a run."""
    import torch
    from models.actor_critic import ActorCritic

    state_dict = torch.load(
        run_dir / 'checkpoints' / 'last.pt',
        map_location=device,
        weights_only=False,
    )
    act_vocab_size = state_dict['actor_critic.actor_linear.weight'].shape[0]
    actor_critic = ActorCritic(act_vocab_size, use_original_obs=False)
    actor_critic.load_state_dict(extract_state_dict(state_dict, 'actor_critic'))
    actor_critic.to(device).eval()
    return actor_critic


def load_world_model(run_dir: Path, device):
    """Load the world model from a run via the unified backbone factory.

    Returns ``(world_model, info)``. Works for **any** backbone registered in
    ``config/world_model/<name>.yaml`` because it routes through
    :func:`build_world_model`.
    """
    import torch
    from hydra.utils import get_class, instantiate
    from omegaconf import OmegaConf

    cfg = OmegaConf.load(run_dir / 'config' / 'trainer.yaml')
    state_dict = torch.load(
        run_dir / 'checkpoints' / 'last.pt',
        map_location=device,
        weights_only=False,
    )
    act_vocab_size = state_dict['actor_critic.actor_linear.weight'].shape[0]
    obs_vocab_size = int(cfg.tokenizer.vocab_size)

    wm_config = instantiate(cfg.world_model.config)
    backbone_cls = get_class(cfg.world_model.backbone)
    world_model = backbone_cls(
        obs_vocab_size=obs_vocab_size,
        act_vocab_size=act_vocab_size,
        config=wm_config,
    )
    world_model.load_state_dict(extract_state_dict(state_dict, 'world_model'))
    world_model.to(device).eval()
    return world_model, wm_config


# --------------------------------------------------------------------------
# Result directory layout
# --------------------------------------------------------------------------

def run_result_dir(results_root: Path, info: RunInfo) -> Path:
    """Stable, filesystem-safe subdirectory for a run's analysis outputs."""
    label = info.wandb_name or info.path.name
    safe = ''.join(c if c.isalnum() or c in ('-', '_') else '_' for c in label)
    return results_root / safe
