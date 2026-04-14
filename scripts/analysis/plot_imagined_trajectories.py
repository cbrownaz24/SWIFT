"""Grid plot comparing imagined rollouts across runs.

Given a reference trajectory (ground truth frames) and one or more unified/
run directories, renders a grid:

    row 0: ground truth frames        (columns: anchor .. anchor + N)
    row 1: run A imagined rollout
    row 2: run B imagined rollout
    ...

Each row conditions the corresponding world model on ``num_blocks`` GT
context frames ending at the anchor, then rolls out autoregressively using
the GT actions. The exact number of context frames is read from each run's
``config/trainer.yaml``, so every backbone gets its full context window.

Example::

    python scripts/analysis/plot_imagined_trajectories.py \\
        --reference reference_trajectories/breakout/traj_0.npz \\
        --runs outputs/run_iris_b20 outputs/run_swift_b50 \\
        --anchor 49 --num-imagined 8 \\
        --out plots/breakout_grid.png
"""
from __future__ import annotations

import argparse
from pathlib import Path
from typing import List

import numpy as np
import torch
import matplotlib.pyplot as plt
from einops import rearrange
from torch.distributions.categorical import Categorical

from _common import load_tokenizer, load_world_model, model_context, read_run_info


@torch.no_grad()
def decode_tokens_to_image(tokenizer, tokens: torch.LongTensor) -> np.ndarray:
    """(1, K) long tokens → (H, W, 3) uint8 image. Assumes K is a perfect square."""
    K = tokens.shape[1]
    h = int(round(K ** 0.5))
    z_q = tokenizer.embedding(tokens)
    z_q = rearrange(z_q, 'b (h w) e -> b e h w', h=h, w=h).contiguous()
    rec = tokenizer.decode(z_q, should_postprocess=True)
    rec = rec.clamp(0, 1).cpu().numpy()[0].transpose(1, 2, 0)
    return (rec * 255).astype(np.uint8)


@torch.no_grad()
def tokenize_obs(tokenizer, observations: np.ndarray, device) -> torch.LongTensor:
    x = torch.from_numpy(observations).float().to(device) / 255.0
    return tokenizer.encode(x, should_preprocess=True).tokens


@torch.no_grad()
def imagine(world_model, wm_config, ctx_tokens, ctx_actions, num_steps: int) -> List[torch.LongTensor]:
    """Burn in on ``ctx_tokens`` (teacher-forced) and roll out ``num_steps`` blocks.

    Fully backbone-agnostic — uses only the unified interface.

    ``ctx_tokens`` : (T_ctx, K) tokens for GT frames (last entry == anchor).
    ``ctx_actions`` : (T_ctx + num_steps,) actions indexed so action[k] is
                      taken at frame k.
    """
    T_ctx = ctx_tokens.size(0)
    cache = world_model.generate_empty_cache(n=1)
    world_model.reset_cache_with_obs(ctx_tokens[0:1], cache)

    # Teacher-force the context window: frames 0..T_ctx-2 → anchor at T_ctx-1.
    for k in range(T_ctx - 1):
        if world_model.cache_needs_refresh(cache):
            cache = world_model.generate_empty_cache(n=1)
            world_model.reset_cache_with_obs(ctx_tokens[k:k + 1], cache)
        world_model.teacher_force_block(
            next_obs_tokens=ctx_tokens[k + 1:k + 2],
            action=ctx_actions[k].reshape(1),
            cache=cache,
        )
    # Cache is now primed with the anchor frame (ctx_tokens[T_ctx-1]).

    obs_tokens = ctx_tokens[T_ctx - 1:T_ctx]
    imagined: List[torch.LongTensor] = []
    for step in range(num_steps):
        a_idx = T_ctx - 1 + step
        if world_model.cache_needs_refresh(cache):
            cache = world_model.generate_empty_cache(n=1)
            world_model.reset_cache_with_obs(obs_tokens, cache)
        sampled_obs, _, _, _ = world_model.generate_next_block(
            ctx_actions[a_idx].reshape(1), cache,
        )
        imagined.append(sampled_obs)
        obs_tokens = sampled_obs
    return imagined


def build_row(run_dir: Path, reference_obs: np.ndarray, reference_actions: np.ndarray,
              anchor: int, num_imagined: int, device) -> List[np.ndarray]:
    info = read_run_info(run_dir)
    num_blocks = info.max_blocks
    if anchor < num_blocks - 1:
        raise ValueError(f"anchor={anchor} too small for max_blocks={num_blocks}")
    if reference_obs.shape[0] < anchor + num_imagined + 1:
        raise ValueError(f"reference trajectory too short ({reference_obs.shape[0]} frames)")

    print(f"  rolling out {info.label} ({run_dir.name})")
    with model_context(run_dir / 'src'):
        tokenizer = load_tokenizer(run_dir, device)
        world_model, wm_config = load_world_model(run_dir, device)

        ctx_start = anchor - num_blocks + 1
        ctx_obs = reference_obs[ctx_start:anchor + 1]
        ctx_tokens = tokenize_obs(tokenizer, ctx_obs, device)
        ctx_actions = torch.from_numpy(
            reference_actions[ctx_start:anchor + num_imagined + 1]
        ).long().to(device)

        imagined = imagine(world_model, wm_config, ctx_tokens, ctx_actions, num_imagined)

        # Column 0 is the shared GT anchor; columns 1..N are imagined frames.
        anchor_img = reference_obs[anchor].transpose(1, 2, 0)
        row = [anchor_img] + [decode_tokens_to_image(tokenizer, tk) for tk in imagined]

        del tokenizer, world_model
        if device.type == 'cuda':
            torch.cuda.empty_cache()
    return row


def plot_grid(rows: List[List[np.ndarray]], row_labels: List[str], title: str, out_path: Path) -> None:
    n_rows = len(rows)
    n_cols = len(rows[0])
    fig, axes = plt.subplots(n_rows, n_cols, figsize=(1.6 * n_cols, 1.7 * n_rows), squeeze=False)
    for r in range(n_rows):
        for c in range(n_cols):
            ax = axes[r, c]
            ax.imshow(rows[r][c])
            ax.set_xticks([])
            ax.set_yticks([])
            for spine in ax.spines.values():
                spine.set_visible(False)
            if c == 0:
                ax.set_ylabel(row_labels[r], rotation=90, fontsize=11, labelpad=6)
            if r == 0:
                ax.set_title('context (t)' if c == 0 else f't+{c}', fontsize=10)
    fig.suptitle(title, fontsize=13)
    fig.tight_layout(rect=[0, 0, 1, 0.96])
    out_path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(out_path, dpi=140, bbox_inches='tight')
    plt.close(fig)
    print(f"  saved {out_path}")


def main() -> None:
    parser = argparse.ArgumentParser(description="Plot imagined rollouts grid")
    parser.add_argument('--reference', type=Path, required=True,
                        help='Path to a .npz reference trajectory (observations, actions)')
    parser.add_argument('--runs', type=Path, nargs='+', required=True,
                        help='One or more unified/ run directories to roll out')
    parser.add_argument('--anchor', type=int, default=49,
                        help='Index of the last context frame (default: 49)')
    parser.add_argument('--num-imagined', type=int, default=8,
                        help='Number of imagined frames to generate (default: 8)')
    parser.add_argument('--out', type=Path, required=True, help='Output PNG path')
    parser.add_argument('--title', type=str, default='Ground truth vs. imagined trajectories')
    parser.add_argument('--device', type=str, default=None,
                        help='Default: cuda if available, else cpu')
    args = parser.parse_args()

    device = torch.device(args.device or ('cuda:0' if torch.cuda.is_available() else 'cpu'))
    print(f"device: {device}")

    traj = np.load(args.reference)
    reference_obs = traj['observations']       # (T, 3, H, W) uint8
    reference_actions = traj['actions']

    # Row 0: ground truth
    gt_row = [reference_obs[args.anchor + i].transpose(1, 2, 0) for i in range(args.num_imagined + 1)]
    rows = [gt_row]
    row_labels = ['Ground Truth']

    for run_dir in args.runs:
        row = build_row(run_dir, reference_obs, reference_actions,
                        args.anchor, args.num_imagined, device)
        rows.append(row)
        row_labels.append(read_run_info(run_dir).label)

    plot_grid(rows, row_labels, args.title, args.out)
    print('Done.')


if __name__ == '__main__':
    main()
