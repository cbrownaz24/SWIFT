"""Autoregressive rollout error-vs-step measurements, any backbone.

For every run, loads the world model via the unified ``build_world_model``
factory and runs burn-in + autoregressive rollout against a shared set of
reference trajectories. Per-step cross-entropy is saved for downstream
analysis (see ``analyze.py``).

Attention capture is opt-in via ``WorldModelBase.register_attention_capture``
— backbones that return the no-op base handle (e.g. iris) simply won't
produce attention arrays, and the analysis script will skip those plots.

Example::

    python scripts/analysis/run_rollouts.py \\
        --runs-root outputs/ \\
        --trajectories-dir reference_trajectories \\
        --results-dir results \\
        --device cuda:0
"""
from __future__ import annotations

import argparse
from collections import defaultdict
from pathlib import Path
from typing import List, Tuple

import numpy as np
import torch
import torch.nn.functional as F

from _common import (
    RunInfo,
    discover_runs,
    load_tokenizer,
    load_world_model,
    model_context,
    run_result_dir,
)

NUM_OBS_TOKENS = 16        # K: observation tokens per block (tokens_per_block - 1)
BURN_IN_BLOCKS = 50        # burn-in covers blocks 0..(BURN_IN_BLOCKS-1)


@torch.no_grad()
def tokenize_trajectory(tokenizer, observations: np.ndarray, device, batch_size: int = 64) -> torch.LongTensor:
    T = observations.shape[0]
    out = []
    for i in range(0, T, batch_size):
        chunk = torch.from_numpy(observations[i:i + batch_size]).float().to(device) / 255.0
        out.append(tokenizer.encode(chunk, should_preprocess=True).tokens)
    return torch.cat(out, dim=0)


def load_reference_trajectories(traj_dir: Path, num: int, tokenizer, device) -> List[Tuple[torch.LongTensor, np.ndarray]]:
    files = sorted(traj_dir.glob('traj_*.npz'))[:num]
    tokenized = []
    for traj_path in files:
        data = np.load(traj_path)
        obs = data['observations']
        acts = data['actions']
        if obs.shape[0] < BURN_IN_BLOCKS + 2:
            print(f"    skip {traj_path.name}: only {obs.shape[0]} frames")
            continue
        tokens = tokenize_trajectory(tokenizer, obs, device)
        tokenized.append((tokens, acts))
    return tokenized


@torch.no_grad()
def rollout_one(world_model, config, all_tokens: torch.LongTensor, actions_np: np.ndarray,
                device, capture_attention: bool = False):
    """Backbone-agnostic burn-in + autoregressive rollout.

    Returns ``(errors, attn_data)``. ``attn_data`` is ``None`` unless
    ``capture_attention`` is True and the backbone overrides
    ``register_attention_capture``.
    """
    T = all_tokens.size(0)
    burn_in_end = min(BURN_IN_BLOCKS, T - 2)
    rollout_steps = T - burn_in_end - 1
    actions = torch.from_numpy(actions_np).long().to(device)

    # --- burn-in: teacher-force the last ``max_blocks`` blocks of GT frames ---
    burn_in_start = max(0, burn_in_end - config.max_blocks)
    cache = world_model.generate_empty_cache(n=1)
    world_model.reset_cache_with_obs(all_tokens[burn_in_start:burn_in_start + 1], cache)
    for k in range(burn_in_start, burn_in_end):
        if world_model.cache_needs_refresh(cache):
            cache = world_model.generate_empty_cache(n=1)
            world_model.reset_cache_with_obs(all_tokens[k:k + 1], cache)
        world_model.teacher_force_block(
            next_obs_tokens=all_tokens[k + 1:k + 2],
            action=actions[k].reshape(1),
            cache=cache,
        )
    # Cache is now primed with the anchor frame ``all_tokens[burn_in_end]``
    # (both backbones: iris via KV sequence, swift via pending_obs).
    obs_tokens = all_tokens[burn_in_end:burn_in_end + 1]

    # --- attention capture (opt-in) ---
    attn_handle = world_model.register_attention_capture() if capture_attention else None

    errors = np.empty(rollout_steps, dtype=np.float32)
    obs_vocab = None
    for step_idx in range(rollout_steps):
        t = burn_in_end + step_idx
        if world_model.cache_needs_refresh(cache):
            cache = world_model.generate_empty_cache(n=1)
            world_model.reset_cache_with_obs(obs_tokens, cache)

        action = actions[t].reshape(1)
        sampled_obs, obs_logits, _, _ = world_model.generate_next_block(action, cache)
        if attn_handle is not None:
            attn_handle.step()

        if obs_vocab is None:
            obs_vocab = obs_logits.size(-1)

        real_next = all_tokens[t + 1:t + 2]  # (1, K)
        error = F.cross_entropy(
            obs_logits.reshape(-1, obs_vocab),
            real_next.reshape(-1),
        )
        errors[step_idx] = error.item()
        obs_tokens = sampled_obs

    attn_data = None
    if attn_handle is not None:
        attn_data = attn_handle.finalize()
        attn_handle.close()

    return errors, attn_data


def process_run(info: RunInfo, traj_root: Path, results_root: Path, device, num_trajectories: int) -> None:
    print(f"{'=' * 60}")
    print(f"Run: {info.label}")
    print(f"  path={info.path}")
    print(f"  game={info.game}  backbone={info.backbone}  max_blocks={info.max_blocks}")

    out_dir = run_result_dir(results_root, info)
    out_path = out_dir / 'error_trajectories.npy'
    if out_path.exists():
        print(f"  SKIP: {out_path} exists\n")
        return

    game_traj_dir = traj_root / info.short_game
    if not game_traj_dir.exists():
        print(f"  SKIP: no reference trajectories at {game_traj_dir}\n")
        return

    with model_context(info.path / 'src'):
        tokenizer = load_tokenizer(info.path, device)
        print(f"  tokenizing up to {num_trajectories} reference trajectories ...")
        tokenized = load_reference_trajectories(game_traj_dir, num_trajectories, tokenizer, device)
        del tokenizer
        if device.type == 'cuda':
            torch.cuda.empty_cache()

        world_model, wm_config = load_world_model(info.path, device)
        print(f"  model loaded ({info.backbone}), max_blocks={wm_config.max_blocks}")

        all_errors = []
        all_attn_obs_to_temp = []
        attn_matrix_sum = None
        attn_count = 0

        for traj_idx, (tokens, acts) in enumerate(tokenized):
            capture = (traj_idx == 0)  # capture attention on first traj only
            errors, attn_data = rollout_one(
                world_model, wm_config, tokens, acts, device,
                capture_attention=capture,
            )
            all_errors.append(errors)

            if attn_data is not None:
                if 'obs_to_temporal' in attn_data:
                    all_attn_obs_to_temp.append(attn_data['obs_to_temporal'])
                if 'mean_matrix' in attn_data:
                    m = attn_data['mean_matrix']
                    attn_matrix_sum = m if attn_matrix_sum is None else attn_matrix_sum + m
                    attn_count += 1

            if (traj_idx + 1) % 10 == 0 or traj_idx == 0:
                print(f"    traj {traj_idx}: mean_err={errors.mean():.4f}  final_err={errors[-1]:.4f}")

    if not all_errors:
        print("  WARNING: no trajectories processed\n")
        return

    out_dir.mkdir(parents=True, exist_ok=True)
    np.save(out_dir / 'error_trajectories.npy', np.stack(all_errors, axis=0))
    # Persist run metadata so analyze.py can group/label without re-reading snapshots.
    np.save(out_dir / 'run_info.npy', {
        'game': info.game,
        'short_game': info.short_game,
        'backbone': info.backbone,
        'max_blocks': info.max_blocks,
        'seed': info.seed,
        'label': info.label,
        'source_run': str(info.path),
    }, allow_pickle=True)
    print(f"  saved error_trajectories.npy ({np.stack(all_errors).shape})")

    if all_attn_obs_to_temp:
        np.save(out_dir / 'attn_obs_to_temporal.npy', np.stack(all_attn_obs_to_temp))
    if attn_matrix_sum is not None:
        np.save(out_dir / 'attn_mean_matrix.npy', attn_matrix_sum / attn_count)
    if all_attn_obs_to_temp or attn_matrix_sum is not None:
        print("  saved attention arrays")
    print()


def main() -> None:
    parser = argparse.ArgumentParser(description="Rollout cross-entropy measurements for unified/ runs")
    parser.add_argument('--runs-root', type=Path, required=True,
                        help='Directory to scan for runs (or a single run directory)')
    parser.add_argument('--trajectories-dir', type=Path, required=True,
                        help='Directory containing <game>/traj_*.npz')
    parser.add_argument('--results-dir', type=Path, required=True,
                        help='Where to save per-run results')
    parser.add_argument('--device', type=str, default='cuda:0')
    parser.add_argument('--num-trajectories', type=int, default=50)
    args = parser.parse_args()

    device = torch.device(args.device if torch.cuda.is_available() or args.device == 'cpu' else 'cpu')
    runs = discover_runs(args.runs_root)
    if not runs:
        print(f"No runs found under {args.runs_root}")
        return
    print(f"Found {len(runs)} run(s) under {args.runs_root}\n")

    # Process grouped by game so users get sensible progress output.
    by_game = defaultdict(list)
    for r in runs:
        by_game[r.short_game].append(r)
    for game in sorted(by_game):
        print(f"--- game: {game} ({len(by_game[game])} runs) ---")
        for info in by_game[game]:
            process_run(info, args.trajectories_dir, args.results_dir, device, args.num_trajectories)

    print("Done.")


if __name__ == '__main__':
    main()
