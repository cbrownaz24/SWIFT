"""Collect reference trajectories by rolling out a trained actor-critic.

Uses only the tokenizer + actor-critic from a run, so it is backbone-agnostic
and works for any unified/ checkpoint regardless of which world-model
backbone was trained.

Example::

    python scripts/analysis/collect_trajectories.py \\
        --run-dir outputs/2025-04-14/10-30-00 \\
        --num-candidates 200 --num-keep 50 --min-steps 1051
"""
from __future__ import annotations

import argparse
from pathlib import Path

import numpy as np
import torch
import torchvision.transforms.functional as TF
from torch.distributions.categorical import Categorical

from _common import load_actor_critic, load_tokenizer, model_context, read_run_info


def main() -> None:
    parser = argparse.ArgumentParser(description="Collect reference trajectories from a trained run")
    parser.add_argument('--run-dir', type=Path, required=True,
                        help='Path to a unified/ run directory (contains src/, config/, checkpoints/)')
    parser.add_argument('--out-dir', type=Path, default=None,
                        help='Output directory. Default: <run-dir>/../reference_trajectories/<game>/')
    parser.add_argument('--num-candidates', type=int, default=200)
    parser.add_argument('--num-keep', type=int, default=50)
    parser.add_argument('--min-steps', type=int, default=1051)
    parser.add_argument('--device', type=str, default='cpu')
    parser.add_argument('--temperature', type=float, default=0.5,
                        help='Action sampling temperature (matches default test config)')
    args = parser.parse_args()

    info = read_run_info(args.run_dir)
    print(f"Run:      {info.path}")
    print(f"Game:     {info.game}")
    print(f"Backbone: {info.backbone} (max_blocks={info.max_blocks})")
    print()

    device = torch.device(args.device)

    with model_context(args.run_dir / 'src'):
        from envs.wrappers import make_atari

        tokenizer = load_tokenizer(args.run_dir, device)
        actor_critic = load_actor_critic(args.run_dir, device)

        candidates = []
        for cand_idx in range(args.num_candidates):
            env = make_atari(
                info.game, size=64,
                max_episode_steps=None,
                noop_max=30, frame_skip=4,
                done_on_life_loss=False,
                clip_reward=False,
            )
            try:
                env.seed(cand_idx * 7 + 42)
            except Exception:
                pass

            obs = env.reset()  # (64, 64, 3) uint8
            actor_critic.reset(1)

            observations = []
            actions = []

            for _ in range(args.min_steps):
                observations.append(np.transpose(obs, (2, 0, 1)))

                obs_tensor = TF.to_tensor(obs).unsqueeze(0).to(device)  # (1, 3, 64, 64) [0,1]
                with torch.no_grad():
                    obs_recon = torch.clamp(
                        tokenizer.encode_decode(obs_tensor,
                                                should_preprocess=True,
                                                should_postprocess=True),
                        0, 1)
                    logits = actor_critic(obs_recon).logits_actions[:, -1] / args.temperature
                    action = Categorical(logits=logits).sample().item()

                actions.append(action)
                obs, _, done, _ = env.step(action)
                if done:
                    break

            env.close()
            actor_critic.clear()

            n = len(observations)
            candidates.append({
                'observations': np.array(observations, dtype=np.uint8),
                'actions': np.array(actions, dtype=np.int64),
                'length': n,
            })
            status = 'survived' if n >= args.min_steps else f'died at {n}'
            print(f"  candidate {cand_idx:3d}/{args.num_candidates}: {status}")

    candidates.sort(key=lambda x: x['length'], reverse=True)
    kept = candidates[:args.num_keep]
    uniform_len = min(kept[-1]['length'], args.min_steps)

    alive = sum(1 for c in kept if c['length'] >= args.min_steps)
    print(f"\n{alive}/{args.num_keep} kept trajectories survived the full {args.min_steps} steps")
    print(f"Uniform truncation length: {uniform_len}")

    out_dir = args.out_dir or (args.run_dir.parent / 'reference_trajectories' / info.short_game)
    out_dir.mkdir(parents=True, exist_ok=True)

    for i, traj in enumerate(kept):
        np.savez(
            out_dir / f'traj_{i}.npz',
            observations=traj['observations'][:uniform_len],
            actions=traj['actions'][:uniform_len],
        )
    np.save(out_dir / 'metadata.npy', {
        'uniform_length': uniform_len,
        'num_trajectories': len(kept),
        'game': info.game,
        'source_run': str(info.path),
    }, allow_pickle=True)

    print(f"Saved {len(kept)} trajectories to {out_dir}")


if __name__ == '__main__':
    main()
