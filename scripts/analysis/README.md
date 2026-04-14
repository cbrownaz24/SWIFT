# Analysis scripts

Backbone-agnostic tooling for evaluating unified/ runs. Every script
operates on run folders produced by `src/main.py` — i.e. directories that
contain `src/`, `config/trainer.yaml`, and `checkpoints/last.pt`. None of
them hardcode `iris` / `swift`: metadata (game, backbone, max_blocks, seed,
label) is read from each run's snapshot config, and the rollout loop uses
only the unified `WorldModelBase` interface.

## Files

| File | Purpose |
| --- | --- |
| `_common.py` | Shared helpers: run discovery (`discover_runs`, `read_run_info`), snapshot-aware module loading (`model_context`), and tokenizer / actor-critic / world-model loaders. |
| `collect_trajectories.py` | Roll out a trained **actor-critic** in the real env to save reference trajectories. Uses only tokenizer + actor-critic, so it's backbone-agnostic by construction. |
| `run_rollouts.py` | For every discovered run, burn-in + autoregressive rollout against reference trajectories, saving per-step CE error arrays (and attention arrays if the backbone supports capture). |
| `analyze.py` | Spectral / error-curve plots + CSV of summary metrics from `run_rollouts.py` outputs. |
| `plot_imagined_trajectories.py` | Side-by-side grid of ground-truth frames vs. imagined rollouts across multiple runs. |

## Typical workflow

```bash
# 1. Train a run (any backbone)
python src/main.py world_model=swift env.train.id=BreakoutNoFrameskip-v4

# 2. Collect reference trajectories from the trained policy
python scripts/analysis/collect_trajectories.py \
    --run-dir outputs/2026-04-14/10-30-00 \
    --num-candidates 200 --num-keep 50 --min-steps 1051

# 3. Run rollouts for every run under outputs/
python scripts/analysis/run_rollouts.py \
    --runs-root outputs/ \
    --trajectories-dir outputs/reference_trajectories \
    --results-dir analysis_results/ \
    --device cuda:0

# 4. Plots + metrics CSV
python scripts/analysis/analyze.py --results-dir analysis_results/

# 5. (Optional) Imagined-vs-GT frame grids
python scripts/analysis/plot_imagined_trajectories.py \
    --reference outputs/reference_trajectories/breakout/traj_0.npz \
    --runs outputs/run_iris_b20 outputs/run_swift_b50 \
    --out plots/breakout_grid.png
```

## Adding a new backbone

No analysis changes required. As long as the backbone implements the
`WorldModelBase` interface (`forward`, `compute_loss`,
`generate_empty_cache`, `reset_cache_with_obs`, `generate_next_block`,
`cache_needs_refresh`, `teacher_force_block`), `run_rollouts.py` will pick
it up automatically. Runs get a new `(backbone, max_blocks)` key in
`analyze.py` and inherit an auto-assigned color from matplotlib's default
cycle; add an entry to `_PREFERRED_STYLES` in `analyze.py` if you want a
specific color.

For attention inspection to work, override
`WorldModelBase.register_attention_capture` in your backbone and return a
concrete `AttentionCapture`. If you skip this step, attention plots are
silently omitted for runs of that backbone — everything else still works.

## What's in each result directory

`run_rollouts.py` writes one subdirectory per run:

```
analysis_results/
  <run-label>/
    error_trajectories.npy   # (num_trajs, rollout_steps) float32
    run_info.npy             # dict: game, backbone, max_blocks, seed, label, source_run
    attn_obs_to_temporal.npy # (trajs, steps, layers, heads) — if captured
    attn_mean_matrix.npy     # (K+2, K+2) — if captured
```

`analyze.py` consumes these and writes plots + `spectral_metrics.csv`
into an output directory.
