# IRIS — unified, pluggable world-model backbones

This directory merges the baseline IRIS codebase (https://github.com/eloialonso/iris) and the "swift" variant
(mini-encoder + STU temporal backbone) into a single project where the
world-model backbone is selected at runtime via a Hydra config flag.

The trainer, tokenizer, actor-critic, dataset, collector, and envs are
**unchanged** from baseline IRIS. The only structural change is that the
world model now lives behind a small abstract interface
(`models.world_models.base.WorldModelBase`) and each backbone is a package
under `src/models/world_models/<name>/`.

## Running

```bash
# IRIS baseline (default)
python src/main.py env.train.id=BreakoutNoFrameskip-v4

# Swift variant (mini-encoder + STU + decoder)
python src/main.py world_model=swift env.train.id=BreakoutNoFrameskip-v4
```

Or via the SLURM job script:

```bash
WORLD_MODEL=swift GAME=BreakoutNoFrameskip-v4 sbatch job-scripts/train.sh
```

## Adding a new backbone

1. Create `src/models/world_models/<name>/` with at least:
   - `__init__.py` re-exporting `WorldModel` and your config dataclass.
   - `world_model.py` defining a `WorldModel(WorldModelBase)` class that
     implements the abstract methods: `forward`, `compute_loss`,
     `generate_empty_cache`, `reset_cache_with_obs`, `generate_next_block`,
     `cache_needs_refresh`.
   - Any backbone-specific modules (transformer variants, STU layers, …).

2. Create `config/world_model/<name>.yaml`:

   ```yaml
   backbone: models.world_models.<name>.WorldModel
   config:
     _target_: models.world_models.<name>.YourConfigClass
     # ... hparams ...
   max_blocks: ${world_model.config.max_blocks}
   optimizer:                       # optional
     lr_overrides: {}
     wd_overrides: {}
     lr_scheduler:
       use: false
   ```

3. Run with `world_model=<name>`.

No changes to trainer, env, or actor-critic are required. The optimizer
block is optional — omit it for backbones that just want the default LR
and no scheduler.

## The world-model interface

Every backbone must implement (see `src/models/world_models/base.py`):

| Method | Purpose |
| --- | --- |
| `forward(tokens)` | Training forward pass over interleaved (obs, action) tokens. |
| `compute_loss(batch, tokenizer, **kwargs)` | Returns a `LossWithIntermediateLosses`. |
| `generate_empty_cache(n)` | Fresh per-episode generation cache. |
| `reset_cache_with_obs(obs_tokens, cache)` | Prime the cache with the initial frame. |
| `generate_next_block(action, cache)` | One-step AR rollout: returns sampled next-frame tokens + obs/reward/end logits. |
| `teacher_force_block(next_obs_tokens, action, cache)` | Advance the cache by one block using a ground-truth next frame (no sampling). |
| `cache_needs_refresh(cache)` | True when the cache is full and must be rebuilt. |
| `register_attention_capture()` | (Optional) Install hooks for attention analysis. Base returns a no-op handle. |

`WorldModelEnv` (shared, in `src/envs/world_model_env.py`) calls only these
methods — it knows nothing about whether the backbone uses a KV cache,
STU state, RNN state, or anything else. The analysis tooling under
`scripts/analysis/` also uses only these primitives, so new backbones get
error-curve / spectral / imagined-rollout plots for free.

## Analysis tooling

See `scripts/analysis/README.md`. Four scripts work on any run folder:

- `collect_trajectories.py` — reference trajectories from a trained policy (uses only tokenizer + actor-critic).
- `run_rollouts.py` — backbone-agnostic burn-in + AR rollout, saves per-step CE errors + optional attention arrays.
- `analyze.py` — error-vs-step / power-spectrum / cumulative-energy plots + `spectral_metrics.csv`.
- `plot_imagined_trajectories.py` — side-by-side grid of ground-truth vs. imagined frames across runs.

All four scripts read `config/trainer.yaml` and load each run's *snapshot*
`src/` (the copy written by `Trainer.__init__`), so they keep working on
old checkpoints even after you evolve the framework.
