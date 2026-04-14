"""Spectral / error-curve analysis of rollout results.

Reads per-run outputs produced by ``run_rollouts.py`` (``error_trajectories.npy``
plus ``run_info.npy``) and produces:

* error-vs-step curves, power spectra, cumulative energy curves (per game)
* decoder-attention plots (per run, for backbones that supported capture)
* a CSV of spectral summary metrics

Generalizes beyond iris/swift: runs are grouped by ``(backbone, max_blocks)``
read from the saved ``run_info.npy``, and unknown ``(backbone, max_blocks)``
combinations automatically get a color from matplotlib's default cycle.
"""
from __future__ import annotations

import argparse
import itertools
from collections import defaultdict
from pathlib import Path
from typing import Dict, List, Tuple

import numpy as np
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt


# ---------------------------------------------------------------------------
# Style: preferred colors for the backbones we ship, auto-extend for others
# ---------------------------------------------------------------------------

_PREFERRED_STYLES: Dict[Tuple[str, int], Dict[str, str]] = {
    ('iris', 20):  {'color': '#d62728', 'linestyle': '-'},
    ('iris', 50):  {'color': '#2ca02c', 'linestyle': '-'},
    ('swift', 20): {'color': '#1f77b4', 'linestyle': '-'},
    ('swift', 50): {'color': '#f0c929', 'linestyle': '-'},
}
_FALLBACK_CYCLE = itertools.cycle(plt.rcParams['axes.prop_cycle'].by_key()['color'])
_auto_styles: Dict[Tuple[str, int], Dict[str, str]] = {}


def style_for(backbone: str, max_blocks: int) -> Dict[str, str]:
    key = (backbone, max_blocks)
    if key in _PREFERRED_STYLES:
        return _PREFERRED_STYLES[key]
    if key not in _auto_styles:
        _auto_styles[key] = {'color': next(_FALLBACK_CYCLE), 'linestyle': '-'}
    return _auto_styles[key]


def label_for(backbone: str, max_blocks: int) -> str:
    return f'{backbone.upper()} (b={max_blocks})'


def setup_style() -> None:
    plt.rcParams['font.family'] = 'serif'
    plt.rcParams['font.serif'] = ['Times New Roman', 'DejaVu Serif']
    plt.rcParams['mathtext.fontset'] = 'stix'
    plt.rcParams['font.size'] = 11
    plt.rcParams['axes.labelsize'] = 13
    plt.rcParams['axes.titlesize'] = 14
    plt.rcParams['legend.fontsize'] = 10
    plt.rcParams['figure.dpi'] = 300


# ---------------------------------------------------------------------------
# Result loading
# ---------------------------------------------------------------------------

def _load_run_info(result_dir: Path) -> Dict:
    info_path = result_dir / 'run_info.npy'
    if info_path.exists():
        return np.load(info_path, allow_pickle=True).item()
    # Legacy: fall back to parsing the folder name ``{game}_{backbone}_{blocks}_{seed}``.
    parts = result_dir.name.split('_')
    if len(parts) >= 4:
        return {
            'game': parts[0], 'short_game': parts[0],
            'backbone': parts[1], 'max_blocks': int(parts[2]),
            'seed': int(parts[3]), 'label': result_dir.name,
        }
    raise ValueError(f"Cannot determine metadata for {result_dir} (no run_info.npy)")


def load_results(results_dir: Path) -> Dict[str, List[Tuple[dict, np.ndarray]]]:
    """Return ``{short_game: [(info, errors), ...]}``."""
    out = defaultdict(list)
    for d in sorted(results_dir.iterdir()):
        err_path = d / 'error_trajectories.npy'
        if not err_path.exists():
            continue
        try:
            info = _load_run_info(d)
        except ValueError as e:
            print(f"  skip {d}: {e}")
            continue
        errors = np.load(err_path)
        out[info['short_game']].append((info, errors))
    return out


def aggregate_entries(entries: List[Tuple[dict, np.ndarray]]):
    """Group by (backbone, max_blocks), truncate to shortest, concat seeds."""
    groups: Dict[Tuple[str, int], List[np.ndarray]] = defaultdict(list)
    for info, errors in entries:
        groups[(info['backbone'], info['max_blocks'])].append(errors)
    out = []
    for (bb, mb), error_list in sorted(groups.items()):
        min_len = min(e.shape[1] for e in error_list)
        combined = np.concatenate([e[:, :min_len] for e in error_list], axis=0)
        out.append((bb, mb, combined))
    return out


# ---------------------------------------------------------------------------
# Spectra
# ---------------------------------------------------------------------------

def compute_spectra(errors: np.ndarray) -> np.ndarray:
    N, T = errors.shape
    window = np.hanning(T)
    spectra = []
    for i in range(N):
        e = errors[i] - errors[i].mean()
        spectra.append(np.abs(np.fft.rfft(e * window)))
    return np.array(spectra)


def compute_spectral_metrics(errors: np.ndarray) -> Dict[str, float]:
    _, T = errors.shape
    mean_error = errors.mean(axis=0)
    tail = min(100, T)
    mean_plateau = mean_error[-tail:].mean()
    auc = np.trapz(mean_error) / len(mean_error)

    spectra = compute_spectra(errors)
    avg = spectra.mean(axis=0)
    power = avg ** 2
    total_power = float(np.sum(power))
    freqs = np.arange(len(power))
    centroid = float(np.sum(freqs * power) / np.sum(power)) if total_power > 0 else 0.0

    cumulative = np.cumsum(power)
    cumulative_norm = cumulative / cumulative[-1] if cumulative[-1] > 0 else cumulative
    rolloff_90 = int(np.searchsorted(cumulative_norm, 0.90))

    if len(avg) > 2:
        log_f = np.log(freqs[1:] + 1e-12)
        log_p = np.log(avg[1:] + 1e-12)
        slope, _ = np.polyfit(log_f, log_p, 1)
    else:
        slope = 0.0

    return {
        'mean_plateau_ce': float(mean_plateau),
        'auc': float(auc),
        'total_power': total_power,
        'spectral_centroid': centroid,
        'rolloff_90': rolloff_90,
        'spectral_slope': float(slope),
    }


# ---------------------------------------------------------------------------
# Error / spectrum plots
# ---------------------------------------------------------------------------

def plot_error_vs_step(game: str, entries, output_dir: Path) -> None:
    fig, ax = plt.subplots(figsize=(8, 5))
    for bb, mb, errors in aggregate_entries(entries):
        style = style_for(bb, mb)
        mean = errors.mean(axis=0)
        std = errors.std(axis=0)
        steps = np.arange(len(mean))
        ax.plot(steps, mean, label=label_for(bb, mb), linewidth=1.5, alpha=0.85, **style)
        ax.fill_between(steps, mean - std, mean + std, color=style['color'], alpha=0.10)
    ax.set_xlabel('Rollout step')
    ax.set_ylabel('Cross-entropy loss')
    ax.set_title(f'{game} — prediction error over rollout')
    ax.legend(loc='upper left', framealpha=0.9)
    ax.grid(True, alpha=0.3)
    fig.tight_layout()
    fname = output_dir / f'error_vs_step_{game}.png'
    fig.savefig(fname, dpi=300)
    plt.close(fig)
    print(f"  saved {fname}")


def plot_power_spectrum(game: str, entries, output_dir: Path) -> None:
    fig, ax = plt.subplots(figsize=(8, 5))
    for bb, mb, errors in aggregate_entries(entries):
        style = style_for(bb, mb)
        spectra = compute_spectra(errors)
        mean = spectra.mean(axis=0)
        std = spectra.std(axis=0)
        freqs = np.arange(len(mean))
        ax.semilogy(freqs, mean, label=label_for(bb, mb), linewidth=1.2, alpha=0.85, **style)
        ax.fill_between(freqs, np.maximum(mean - std, 1e-6), mean + std,
                         color=style['color'], alpha=0.10)
    ax.set_xlabel('Frequency')
    ax.set_ylabel('Magnitude (log scale)')
    ax.set_title(f'{game} — error power spectrum')
    ax.legend(loc='upper right', framealpha=0.9)
    ax.grid(True, alpha=0.3, which='both')
    fig.tight_layout()
    fname = output_dir / f'power_spectrum_{game}.png'
    fig.savefig(fname, dpi=300)
    plt.close(fig)
    print(f"  saved {fname}")


def plot_cumulative_energy(game: str, entries, output_dir: Path) -> None:
    fig, ax = plt.subplots(figsize=(8, 5))
    for bb, mb, errors in aggregate_entries(entries):
        style = style_for(bb, mb)
        spectra = compute_spectra(errors)
        power = spectra ** 2
        cumulative = np.cumsum(power, axis=1)
        cumulative_norm = cumulative / cumulative[:, -1:]
        mean = cumulative_norm.mean(axis=0)
        std = cumulative_norm.std(axis=0)
        freqs = np.arange(len(mean))
        ax.plot(freqs, mean, label=label_for(bb, mb), linewidth=1.5, alpha=0.85, **style)
        ax.fill_between(freqs, np.maximum(mean - std, 0), np.minimum(mean + std, 1),
                         color=style['color'], alpha=0.10)
    ax.set_xlabel('Frequency')
    ax.set_ylabel('Cumulative energy (normalized)')
    ax.set_title(f'{game} — cumulative error energy')
    ax.legend(loc='lower right', framealpha=0.9)
    ax.grid(True, alpha=0.3)
    ax.set_ylim(0, 1.05)
    fig.tight_layout()
    fname = output_dir / f'cumulative_energy_{game}.png'
    fig.savefig(fname, dpi=300)
    plt.close(fig)
    print(f"  saved {fname}")


# ---------------------------------------------------------------------------
# Attention plots (only for runs that saved attention arrays)
# ---------------------------------------------------------------------------

def _make_token_labels(n: int) -> List[str]:
    # Convention used by swift: [K obs, temporal, action] = K+2 positions.
    K = n - 2
    return [f'obs{i}' for i in range(K)] + ['temporal', 'action']


def plot_attention_to_temporal(results_dir: Path, output_dir: Path) -> None:
    for d in sorted(results_dir.iterdir()):
        path = d / 'attn_obs_to_temporal.npy'
        if not path.exists():
            continue
        try:
            info = _load_run_info(d)
        except ValueError:
            continue

        obs_to_temp = np.load(path)                     # (traj, steps, layers, heads)
        mean_per_layer = obs_to_temp.mean(axis=(0, 3))  # (steps, layers)
        num_layers = mean_per_layer.shape[1]
        steps = np.arange(mean_per_layer.shape[0])

        fig, ax = plt.subplots(figsize=(8, 4))
        for layer_idx in range(num_layers):
            ax.plot(steps, mean_per_layer[:, layer_idx], label=f'layer {layer_idx}',
                    linewidth=1.0, alpha=0.8)
        ax.plot(steps, mean_per_layer.mean(axis=1), color='black', linewidth=1.5,
                linestyle='--', label='mean (all layers)')
        ax.set_xlabel('Rollout step')
        ax.set_ylabel('Attention weight (obs → temporal)')
        ax.set_title(f'{info["short_game"]} — decoder attention to temporal token\n({info["label"]})')
        ax.legend(framealpha=0.9)
        ax.grid(True, alpha=0.3)
        fig.tight_layout()
        fname = output_dir / f'attn_temporal_{d.name}.png'
        fig.savefig(fname, dpi=300)
        plt.close(fig)
        print(f"  saved {fname}")


def plot_attention_matrix(results_dir: Path, output_dir: Path) -> None:
    for d in sorted(results_dir.iterdir()):
        path = d / 'attn_mean_matrix.npy'
        if not path.exists():
            continue
        try:
            info = _load_run_info(d)
        except ValueError:
            continue
        matrix = np.load(path)
        n = matrix.shape[0]
        labels = _make_token_labels(n)
        fig, ax = plt.subplots(figsize=(7, 6))
        im = ax.imshow(matrix, cmap='viridis', aspect='equal')
        ax.set_xticks(range(n))
        ax.set_yticks(range(n))
        ax.set_xticklabels(labels, rotation=45, ha='right', fontsize=7)
        ax.set_yticklabels(labels, fontsize=7)
        ax.set_xlabel('Key')
        ax.set_ylabel('Query')
        ax.set_title(f'{info["short_game"]} — mean decoder attention\n({info["label"]})')
        fig.colorbar(im, ax=ax, shrink=0.8, label='attention weight')
        fig.tight_layout()
        fname = output_dir / f'attn_matrix_{d.name}.png'
        fig.savefig(fname, dpi=300)
        plt.close(fig)
        print(f"  saved {fname}")


# ---------------------------------------------------------------------------
# Entry point
# ---------------------------------------------------------------------------

def main() -> None:
    parser = argparse.ArgumentParser(description="Analyze world model rollout errors")
    parser.add_argument('--results-dir', type=Path, required=True,
                        help='Directory containing per-run subdirectories from run_rollouts.py')
    parser.add_argument('--output-dir', type=Path, default=None,
                        help='Where to write plots + CSV (default: <results-dir>/plots)')
    args = parser.parse_args()

    output_dir = args.output_dir or args.results_dir / 'plots'
    output_dir.mkdir(parents=True, exist_ok=True)
    setup_style()

    results = load_results(args.results_dir)
    if not results:
        print(f"No results found in {args.results_dir}")
        return
    total = sum(len(v) for v in results.values())
    print(f"Found {total} runs in {len(results)} games\n")

    for game in sorted(results):
        entries = results[game]
        print(f"game: {game} ({len(entries)} runs)")
        plot_error_vs_step(game, entries, output_dir)
        plot_power_spectrum(game, entries, output_dir)
        plot_cumulative_energy(game, entries, output_dir)
        print()

    print("attention analysis (only runs with captured attention):")
    plot_attention_to_temporal(args.results_dir, output_dir)
    plot_attention_matrix(args.results_dir, output_dir)
    print()

    header = (f"{'Config':<30} {'Plateau':>8} {'AUC':>8} {'TotPow':>10} "
              f"{'Centroid':>9} {'Roll90':>7} {'Slope':>7} {'Trajs':>6}")
    sep = '-' * len(header)
    print('=' * len(header))
    print('Summary: spectral error metrics')
    print('=' * len(header))
    print(header)
    print(sep)

    csv_rows = ['game,backbone,max_blocks,mean_plateau_ce,auc,total_power,'
                'spectral_centroid,rolloff_90,spectral_slope,num_trajs']
    for game in sorted(results):
        for bb, mb, combined in aggregate_entries(results[game]):
            m = compute_spectral_metrics(combined)
            lbl = f"{game}/{label_for(bb, mb)}"
            print(f"{lbl:<30} "
                  f"{m['mean_plateau_ce']:>8.2f} "
                  f"{m['auc']:>8.2f} "
                  f"{m['total_power']:>10.1f} "
                  f"{m['spectral_centroid']:>9.2f} "
                  f"{m['rolloff_90']:>7d} "
                  f"{m['spectral_slope']:>7.3f} "
                  f"{combined.shape[0]:>6}")
            csv_rows.append(
                f"{game},{bb},{mb},"
                f"{m['mean_plateau_ce']:.4f},{m['auc']:.4f},"
                f"{m['total_power']:.4f},{m['spectral_centroid']:.4f},"
                f"{m['rolloff_90']},{m['spectral_slope']:.4f},{combined.shape[0]}")
    print('=' * len(header))

    csv_path = output_dir / 'spectral_metrics.csv'
    csv_path.write_text('\n'.join(csv_rows) + '\n')
    print(f"\nSaved metrics to {csv_path}")


if __name__ == '__main__':
    main()
