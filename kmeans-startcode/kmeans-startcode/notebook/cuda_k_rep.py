
#!/usr/bin/env python3
"""
Plot CUDA execution time, speedup and relative efficiency.

Input files:
    cuda_k_<k>_rep_<repetitions>.txt

Usage:
    python plot_cuda_repetitions.py
    python plot_cuda_repetitions.py --k 10
    python plot_cuda_repetitions.py --rep 100
    python plot_cuda_repetitions.py --rep 100 --affix 1M

Behavior:
    Without --rep:
        Select a specific k and plot all repetition counts.

    With --rep:
        Ignore k and plot all available k values
        for the selected repetition count.
"""

import re
import sys
import argparse
from collections import defaultdict
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np


IMPL_NAME = "cuda"
RUNTIME_COL = -1
DEFAULT_DIR = "./notebook/output files/cuda"


def parse_file(path):
    """Return runtimes from matching CUDA CSV lines."""
    runtimes = []

    with open(path) as f:
        for line in f:
            parts = line.strip().split(",")

            if len(parts) > 3 and parts[0].strip() == IMPL_NAME:
                try:
                    runtimes.append(float(parts[RUNTIME_COL]))
                except ValueError:
                    pass

    return runtimes


def load_data(directory, k, rep):
    """
    Load runtimes.

    If rep is None:
        Group by repetition count for the selected k.

    If rep is given:
        Group by k for the selected repetition count.
    """
    data = defaultdict(list)

    if rep is None:
        file_re = re.compile(
            rf"^cuda_k_{k}_rep_(\d+)\.txt$"
        )
    else:
        file_re = re.compile(
            rf"^cuda_k_(\d+)_rep_{rep}\.txt$"
        )

    for path in sorted(Path(directory).iterdir()):
        if not path.is_file():
            continue

        match = file_re.match(path.name)

        if not match:
            continue

        variable = int(match.group(1))
        runs = parse_file(path)

        if not runs:
            print(f"Warning: no '{IMPL_NAME}' lines found in {path.name}")
            continue

        data[variable].extend(runs)

    return data


def main():
    parser = argparse.ArgumentParser(
        description="Plot CUDA execution time, speedup and efficiency."
    )

    parser.add_argument(
        "directory",
        nargs="?",
        default=DEFAULT_DIR,
        help="Directory containing CUDA benchmark files."
    )

    parser.add_argument(
        "--k",
        type=int,
        default=3,
        help="Number of clusters (default: 3). Ignored when --rep is given."
    )

    parser.add_argument(
        "--rep",
        type=int,
        default=None,
        help="Repetition count. When specified, plot all available k values."
    )

    parser.add_argument(
        "--output-dir",
        default=".",
        help="Directory where plots will be saved."
    )

    parser.add_argument(
        "--affix",
        default="",
        help="Suffix appended to output filenames (e.g. 1M)."
    )

    args = parser.parse_args()

    directory = Path(args.directory)
    output_dir = Path(args.output_dir)

    k = args.k
    rep = args.rep
    affix = f"_{args.affix}" if args.affix else ""

    if k <= 0 or (rep is not None and rep <= 0):
        sys.exit("Error: k and rep must be positive.")

    if not directory.is_dir():
        sys.exit(f"Error: directory '{directory}' not found.")

    output_dir.mkdir(parents=True, exist_ok=True)

    # Load data.
    data = load_data(directory, k, rep)

    if not data:
        if rep is None:
            sys.exit(f"Error: no valid CUDA benchmark data found for k={k}.")
        else:
            sys.exit(f"Error: no valid CUDA benchmark data found for rep={rep}.")

    variable = np.array(sorted(data))

    mean = np.array([
        np.mean(data[v]) for v in variable
    ])

    std = np.array([
        np.std(data[v], ddof=1) if len(data[v]) > 1 else 0.0
        for v in variable
    ])

    # Baseline.
    baseline_time = mean[0]
    baseline_std = std[0]

    if baseline_time <= 0 or np.any(mean <= 0):
        sys.exit("Error: runtimes must be positive.")

    speedup = baseline_time / mean

    speedup_err = speedup * np.sqrt(
        (baseline_std / baseline_time) ** 2 +
        (std / mean) ** 2
    )

    relative_variable = variable / variable[0]
    efficiency = speedup / relative_variable
    efficiency_err = speedup_err / relative_variable

    ideal_speedup = relative_variable
    ideal_efficiency = np.ones_like(variable, dtype=float)

    # Labels and filenames.
    if rep is None:
        x_label = "Number of repetitions"
        title_suffix = f"k={k}"
        prefix = f"cuda_rep_all_k_{k}{affix}"
        baseline_label = f"{variable[0]} repetitions"
    else:
        x_label = "Number of clusters (k)"
        title_suffix = f"rep={rep}"
        prefix = f"cuda_rep_{rep}_k_all{affix}"
        baseline_label = f"k={variable[0]}"

    # --------------------------- console summary ----------------------------

    print(f"\nCUDA K-means benchmark ({title_suffix})\n")

    print(
        f"{'Variable':>12} {'Runs':>5} {'Mean[s]':>12} "
        f"{'Std[s]':>12} {'Speedup':>10} {'Efficiency':>12}"
    )

    for i, v in enumerate(variable):
        print(
            f"{v:>12} {len(data[v]):>5} "
            f"{mean[i]:>12.6f} {std[i]:>12.6f} "
            f"{speedup[i]:>10.3f} {efficiency[i]:>12.3f}"
        )

    # --------------------------- runtime plot -------------------------------

    fig, ax = plt.subplots(figsize=(9, 6))

    ax.errorbar(
        variable, mean, yerr=std,
        fmt="o-", capsize=4,
        label="Average execution time"
    )

    best = np.argmin(mean)

    ax.scatter(
        variable[best], mean[best],
        color="red", s=100, zorder=5,
        label=f"Best: {variable[best]}"
    )

    ax.set_xlabel(x_label)
    ax.set_ylabel("Execution time (seconds)")
    ax.set_title(f"CUDA K-means execution time ({title_suffix})")
    ax.grid(True, alpha=0.3)
    ax.legend()

    fig.tight_layout()

    runtime_file = output_dir / f"{prefix}.png"
    fig.savefig(runtime_file, dpi=200)
    plt.close(fig)

    # --------------------------- speedup plot -------------------------------

    fig, ax = plt.subplots(figsize=(9, 6))

    ax.errorbar(
        variable, speedup, yerr=speedup_err,
        fmt="o-", markersize=9, linewidth=2,
        capsize=5, elinewidth=1.5,
        label="Measured speedup", zorder=3
    )

    ax.plot(
        variable, ideal_speedup,
        linestyle="--", color="gray",
        linewidth=1.2, alpha=0.5,
        label="Ideal speedup", zorder=1
    )

    y_min = max(0, np.min(speedup - speedup_err) * 0.85)
    y_max = np.max(speedup + speedup_err) * 1.15

    if y_max <= y_min:
        y_max = y_min + 1

    ax.set_ylim(y_min, y_max)

    ax.set_xlabel(x_label)
    ax.set_ylabel("Speedup (baseline time / current time)")
    ax.set_title(f"CUDA K-means speedup ({title_suffix})")
    ax.grid(True, alpha=0.2)
    ax.legend()

    fig.tight_layout()

    speedup_file = output_dir / f"{prefix}_speedup.png"
    fig.savefig(speedup_file, dpi=200)
    plt.close(fig)

    # --------------------------- efficiency plot ---------------------------

    fig, ax = plt.subplots(figsize=(9, 6))

    ax.errorbar(
        variable, efficiency, yerr=efficiency_err,
        fmt="o-", capsize=4,
        label="Measured efficiency"
    )

    ax.plot(
        variable, ideal_efficiency,
        linestyle="--", color="gray",
        label="Ideal efficiency (100%)"
    )

    ax.set_xlabel(x_label)
    ax.set_ylabel("Relative efficiency")
    ax.set_title(f"CUDA K-means relative efficiency ({title_suffix})")
    ax.grid(True, alpha=0.3)
    ax.legend()

    fig.tight_layout()

    efficiency_file = output_dir / f"{prefix}_efficiency.png"
    fig.savefig(efficiency_file, dpi=200)
    plt.close(fig)

    # --------------------------- final summary -----------------------------

    print("\nSaved:")
    print(f"  {runtime_file}")
    print(f"  {speedup_file}")
    print(f"  {efficiency_file}")

    print(f"\nBaseline: {baseline_label}")
    print(f"Baseline runtime: {baseline_time:.6f} s")
    print(
        f"Best runtime: {mean[best]:.6f} s "
        f"at {variable[best]}"
    )
    print(f"Speedup over baseline: {speedup[best]:.3f}x")


if __name__ == "__main__":
    main()
