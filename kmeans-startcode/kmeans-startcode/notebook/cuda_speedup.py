
#!/usr/bin/env python3
"""
Plot CUDA execution time, speedup and relative efficiency.

Reads files named:
    cuda_<blocks>_1M_perf.txt

Usage:
    python plot_cuda_speedup.py [directory] [--output-dir DIR] [--affix SUFFIX]

Examples:
    python plot_cuda_speedup.py
    python plot_cuda_speedup.py --affix 100k
    python plot_cuda_speedup.py ./data --output-dir ./plots --affix 100k

Default input directory:
    ./notebook/output files/cuda

Default output directory:
    .

Output files:
    cuda_runtime_<affix>.png
    cuda_speedup_<affix>.png
    cuda_efficiency_<affix>.png
"""

import re
import sys
import argparse
from collections import defaultdict
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np


# ----------------------------- settings --------------------------------------

IMPL_NAME = "cuda"
RUNTIME_COL = -1
FILE_RE = re.compile(r"^cuda_(\d+)_1M_a_pres\.txt$")
DEFAULT_DIR = "./notebook/output files/cuda"

# ----------------------------------------------------------------------------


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


def load_data(directory):
    """Load runtimes grouped by block count."""
    data = defaultdict(list)

    for path in sorted(Path(directory).iterdir()):
        if not path.is_file():
            continue

        match = FILE_RE.match(path.name)

        if not match:
            continue

        blocks = int(match.group(1))
        runs = parse_file(path)

        if not runs:
            print(f"Warning: no '{IMPL_NAME}' lines found in {path.name}")
            continue

        data[blocks].extend(runs)

    return data


def main():
    parser = argparse.ArgumentParser(
        description="Plot CUDA execution time, speedup and relative efficiency."
    )

    parser.add_argument(
        "directory",
        nargs="?",
        default=DEFAULT_DIR,
        help="Directory containing CUDA benchmark files."
    )

    parser.add_argument(
        "--output-dir",
        default=".",
        help="Directory where plots will be saved (default: current directory)."
    )

    parser.add_argument(
        "--affix",
        default="",
        help="Suffix appended to output filenames (e.g. 100k)."
    )

    args = parser.parse_args()

    directory = Path(args.directory)
    output_dir = Path(args.output_dir)
    affix = f"_{args.affix}" if args.affix else ""

    if not directory.is_dir():
        sys.exit(f"Error: directory '{directory}' not found.")

    output_dir.mkdir(parents=True, exist_ok=True)

    data = load_data(directory)

    if not data:
        sys.exit("Error: no valid CUDA benchmark data found.")

    blocks = np.array(sorted(data))

    mean = np.array([
        np.mean(data[b]) for b in blocks
    ])

    std = np.array([
        np.std(data[b], ddof=1) if len(data[b]) > 1 else 0.0
        for b in blocks
    ])

    # Use the smallest block count as the baseline.
    baseline_time = mean[0]
    baseline_std = std[0]

    if baseline_time <= 0 or np.any(mean <= 0):
        sys.exit("Error: runtimes must be positive.")

    # Speedup: baseline runtime / runtime at each block count.
    speedup = baseline_time / mean

    # Error propagation for S = T_baseline / T_blocks.
    speedup_err = speedup * np.sqrt(
        (baseline_std / baseline_time) ** 2 +
        (std / mean) ** 2
    )

    # Relative efficiency: speedup divided by relative block count.
    relative_blocks = blocks / blocks[0]
    efficiency = speedup / relative_blocks
    efficiency_err = speedup_err / relative_blocks

    # Ideal performance.
    ideal_speedup = relative_blocks
    ideal_efficiency = np.ones_like(blocks, dtype=float)

    # --------------------------- console summary ----------------------------

    print(
        f"{'Blocks':>8} {'Runs':>5} {'Mean[s]':>12} "
        f"{'Std[s]':>12} {'Speedup':>10} {'Efficiency':>12}"
    )

    for i, b in enumerate(blocks):
        print(
            f"{b:>8} {len(data[b]):>5} "
            f"{mean[i]:>12.6f} {std[i]:>12.6f} "
            f"{speedup[i]:>10.3f} {efficiency[i]:>12.3f}"
        )

    # --------------------------- runtime plot -------------------------------

    fig, ax = plt.subplots(figsize=(9, 6))

    ax.errorbar(
        blocks, mean, yerr=std,
        fmt="o-", capsize=4,
        label="Average execution time"
    )

    best = np.argmin(mean)

    ax.scatter(
        blocks[best], mean[best],
        color="red", s=100, zorder=5,
        label=f"Best: {blocks[best]} blocks"
    )

    ax.set_xlabel("Number of blocks")
    ax.set_ylabel("Execution time (seconds)")
    ax.set_title("CUDA K-means execution time")
    ax.grid(True, alpha=0.3)
    ax.legend()

    fig.tight_layout()

    runtime_file = output_dir / f"cuda_runtime{affix}.png"
    fig.savefig(runtime_file, dpi=200)
    plt.close(fig)

    # --------------------------- speedup plot -------------------------------

    fig, ax = plt.subplots(figsize=(9, 6))

    # Measured speedup (main focus)
    ax.errorbar(
        blocks, speedup, yerr=speedup_err,
        fmt="o-",
        markersize=9,
        linewidth=2,
        capsize=5,
        elinewidth=1.5,
        label="Measured speedup",
        zorder=3
    )

    # Ideal linear speedup (background reference)
    ax.plot(
        blocks, ideal_speedup,
        linestyle="--",
        color="gray",
        linewidth=1.2,
        alpha=0.5,
        label="Ideal speedup",
        zorder=1
    )

    # Scale the y-axis exclusively around measured results
    y_min = max(0, np.min(speedup - speedup_err) * 0.85)
    y_max = np.max(speedup + speedup_err) * 1.15

    if y_max <= y_min:
        y_max = y_min + 1

    ax.set_ylim(y_min, y_max)

    ax.set_xlabel("Number of blocks")
    ax.set_ylabel("Speedup (baseline time / current time)")
    ax.set_title(f"CUDA K-means speedup (baseline: {blocks[0]} blocks)")
    ax.grid(True, alpha=0.2)
    ax.legend()

    fig.tight_layout()

    speedup_file = output_dir / f"cuda_speedup{affix}.png"
    fig.savefig(speedup_file, dpi=200)
    plt.close(fig)

    # --------------------------- efficiency plot ---------------------------

    fig, ax = plt.subplots(figsize=(9, 6))

    ax.errorbar(
        blocks, efficiency, yerr=efficiency_err,
        fmt="o-", capsize=4,
        label="Measured efficiency"
    )

    ax.plot(
        blocks, ideal_efficiency,
        linestyle="--", color="gray",
        label="Ideal efficiency (100%)"
    )

    ax.set_xlabel("Number of blocks")
    ax.set_ylabel("Relative efficiency")
    ax.set_title("CUDA K-means relative efficiency")
    ax.grid(True, alpha=0.3)
    ax.legend()

    fig.tight_layout()

    efficiency_file = output_dir / f"cuda_efficiency{affix}.png"
    fig.savefig(efficiency_file, dpi=200)
    plt.close(fig)

    # --------------------------- final summary -----------------------------

    print("\nSaved:")
    print(f"  {runtime_file}")
    print(f"  {speedup_file}")
    print(f"  {efficiency_file}")

    print(f"\nBaseline: {blocks[0]} blocks")
    print(f"Baseline runtime: {baseline_time:.6f} s")
    print(f"Best runtime: {mean[best]:.6f} s at {blocks[best]} blocks")
    print(f"Speedup over baseline: {speedup[best]:.3f}x")


if __name__ == "__main__":
    main()
