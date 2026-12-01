
#!/usr/bin/env python3
"""
Plot CUDA execution time, speedup and relative efficiency.

Reads files named cuda_<blocks>.txt.

Usage:
    python plot_cuda_speedup.py [directory]

Default directory:
    ./notebook/output files

Output:
    cuda_runtime.png
    cuda_speedup.png
    cuda_efficiency.png
"""

import re
import sys
import statistics
from collections import defaultdict
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np


# ----------------------------- settings --------------------------------------

IMPL_NAME = "cuda"                 # First CSV field
RUNTIME_COL = -1                   # Runtime is the last CSV column
FILE_RE = re.compile(r"^cuda_(\d+)_1M\.txt$")
DEFAULT_DIR = "./notebook/output files"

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
    directory = sys.argv[1] if len(sys.argv) > 1 else DEFAULT_DIR

    if not Path(directory).is_dir():
        sys.exit(f"Error: directory '{directory}' not found.")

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
    fig.savefig("cuda_runtime.png", dpi=200)
    plt.close(fig)

    # --------------------------- speedup plot -------------------------------

    fig, ax = plt.subplots(figsize=(9, 6))

    ax.errorbar(
        blocks, speedup, yerr=speedup_err,
        fmt="o-", capsize=4,
        label="Measured speedup"
    )

    ax.axhline(
        1.0, linestyle="--", color="gray",
        label="Baseline speedup"
    )

    ax.set_xlabel("Number of blocks")
    ax.set_ylabel("Speedup (baseline time / current time)")
    ax.set_title(f"CUDA K-means speedup (baseline: {blocks[0]} blocks)")
    ax.grid(True, alpha=0.3)
    ax.legend()

    fig.tight_layout()
    fig.savefig("cuda_speedup.png", dpi=200)
    plt.close(fig)

    # --------------------------- efficiency plot ---------------------------

    fig, ax = plt.subplots(figsize=(9, 6))

    ax.errorbar(
        blocks, efficiency, yerr=efficiency_err,
        fmt="o-", capsize=4,
        label="Relative efficiency"
    )

    ax.axhline(
        1.0, linestyle="--", color="gray",
        label="Baseline efficiency"
    )

    ax.set_xlabel("Number of blocks")
    ax.set_ylabel("Relative efficiency")
    ax.set_title("CUDA K-means relative efficiency")
    ax.grid(True, alpha=0.3)
    ax.legend()

    fig.tight_layout()
    fig.savefig("cuda_efficiency.png", dpi=200)
    plt.close(fig)

    print("\nSaved:")
    print("  cuda_runtime.png")
    print("  cuda_speedup.png")
    print("  cuda_efficiency.png")

    print(f"\nBaseline: {blocks[0]} blocks")
    print(f"Baseline runtime: {baseline_time:.6f} s")
    print(f"Best runtime: {mean[best]:.6f} s at {blocks[best]} blocks")
    print(f"Speedup over baseline: {speedup[best]:.3f}x")


if __name__ == "__main__":
    main()
