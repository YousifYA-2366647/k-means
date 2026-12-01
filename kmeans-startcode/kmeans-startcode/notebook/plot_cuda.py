
import glob
import os
import re
import csv
import argparse
import statistics

import matplotlib.pyplot as plt


def read_benchmark(filename):
    times = []

    with open(filename, "r") as file:
        for line in file:
            line = line.strip()

            if not line or line.startswith("#"):
                continue

            parts = line.split(",")

            if len(parts) < 9 or parts[0].strip() != "cuda":
                continue

            try:
                times.append(float(parts[8]))
            except ValueError:
                continue

    return times


def load_results(directory):
    results = []

    pattern = os.path.join(directory, "cuda_*.txt")

    for filename in glob.glob(pattern):
        match = re.search(r"cuda_(\d+)\.txt$", filename)

        if not match:
            continue

        blocks = int(match.group(1))
        times = read_benchmark(filename)

        if not times:
            print(f"Warning: No valid results in {filename}")
            continue

        avg = statistics.mean(times)

        # Sample standard deviation (requires at least 2 runs)
        std = statistics.stdev(times) if len(times) > 1 else 0.0

        results.append({
            "blocks": blocks,
            "average": avg,
            "std": std,
            "runs": len(times)
        })

    return sorted(results, key=lambda x: x["blocks"])


def plot_results(results, output, show_std):
    if not results:
        print("No benchmark results found!")
        return

    blocks = [r["blocks"] for r in results]
    averages = [r["average"] for r in results]
    stds = [r["std"] for r in results]

    best = min(results, key=lambda x: x["average"])

    plt.figure(figsize=(12, 6))

    plt.plot(
        blocks,
        averages,
        marker="o",
        markersize=4,
        linewidth=1.5,
        label="Average execution time"
    )

    if show_std:
        plt.errorbar(
            blocks,
            averages,
            yerr=stds,
            fmt="none",
            capsize=3,
            alpha=0.7,
            label="Standard deviation"
        )

    plt.scatter(
        best["blocks"],
        best["average"],
        color="red",
        s=100,
        zorder=5,
        label="Best average"
    )

    plt.annotate(
        f'Best: {best["blocks"]} blocks\n'
        f'{best["average"]:.6f} s',
        (best["blocks"], best["average"]),
        xytext=(10, 15),
        textcoords="offset points"
    )

    plt.title("CUDA K-means: Blocks vs Execution Time")
    plt.xlabel("Number of blocks")
    plt.ylabel("Execution time (seconds)")

    plt.grid(True, linestyle="--", alpha=0.5)
    plt.legend()
    plt.tight_layout()

    plt.savefig(output, dpi=300)

    print(f"\nGraph saved to: {output}")
    print(f'Best configuration: {best["blocks"]} blocks')
    print(f'Average time:       {best["average"]:.6f} s')
    print(f'Standard deviation: {best["std"]:.6f} s')
    print(f'Number of runs:     {best["runs"]}')

    plt.show()


def main():
    parser = argparse.ArgumentParser(
        description="Plot CUDA K-means benchmark results"
    )

    parser.add_argument(
        "--dir",
        default="./notebook/output files",
        help="Directory containing cuda_*.txt files"
    )

    parser.add_argument(
        "--std",
        action="store_true",
        help="Display standard deviation as error bars"
    )

    parser.add_argument(
        "--output",
        default="kmeans_benchmark.png",
        help="Output graph filename"
    )

    args = parser.parse_args()

    results = load_results(args.dir)

    if not results:
        print("No benchmark data found.")
        return

    print("\nBenchmark summary:")
    print(f'{"Blocks":>8} {"Runs":>6} {"Average (s)":>14} {"Std (s)":>14}')

    for r in results:
        print(
            f'{r["blocks"]:>8} '
            f'{r["runs"]:>6} '
            f'{r["average"]:>14.6f} '
            f'{r["std"]:>14.6f}'
        )

    plot_results(results, args.output, args.std)


if __name__ == "__main__":
    main()
