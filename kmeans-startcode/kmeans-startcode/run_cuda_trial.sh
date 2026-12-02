
#!/bin/bash

set -euo pipefail

IN="../datasets/3M_3000000x6.csv"
SEED=2364763
OUTPUT_DIR="./notebook/output files/cuda"
RUNS=3
THREADS=256

echo "CUDA benchmarks:"

for b in $(seq 1 10 120); do
    BLOCK=$((b * 32))
    OUTPUT="$OUTPUT_DIR/cuda_${BLOCK}_3M.txt"

    clear

    echo "Testing $BLOCK blocks ($RUNS runs)..."

    # Clear previous results
    > "$OUTPUT"

    for run in $(seq 1 "$RUNS"); do
        echo "  Run $run/$RUNS"

        ./kmeans_trial \
            --input "$IN" \
            --output t_mine.csv \
            --k 10 \
            --repetitions 20 \
            --seed "$SEED" \
            --blocks "$BLOCK" \
            --threads "$THREADS" \
            >> "$OUTPUT"
    done

done

echo ""
echo "All CUDA benchmarks completed!"
echo "Results saved in: $OUTPUT_DIR"
