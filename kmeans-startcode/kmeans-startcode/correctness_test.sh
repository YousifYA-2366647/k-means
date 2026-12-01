
#!/bin/bash

set -euo pipefail

IN="../datasets/1M_1000000x4.csv"
SEED=2364763
OUTPUT_DIR="./notebook/output files"
RUNS=3
BLOCKS=256
THREADS=256

echo "CUDA:"

./kmeans_trial --input "$IN" --output t_mine_cuda.csv --k 10 --repetitions 20 --seed "$SEED" --blocks 256 --threads 256

echo ""
echo ""
echo "OPENMP:"

./kmeans --input "$IN" --output t_mine_omp.csv --k 10 --repetitions 20 --seed "$SEED" --threads 16

cmp t_mine_cuda.csv t_mine_omp.csv && echo "juiste output"