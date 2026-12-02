#!/bin/bash -l
#SBATCH --account=llp_h_pds
#SBATCH --cluster=wice
#SBATCH --partition=gpu_a100
#SBATCH --gpus-per-node=1
#SBATCH --ntasks-per-node=1
#SBATCH --nodes=1
#SBATCH --time=00:40:00
#SBATCH --error="%x.e%A"
#SBATCH --output="%x.o%A"

source /data/leuven/303/vsc30380/slurmhooks
module purge
module load GCC/14.3.0
module load CUDA/12.9.1
hostname

REF=/data/leuven/303/vsc30380/kmeans_serial_reference
IN=../datasets/1M_1000000x4.csv
OUTPUT_DIR="./notebook/output files"
SEED=2364763
RUNS=5

nvcc -std=c++14 -O3 -DNDEBUG \
    -gencode arch=compute_60,code=sm_60 \
    -gencode arch=compute_70,code=sm_70 \
    -gencode arch=compute_80,code=sm_80 \
    -gencode arch=compute_90,code=sm_90 \
    -gencode arch=compute_90,code=compute_90 \
    -o kmeans_cuda main_startcode.cu rng.cpp \
    || { echo "Compilation failed"; exit 1; }

for b in $(seq 1 5 120); do
    BLOCKS=$((b * 32))
    OUTPUT="$OUTPUT_DIR/cuda_${BLOCKS}_1M_a.txt"

    for run in $(seq 1 "$RUNS"); do
        echo "Run $run/$RUNS"

        ./kmeans_cuda --input $IN --output t_mine.csv --k 10 --repetitions 20 --seed $SEED --blocks $BLOCKS --threads 256 >> "$OUTPUT"
    done
done
