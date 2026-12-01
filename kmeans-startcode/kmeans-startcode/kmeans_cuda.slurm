#!/bin/bash -l
#SBATCH --account=llp_h_pds
#SBATCH --cluster=wice
#SBATCH --partition=gpu_a100
#SBATCH --gpus-per-node=1
#SBATCH --ntasks-per-node=1
#SBATCH --nodes=1
#SBATCH --time=00:30:00
#SBATCH --error="%x.e%A"
#SBATCH --output="%x.o%A"

source /data/leuven/303/vsc30380/slurmhooks
module purge
module load GCC/14.3.0
module load CUDA/12.9.1
hostname

REF=/data/leuven/303/vsc30380/kmeans_serial_reference
IN=../datasets/3M_3000000x6.csv
SEED=2364763
BLOCKS=256
THREADS=256

nvcc -std=c++14 -O3 -DNDEBUG -gencode arch=compute_75,code=sm_75 -o kmeans_cuda main_startcode.cu rng.cpp || { echo "Compilation failed"; exit 1; }

for t in 64 128 256 512 1024; do
  for b in 40 80 160 320 640; do
    ./kmeans --input data.csv --output out.csv --k 8 --repetitions 20 --seed 42 --blocks $b --threads $t
  done
done