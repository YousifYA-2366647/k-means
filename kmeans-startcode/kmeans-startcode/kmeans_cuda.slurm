#!/bin/bash -l
#SBATCH --account=llp_h_pds
#SBATCH --cluster=wice
#SBATCH --partition=gpu_a100
#SBATCH --gpus-per-node=1
#SBATCH --ntasks-per-node=1
#SBATCH --nodes=1
#SBATCH --time=00:05:00
#SBATCH --error="%x.e%A"
#SBATCH --output="%x.o%A"

source /data/leuven/303/vsc30380/slurmhooks
module purge
module load GCC/14.3.0
module load CUDA/12.9.1
hostname

REF=/data/leuven/303/vsc30380/kmeans_serial_reference
IN=../datasets/100000x5.csv
SEED=2364763
BLOCKS=64
THREADS=256

nvcc -std=c++14 -O3 -DNDEBUG -gencode arch=compute_75,code=sm_75 -o kmeans_cuda main_startcode.cu rng.cpp || { echo "Compilation failed"; exit 1; }

for i in $(seq 1 10); do
  echo "RUN $i"
  ./kmeans_cuda --input $IN --output t_mine.csv --k 10 --repetitions 20 --seed $SEED --blocks $BLOCKS --threads $THREADS
  $REF          --input $IN --output t_ref.csv  --k 10 --repetitions 20 --seed $SEED --threads 16
done

cmp t_mine.csv t_ref.csv && echo "juiste output"
