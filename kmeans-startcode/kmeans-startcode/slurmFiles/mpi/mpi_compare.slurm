#!/bin/bash -l
#SBATCH --cluster=mindwell
#SBATCH --account=llp_h_pds
#SBATCH --nodes=1
#SBATCH --ntasks-per-node=8
#SBATCH --time=00:15:00
#SBATCH --error="%x.e%A"
#SBATCH --output="%x.o%A"

source /data/leuven/303/vsc30380/slurmhooks
module purge
module load GCC/14.3.0
module load OpenMPI
module load Python

hostname
mpicxx --version 2>&1 | head -1

make clean
make

sed -i 's/\r$//' mpiwrapper.sh
chmod +x mpiwrapper.sh compare.py

REF=/data/leuven/303/vsc30380/kmeans_serial_reference
IN=../datasets/100000x5.csv
SEED=2364763

echo "correctheid test"
EXECUTABLE=./kmeans_mpi python3 compare.py $REF ./mpiwrapper.sh \
    --input $IN \
    --output cmp_mpi.csv \
    --k 10 \
    --repetitions 20 \
    --seed $SEED \
    --threads 8 \
    --trace cmp_mpi_trace.csv \
    --centroidtrace cmp_mpi_centroidtrace.csv
