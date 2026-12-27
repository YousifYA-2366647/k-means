#!/bin/bash -l
#SBATCH --cluster=mindwell
#SBATCH --account=llp_h_pds
#SBATCH --nodes=4
#SBATCH --ntasks-per-node=192
#SBATCH --time=01:00:00
#SBATCH --error="%x.e%A"
#SBATCH --output="%x.o%A"

source /data/leuven/303/vsc30380/slurmhooks
module purge
module load GCC/14.3.0
module load OpenMPI

hostname
mpicxx --version 2>&1 | head -1

make clean
make
sed -i 's/\r$//' mpiwrapper.sh
chmod +x mpiwrapper.sh
REF=/data/leuven/303/vsc30380/kmeans_serial_reference
IN=../datasets/100000x5.csv
OUTPUT_DIR="./notebook/output files"
mkdir -p "$OUTPUT_DIR"
SEED=2364763
RUNS=10

$REF --input $IN --output t_ref_mpi.csv --k 10 --repetitions 20 --seed $SEED

for NP in 1 2 4 8 16 32 64 128 164 192; do
    OUT_TIMING="$OUTPUT_DIR/mpi_1node_${NP}.csv"
    : > "$OUT_TIMING"
    echo " Scenario 1 (1 node): NP=$NP"
    mpirun -n $NP hostname | sort | uniq -c
    for run in $(seq 1 $RUNS); do
        EXECUTABLE=./kmeans_mpi ./mpiwrapper.sh \
            --input $IN --output t_mine_mpi.csv --k 10 --repetitions 20 --seed $SEED --threads $NP \
            >> "$OUT_TIMING"
        if ! cmp -s t_mine_mpi.csv t_ref_mpi.csv; then
            echo "wrong output NP=$NP run=$run" >&2
        fi
    done
done

export OMPI_MCA_rmaps_base_mapping_policy=node

for NP in 4 8 16 32 64 128 164 192; do
    OUT_TIMING="$OUTPUT_DIR/mpi_4nodes_${NP}.csv"
    : > "$OUT_TIMING"
    echo "4 nodes map by nodeNP=$NP"
    mpirun -n $NP hostname | sort | uniq -c
    for run in $(seq 1 $RUNS); do
        EXECUTABLE=./kmeans_mpi ./mpiwrapper.sh \
            --input $IN --output t_mine_mpi.csv --k 10 --repetitions 20 --seed $SEED --threads $NP \
            >> "$OUT_TIMING"
        if ! cmp -s t_mine_mpi.csv t_ref_mpi.csv; then
            echo "wrong output NP=$NP run=$run" >&2
        fi
    done
done
