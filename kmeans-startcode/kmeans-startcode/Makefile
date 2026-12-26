# -std=c++14: we're limiting ourselves to c++14, since that's what the 
#             GCC compiler on the VSC supports.
# -DNDEBUG: turns off e.g. assertion checks
# -O3: enables optimizations in the compiler
CXX=mpicxx
# Settings for optimized build
FLAGS=-O3 -DNDEBUG -std=c++14 

# Settings for a debug build
#FLAGS=-g -std=c++14

all: kmeans_mpi

clean:
	rm -f kmeans_mpi

kmeans_mpi: main_startcode_mpi.cpp rng.cpp
	$(CXX) $(FLAGS) -o kmeans_mpi main_startcode_mpi.cpp rng.cpp