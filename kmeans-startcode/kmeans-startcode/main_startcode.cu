#include <iostream>
#include <fstream>
#include <string>
#include <vector>
#include <limits>
#include <cstdlib>
#include <cuda_runtime.h>
#include "CSVReader.hpp"
#include "CSVWriter.hpp"
#include "rng.h"
#include "timer.h"

// Simple helper so that every CUDA call is checked
#ifdef NDEBUG
#define CUDA_CHECK(call) (call)
#else
#define CUDA_CHECK(call)                                                      \
	do {                                                                      \
		cudaError_t err_ = (call);                                            \
		if (err_ != cudaSuccess)                                              \
		{                                                                     \
			std::cerr << "CUDA error: " << cudaGetErrorString(err_)           \
			          << " at " << __FILE__ << ":" << __LINE__ << std::endl;  \
			exit(-1);                                                         \
		}                                                                     \
	} while (0)
#endif

void usage()
{
	std::cerr << R"XYZ(
Usage:

  kmeans --input inputfile.csv --output outputfile.csv --k numclusters --repetitions numrepetitions --seed seed [--blocks numblocks] [--threads numthreads] [--trace clusteridxdebug.csv] [--centroidtrace centroiddebug.csv]

Arguments:

 --input:
 
   Specifies input CSV file, number of rows represents number of points, the
   number of columns is the dimension of each point.

 --output:

   Output CSV file, just a single row, with as many entries as the number of
   points in the input file. Each entry is the index of the cluster to which
   the point belongs. The script 'visualize_clusters.py' can show this final
   clustering.

 --k:

   The number of clusters that should be identified.

 --repetitions:

   The number of times the k-means algorithm is repeated; the best clustering
   is kept.

 --blocks:

   Only relevant in CUDA version, specifies the number of blocks that can be
   used.

 --threads:

   Not relevant for the serial version. For the OpenMP version, this number 
   of threads should be used. For the CUDA version, this is the number of 
   threads per block. For the MPI executable, this should be ignored, but
   the wrapper script 'mpiwrapper.sh' can inspect this to run 'mpirun' with
   the correct number of processes.

 --seed:

   Specifies a seed for the random number generator, to be able to get 
   reproducible results.

 --trace:

   Debug option - do NOT use this when timing your program!

   For each repetition, the k-means algorithm goes through a sequence of 
   increasingly better cluster assignments. If this option is specified, this
   sequence of cluster assignments should be written to a CSV file, similar
   to the '--output' option. Instead of only having one line, there will be
   as many lines as steps in this sequence. If multiple repetitions are
   specified, only the results of the first repetition should be logged
   for clarity. The 'visualize_clusters.py' program can help to visualize
   the data logged in this file.

 --centroidtrace:

   Debug option - do NOT use this when timing your program!

   Should also only log data during the first repetition. The resulting CSV 
   file first logs the randomly chosen centroids from the input data, and for
   each step in the sequence, the updated centroids are logged. The program 
   'visualize_centroids.py' can be used to visualize how the centroids change.
   
)XYZ";
	exit(-1);
}

// Helper function to read input file into allData, setting number of detected
// rows and columns. Feel free to use, adapt or ignore
void readData(std::ifstream &input, std::vector<double> &allData, size_t &numRows, size_t &numCols)
{
	if (!input.is_open())
		throw std::runtime_error("Input file is not open");

	allData.resize(0);
	numRows = 0;
	numCols = -1;

	CSVReader inReader(input);
	int numColsExpected = -1;
	int line = 1;
	std::vector<double> row;

	while (inReader.read(row))
	{
		if (numColsExpected == -1)
		{
			numColsExpected = row.size();
			if (numColsExpected <= 0)
				throw std::runtime_error("Unexpected error: 0 columns");
		}
		else if (numColsExpected != (int)row.size())
			throw std::runtime_error("Incompatible number of colums read in line " + std::to_string(line) + ": expecting " + std::to_string(numColsExpected) + " but got " + std::to_string(row.size()));

		for (auto x : row)
			allData.push_back(x);

		line++;
	}

	numRows = (size_t)allData.size()/numColsExpected;
	numCols = (size_t)numColsExpected;
}

FileCSVWriter openDebugFile(const std::string &n)
{
	FileCSVWriter f;

	if (n.length() != 0)
	{
		f.open(n);
		if (!f.is_open())
			std::cerr << "WARNING: Unable to open debug file " << n << std::endl;
	}
	return f;
}

__device__ double squaredDistanceDevice(const double *a, const double *b, size_t dim) {
	double sum = 0;
	for (size_t d = 0; d < dim; d++)
	{
		double diff = a[d] - b[d];
		sum += diff * diff;
	}
	return sum;
}

__global__ void initCentroidsKernel(const double *data, const size_t *picked, double *centroids,
                                    int repetitions, int numClusters, size_t dim)
{
	size_t total = (size_t)repetitions * numClusters * dim;
	int id = blockIdx.x * (size_t)blockDim.x + threadIdx.x;

	for (size_t i = id; i < total; i += (size_t)gridDim.x * blockDim.x)
	{
		size_t repClusterIndex = i / dim;
		size_t d = i % dim;
		centroids[i] = data[picked[repClusterIndex] * dim + d];
	}
}

__global__ void getClosestClusterKernel(const double *data, const double *centroids, int *clusters, double *pointDist,
                                     const int *active, int *changed,
                                     int repetitions, size_t numRows, int numClusters, size_t dim)
{
	size_t total = (size_t)repetitions * numRows;
	int id = blockIdx.x * (size_t)blockDim.x + threadIdx.x;

	for (size_t i = id; i < total; i += (size_t)gridDim.x * blockDim.x)
	{
		size_t repIndex = i / numRows;
		size_t pointIndex = i % numRows;

		if (!active[repIndex])
			continue; // this repetition already converged, no need to still check it

		const double *point = &data[pointIndex * dim];
		const double *cents = &centroids[repIndex * numClusters * dim];

		int best = 0;
		double bestDist = squaredDistanceDevice(point, &cents[0], dim);
		for (int c = 1; c < numClusters; c++)
		{
			double dist = squaredDistanceDevice(point, &cents[c * dim], dim);
			if (dist < bestDist)
			{
				bestDist = dist;
				best = c;
			}
		}

		pointDist[i] = bestDist;
		if (clusters[i] != best)
		{
			clusters[i] = best;
			changed[repIndex] = 1;
		}
	}
}

__global__ void finishStepKernel(int *active, int *changed, size_t *steps, int repetitions)
{
	int id = blockIdx.x * blockDim.x + threadIdx.x;

	for (int r = id; r < repetitions; r += gridDim.x * blockDim.x)
	{
		if (!active[r])
			continue; // again, already converged, no need to check
		steps[r]++;
		if (!changed[r])
			active[r] = 0;
		changed[r] = 0;
	}
}

__global__ void updateCentroidsKernel(const double *data, const int *clusters, const int *active, double *centroids,
                                      int repetitions, size_t numRows, int numClusters, size_t dim)
{
	size_t total = (size_t)repetitions * numClusters * dim;
	int id = blockIdx.x * (size_t)blockDim.x + threadIdx.x;

	for (size_t i = id; i < total; i += (size_t)gridDim.x * blockDim.x)
	{
		size_t repIndex = i / ((size_t)numClusters * dim);
		size_t rem = i % ((size_t)numClusters * dim);
		int targetCluster = (int)(rem / dim);
		size_t d = rem % dim;

		if (!active[repIndex])
			continue;

		double sum = 0.0;
		size_t count = 0;
		const int *cluster = &clusters[repIndex * numRows];
		for (size_t p = 0; p < numRows; p++)
		{
			if (cluster[p] == targetCluster)
			{
				sum += data[p * dim + d];
				count++;
			}
		}

		if (count > 0)
			centroids[i] = sum / count;
	}
}

__global__ void sumDistancesKernel(const double *pointDist, double *distSums, int repetitions, size_t numRows)
{
	int id = blockIdx.x * (size_t)blockDim.x + threadIdx.x;

	for (size_t r = id; r < repetitions; r += (size_t)gridDim.x * blockDim.x)
	{
		double sum = 0;
		for (size_t p = 0; p < numRows; p++)
			sum += pointDist[r * numRows + p];
		distSums[r] = sum;
	}
}


int kmeans(Rng &rng, const std::string &inputFile, const std::string &outputFileName,
           int numClusters, int repetitions, int numBlocks, int numThreads,
           const std::string &centroidDebugFileName, const std::string &clusterDebugFileName)
{
	FileCSVWriter centroidDebugFile = openDebugFile(centroidDebugFileName);
	FileCSVWriter clustersDebugFile = openDebugFile(clusterDebugFileName);

	FileCSVWriter csvOutputFile(outputFileName);
	if (!csvOutputFile.is_open())
	{
		std::cerr << "Unable to open output file " << outputFileName << std::endl;
		return -1;
	}

	std::vector<double> allData;

	std::ifstream input(inputFile);
	size_t numRows, numCols;

	readData(input, allData, numRows, numCols);

	if (numBlocks < 1)
		numBlocks = 1;
	if (numThreads < 1)
		numThreads = 1;

	Timer timer;

	double bestDistSquaredSum = std::numeric_limits<double>::max();
	std::vector<int> bestClusters(numRows);
	std::vector<size_t> stepsPerRepetition(repetitions);

	std::vector<size_t> picked(numClusters);
	std::vector<double> centroids(numClusters * numCols);
	std::vector<int> clusters(numRows);
	std::vector<int> initialClusters((size_t)repetitions * numRows, -1);

	std::vector<size_t> allPicked((size_t)repetitions * numClusters);
	for (int r = 0 ; r < repetitions ; r++)
	{
		rng.pickRandomIndices(numRows, picked);
		for (int c = 0; c < numClusters; c++)
			allPicked[(size_t)r * numClusters + c] = picked[c];
	}

	double *d_data, *d_centroids, *d_pointDist, *d_distSums;
	size_t *d_picked, *d_steps;
	int *d_clusters, *d_active, *d_changed;

	CUDA_CHECK(cudaMalloc(&d_data, allData.size() * sizeof(double)));
	CUDA_CHECK(cudaMalloc(&d_picked, allPicked.size() * sizeof(size_t)));
	CUDA_CHECK(cudaMalloc(&d_centroids, (size_t)repetitions * numClusters * numCols * sizeof(double)));
	CUDA_CHECK(cudaMalloc(&d_clusters, (size_t)repetitions * numRows * sizeof(int)));
	CUDA_CHECK(cudaMalloc(&d_pointDist, (size_t)repetitions * numRows * sizeof(double)));
	CUDA_CHECK(cudaMalloc(&d_distSums, repetitions * sizeof(double)));
	CUDA_CHECK(cudaMalloc(&d_steps, repetitions * sizeof(size_t)));
	CUDA_CHECK(cudaMalloc(&d_active, repetitions * sizeof(int)));
	CUDA_CHECK(cudaMalloc(&d_changed, repetitions * sizeof(int)));

	CUDA_CHECK(cudaMemcpy(d_data, allData.data(), allData.size() * sizeof(double), cudaMemcpyHostToDevice));
	CUDA_CHECK(cudaMemcpy(d_picked, allPicked.data(), allPicked.size() * sizeof(size_t), cudaMemcpyHostToDevice));

	std::vector<int> hostActive(repetitions, 1);
	CUDA_CHECK(cudaMemcpy(d_active, hostActive.data(), repetitions * sizeof(int), cudaMemcpyHostToDevice));
	CUDA_CHECK(cudaMemcpy(d_clusters, initialClusters.data(), initialClusters.size() * sizeof(int), cudaMemcpyHostToDevice));
	CUDA_CHECK(cudaMemset(d_changed, 0, repetitions * sizeof(int)));
	CUDA_CHECK(cudaMemset(d_steps, 0, repetitions * sizeof(size_t)));

	initCentroidsKernel<<<numBlocks, numThreads>>>(d_data, d_picked, d_centroids, repetitions, numClusters, numCols);
	CUDA_CHECK(cudaGetLastError());

	if (centroidDebugFile.is_open())
	{
		CUDA_CHECK(cudaMemcpy(centroids.data(), d_centroids, numClusters * numCols * sizeof(double), cudaMemcpyDeviceToHost));
		centroidDebugFile.write(centroids, numCols);
	}

	bool anyActive = true;
	bool firstRep = true;
	while (anyActive)
	{
		getClosestClusterKernel<<<numBlocks, numThreads>>>(d_data, d_centroids, d_clusters, d_pointDist, d_active, d_changed, repetitions, numRows, numClusters, numCols);
		
		finishStepKernel<<<numBlocks, numThreads>>>(d_active, d_changed, d_steps, repetitions);
		
		CUDA_CHECK(cudaGetLastError());

		CUDA_CHECK(cudaMemcpy(hostActive.data(), d_active, repetitions * sizeof(int), cudaMemcpyDeviceToHost));

		if (clustersDebugFile.is_open() && firstRep)
		{
			CUDA_CHECK(cudaMemcpy(clusters.data(), d_clusters, numRows * sizeof(int), cudaMemcpyDeviceToHost));
			clustersDebugFile.write(clusters);
		}

		anyActive = false;
		for (int r = 0; r < repetitions; r++)
			if (hostActive[r])
			{
				anyActive = true;
				break;
			}

		if (!anyActive)
			break;

		updateCentroidsKernel<<<numBlocks, numThreads>>>(d_data, d_clusters, d_active, d_centroids, repetitions, numRows, numClusters, numCols);
		
		CUDA_CHECK(cudaGetLastError());

		if (centroidDebugFile.is_open() && hostActive[0])
		{
			CUDA_CHECK(cudaMemcpy(centroids.data(), d_centroids, numClusters * numCols * sizeof(double), cudaMemcpyDeviceToHost));
			centroidDebugFile.write(centroids, numCols);
		}

		firstRep = hostActive[0] != 0;
	}

	centroidDebugFile.close();
	clustersDebugFile.close();

	sumDistancesKernel<<<numBlocks, numThreads>>>(d_pointDist, d_distSums, repetitions, numRows);
	
	CUDA_CHECK(cudaGetLastError());

	std::vector<double> distSquaredSums(repetitions);
	std::vector<int> allClusters((size_t)repetitions * numRows);
	CUDA_CHECK(cudaMemcpy(distSquaredSums.data(), d_distSums, repetitions * sizeof(double), cudaMemcpyDeviceToHost));
	CUDA_CHECK(cudaMemcpy(stepsPerRepetition.data(), d_steps, repetitions * sizeof(size_t), cudaMemcpyDeviceToHost));
	CUDA_CHECK(cudaMemcpy(allClusters.data(), d_clusters, allClusters.size() * sizeof(int), cudaMemcpyDeviceToHost));

	for (int r = 0; r < repetitions; r++)
	{
		if (distSquaredSums[r] < bestDistSquaredSum)
		{
			bestDistSquaredSum = distSquaredSums[r];
			bestClusters.assign(allClusters.begin() + (size_t)r * numRows, allClusters.begin() + (size_t)(r + 1) * numRows);
		}
	}

	CUDA_CHECK(cudaFree(d_data));
	CUDA_CHECK(cudaFree(d_picked));
	CUDA_CHECK(cudaFree(d_centroids));
	CUDA_CHECK(cudaFree(d_clusters));
	CUDA_CHECK(cudaFree(d_pointDist));
	CUDA_CHECK(cudaFree(d_distSums));
	CUDA_CHECK(cudaFree(d_steps));
	CUDA_CHECK(cudaFree(d_active));
	CUDA_CHECK(cudaFree(d_changed));

	timer.stop();

	std::cerr << "# Type,blocks,threads,file,seed,clusters,repetitions,bestdistsquared,timeinseconds" << std::endl;
	std::cout << "cuda," << numBlocks << "," << numThreads << "," << inputFile << "," 
			  << rng.getUsedSeed() << "," << numClusters << ","
		      << repetitions << "," << bestDistSquaredSum << "," << timer.durationNanoSeconds()/1e9
			  << std::endl;

	csvOutputFile.write(stepsPerRepetition, "# Steps: ");
	csvOutputFile.write(bestClusters);
	return 0;
}

int mainCxx(const std::vector<std::string> &args)
{
	if (args.size()%2 != 0)
		usage();

	std::string inputFileName, outputFileName, centroidTraceFileName, clusterTraceFileName;
	unsigned long seed = 0;

	int numClusters = -1, repetitions = -1;
	int numBlocks = 1, numThreads = 1;
	for (int i = 0 ; i < args.size() ; i += 2)
	{
		if (args[i] == "--input")
			inputFileName = args[i+1];
		else if (args[i] == "--output")
			outputFileName = args[i+1];
		else if (args[i] == "--centroidtrace")
			centroidTraceFileName = args[i+1];
		else if (args[i] == "--trace")
			clusterTraceFileName = args[i+1];
		else if (args[i] == "--k")
			numClusters = stoi(args[i+1]);
		else if (args[i] == "--repetitions")
			repetitions = stoi(args[i+1]);
		else if (args[i] == "--seed")
			seed = stoul(args[i+1]);
		else if (args[i] == "--blocks")
			numBlocks = stoi(args[i+1]);
		else if (args[i] == "--threads")
			numThreads = stoi(args[i+1]);
		else
		{
			std::cerr << "Unknown argument '" << args[i] << "'" << std::endl;
			return -1;
		}
	}

	if (inputFileName.length() == 0 || outputFileName.length() == 0 || numClusters < 1 || repetitions < 1 || seed == 0)
		usage();

	Rng rng(seed);

	return kmeans(rng, inputFileName, outputFileName, numClusters, repetitions,
			      numBlocks, numThreads, centroidTraceFileName, clusterTraceFileName);
}

int main(int argc, char *argv[])
{
	std::vector<std::string> args;
	for (int i = 1 ; i < argc ; i++)
		args.push_back(argv[i]);

	return mainCxx(args);
}