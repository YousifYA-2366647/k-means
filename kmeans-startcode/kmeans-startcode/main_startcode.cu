#include <iostream>
#include <fstream>
#include <string>
#include <vector>
#include <limits>
#include <cstdlib>
#include "CSVReader.hpp"
#include "CSVWriter.hpp"
#include "rng.h"
#include "timer.h"

void usage()
{
	std::cerr << R"XYZ(
Usage:

  kmeans --input inputfile.csv --output outputfile.csv --k numclusters --repetitions numrepetitions --seed seed [--blocks numblocks] [--threads numthreads]

Arguments:

 --input:

   Specifies input CSV file, number of rows represents number of points, the
   number of columns is the dimension of each point.

 --output:

   Output CSV file, just a single row, with as many entries as the number of
   points in the input file. Each entry is the index of the cluster to which
   the point belongs.

 --k:

   The number of clusters that should be identified.

 --repetitions:

   The number of times the k-means algorithm is repeated; the best clustering
   is kept.

 --blocks:

   The number of blocks that is used for the kernels.

 --threads:

   The number of threads per block.

 --seed:

   Specifies a seed for the random number generator, to be able to get
   reproducible results.

)XYZ";
	exit(-1);
}

// Helper function to read input file into allData, setting number of detected
// rows and columns.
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

__device__ double squaredDistanceKernel(const double *a, const double *b, size_t dim) {
	double sum = 0;
	for (size_t d = 0; d < dim; d++) {
		double diff = a[d] - b[d];
		sum += diff * diff;
	}
	return sum;
}

__global__ void clusterAssignmentKernel(const double* allData, const double* centroids, int* clusters, double* distances,
                                        int* changed, const int* active,
                                        size_t numRows, size_t numCols, int numClusters, int repetitions) {
	size_t stride = (size_t)gridDim.x * blockDim.x;
	size_t total = (size_t)repetitions * numRows;

	for (size_t id = (size_t)blockIdx.x * blockDim.x + threadIdx.x; id < total; id += stride) {
		size_t r = id / numRows;
		size_t p = id % numRows;

		if (!active[r]) continue;

		const double* point = &allData[p * numCols];
		const double* repCentroids = &centroids[r * numClusters * numCols];

		int bestCluster = 0;
		double bestDist = squaredDistanceKernel(point, repCentroids, numCols);

		for (int c = 1; c < numClusters; c++) {
			double dist = squaredDistanceKernel(point, &repCentroids[c * numCols], numCols);

			if (dist < bestDist) {
				bestDist = dist;
				bestCluster = c;
			}
		}

		if (clusters[id] != bestCluster)
			changed[r] = 1;

		clusters[id] = bestCluster;
		distances[id] = bestDist;
	}
}

__global__ void finishStepKernel(const double* distances, const int* changed, int* active, double* distSquaredSum,
                                 int* steps, size_t numRows, int repetitions) {
	size_t stride = (size_t)gridDim.x * blockDim.x;

	for (size_t r = (size_t)blockIdx.x * blockDim.x + threadIdx.x; r < (size_t)repetitions; r += stride) {
		if (!active[r]) continue;

		double sum = 0;
		for (size_t p = 0; p < numRows; p++)
			sum += distances[r * numRows + p];

		distSquaredSum[r] = sum;
		steps[r]++;

		if (!changed[r])
			active[r] = 0;
	}
}

__global__ void updateCentroidsKernel(const double* allData, const int* clusters, const int* active, double* centroids,
                                      size_t numRows, size_t numCols, int numClusters, int repetitions) {
	size_t stride = (size_t)gridDim.x * blockDim.x;
	size_t perRep = (size_t)numClusters * numCols;
	size_t total = (size_t)repetitions * perRep;

	for (size_t id = (size_t)blockIdx.x * blockDim.x + threadIdx.x; id < total; id += stride) {
		size_t r = id / perRep;
		size_t rem = id % perRep;
		int c = (int)(rem / numCols);
		size_t d = rem % numCols;

		if (!active[r]) continue;

		double sum = 0;
		size_t count = 0;

		for (size_t p = 0; p < numRows; p++) {
			if (clusters[r * numRows + p] == c) {
				sum += allData[p * numCols + d];
				count++;
			}
		}

		if (count > 0)
			centroids[id] = sum / count;
	}
}

int kmeans(Rng &rng, const std::string &inputFile, const std::string &outputFileName,
           int numClusters, int repetitions, int numBlocks, int numThreads)
{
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

	Timer timer;

	double bestDistSquaredSum = std::numeric_limits<double>::max(); // can only get better
	std::vector<int> bestClusters(numRows);
	std::vector<size_t> stepsPerRepetition(repetitions); // to save the number of steps each rep needed

	// Pick the random centroids of all repetitions up front, in the same order
	// as a sequential run would do, so results are reproducible.
	std::vector<size_t> picked(numClusters);
	std::vector<double> centroids((size_t)repetitions * numClusters * numCols);

	for (int r = 0; r < repetitions; r++)
	{
		rng.pickRandomIndices(numRows, picked);

		for (int c = 0; c < numClusters; c++)
			for (size_t d = 0; d < numCols; d++)
				centroids[((size_t)r * numClusters + c) * numCols + d] = allData[picked[c] * numCols + d];
	}

	std::vector<int> clusters((size_t)repetitions * numRows, -1);
	std::vector<int> active(repetitions, 1);
	std::vector<int> steps(repetitions, 0);
	std::vector<double> distSquaredSum(repetitions, 0.0);

	double* allDataPointer;
	double* centroidsPointer;
	double* distancesPointer;
	double* distSquaredSumPointer;

	int* clustersPointer;
	int* changedPointer;
	int* activePointer;
	int* stepsPointer;

	cudaMalloc(&allDataPointer, numRows * numCols * sizeof(double));
	cudaMalloc(&centroidsPointer, (size_t)repetitions * numClusters * numCols * sizeof(double));
	cudaMalloc(&distancesPointer, (size_t)repetitions * numRows * sizeof(double));
	cudaMalloc(&distSquaredSumPointer, repetitions * sizeof(double));

	cudaMalloc(&clustersPointer, (size_t)repetitions * numRows * sizeof(int));
	cudaMalloc(&changedPointer, repetitions * sizeof(int));
	cudaMalloc(&activePointer, repetitions * sizeof(int));
	cudaMalloc(&stepsPointer, repetitions * sizeof(int));

	cudaMemcpy(allDataPointer, allData.data(), numRows * numCols * sizeof(double), cudaMemcpyHostToDevice);
	cudaMemcpy(centroidsPointer, centroids.data(), centroids.size() * sizeof(double), cudaMemcpyHostToDevice);
	cudaMemcpy(clustersPointer, clusters.data(), clusters.size() * sizeof(int), cudaMemcpyHostToDevice);
	cudaMemcpy(activePointer, active.data(), repetitions * sizeof(int), cudaMemcpyHostToDevice);
	cudaMemcpy(stepsPointer, steps.data(), repetitions * sizeof(int), cudaMemcpyHostToDevice);
	cudaMemcpy(distSquaredSumPointer, distSquaredSum.data(), repetitions * sizeof(double), cudaMemcpyHostToDevice);

	// All repetitions advance together, one k-means step at a time, until
	// every repetition has converged.
	bool anyActive = true;
	while (anyActive)
	{
		cudaMemset(changedPointer, 0, repetitions * sizeof(int));

		clusterAssignmentKernel<<<numBlocks, numThreads>>>(
			allDataPointer, 
			centroidsPointer, 
			clustersPointer, 
			distancesPointer,
		    changedPointer, 
			activePointer, 
			numRows, 
			numCols, 
			numClusters, 
			repetitions
		);

		finishStepKernel<<<numBlocks, numThreads>>>(
			distancesPointer, 
			changedPointer, 
			activePointer, 
			distSquaredSumPointer,
			stepsPointer, 
			numRows, 
			repetitions
		);

		updateCentroidsKernel<<<numBlocks, numThreads>>>(
			allDataPointer, 
			clustersPointer, 
			activePointer, 
			centroidsPointer,
		    numRows, 
			numCols, 
			numClusters, 
			repetitions
		);

		cudaMemcpy(active.data(), activePointer, repetitions * sizeof(int), cudaMemcpyDeviceToHost);

		anyActive = false;
		for (int r = 0; r < repetitions; r++)
			if (active[r])
				anyActive = true;
	}

	cudaMemcpy(clusters.data(), clustersPointer, clusters.size() * sizeof(int), cudaMemcpyDeviceToHost);
	cudaMemcpy(steps.data(), stepsPointer, repetitions * sizeof(int), cudaMemcpyDeviceToHost);
	cudaMemcpy(distSquaredSum.data(), distSquaredSumPointer, repetitions * sizeof(double), cudaMemcpyDeviceToHost);

	cudaFree(allDataPointer);
	cudaFree(centroidsPointer);
	cudaFree(distancesPointer);
	cudaFree(distSquaredSumPointer);
	cudaFree(clustersPointer);
	cudaFree(changedPointer);
	cudaFree(activePointer);
	cudaFree(stepsPointer);

	// Keep the best of the repetitions
	for (int r = 0; r < repetitions; r++)
	{
		stepsPerRepetition[r] = steps[r];

		if (distSquaredSum[r] < bestDistSquaredSum)
		{
			bestDistSquaredSum = distSquaredSum[r];
			for (size_t p = 0; p < numRows; p++)
				bestClusters[p] = clusters[(size_t)r * numRows + p];
		}
	}

	timer.stop();

	std::cerr << "# Type,blocks,threads,file,seed,clusters,repetitions,bestdistsquared,timeinseconds" << std::endl;
	std::cout << "cuda," << numBlocks << "," << numThreads << "," << inputFile << ","
			  << rng.getUsedSeed() << "," << numClusters << ","
		      << repetitions << "," << bestDistSquaredSum << "," << timer.durationNanoSeconds()/1e9
			  << std::endl;

	// Write the number of steps per repetition, kind of a signature of the work involved
	csvOutputFile.write(stepsPerRepetition, "# Steps: ");
	csvOutputFile.write(bestClusters);
	return 0;
}

int mainCxx(const std::vector<std::string> &args)
{
	if (args.size()%2 != 0)
		usage();

	std::string inputFileName, outputFileName;
	unsigned long seed = 0;

	int numClusters = -1, repetitions = -1;
	int numBlocks = 1, numThreads = 1;
	for (int i = 0 ; i < args.size() ; i += 2)
	{
		if (args[i] == "--input")
			inputFileName = args[i+1];
		else if (args[i] == "--output")
			outputFileName = args[i+1];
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
			      numBlocks, numThreads);
}

int main(int argc, char *argv[])
{
	std::vector<std::string> args;
	for (int i = 1 ; i < argc ; i++)
		args.push_back(argv[i]);

	return mainCxx(args);
}