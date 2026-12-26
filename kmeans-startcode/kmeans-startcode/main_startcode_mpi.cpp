#include <iostream>
#include <fstream>
#include <string>
#include <cstdlib>
#include <climits>
#include <limits>
#include <vector>
#include "CSVReader.hpp"
#include "CSVWriter.hpp"
#include "rng.h"
#include "timer.h"
#include <mpi.h>

void usage()
{
	int rank;
	MPI_Comm_rank(MPI_COMM_WORLD, &rank);
	if (rank == 0)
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
	MPI_Finalize();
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

void openDebugFile(const std::string &n, FileCSVWriter &f)
{
	if (n.length() != 0)
	{
		f.open(n);
		if (!f.is_open())
			std::cerr << "WARNING: Unable to open debug file " << n << std::endl;
	}
}

double squaredDistance(const double *a, const double *b, size_t dim) {
	double sum = 0;
	for (size_t d = 0; d < dim; d++)
	{
		double diff = a[d] - b[d];
		sum += diff * diff;
	}
	return sum;
}

int getClosestCluster(const double *point, const std::vector<double> &centroids, int numClusters, size_t dim, double &bestDist) {
	int best = 0;
	bestDist = squaredDistance(point, &centroids[0], dim);

	for (int c = 1; c < numClusters; c++)
	{
		double dist = squaredDistance(point, &centroids[c * dim], dim);
		if (dist < bestDist)
		{
			bestDist = dist;
			best = c;
		}
	}
	return best;
}
//parallel over points
int kmeans(Rng &rng, const std::string &inputFile, const std::string &outputFileName,
           int numClusters, int repetitions, int numBlocks,
           const std::string &centroidDebugFileName, const std::string &clusterDebugFileName)
{
    int rank,size;
	MPI_Comm_rank(MPI_COMM_WORLD, &rank);
	MPI_Comm_size(MPI_COMM_WORLD, &size);

	// Only rank 0 reads and writes files
	FileCSVWriter centroidDebugFile, clustersDebugFile, csvOutputFile;
	std::vector<double> allData;
	size_t numRows = 0, numCols = 0;
    if (rank == 0)
	{
		openDebugFile(centroidDebugFileName, centroidDebugFile);
		openDebugFile(clusterDebugFileName, clustersDebugFile);
		csvOutputFile.open(outputFileName);
		if (!csvOutputFile.is_open())
		{
			std::cerr << "Unable to open output file " << outputFileName << std::endl;
			MPI_Abort(MPI_COMM_WORLD, -1);
		}

		std::ifstream input(inputFile);
		readData(input, allData, numRows, numCols);
	}

    // Timing only starts after reading the input
	MPI_Barrier(MPI_COMM_WORLD);
	double startTime = MPI_Wtime();

	unsigned long shape[2] = { numRows, numCols };
    // Broadcast structure of data to all processes
	MPI_Bcast(shape, 2, MPI_UNSIGNED_LONG, 0, MPI_COMM_WORLD);
	numRows = shape[0];
	numCols = shape[1];
    // Block distribution of the points
    // counts and offsets are in points
	std::vector<int> pointCounts(size), pointOffsets(size), dataCounts(size), dataOffsets(size);
	for (int i = 0, offset = 0; i < size; i++){
		pointCounts[i] = (int)(numRows / size) + (i < (int)(numRows % size) ? 1 : 0);
		pointOffsets[i] = offset;
		offset += pointCounts[i];
		dataCounts[i] = pointCounts[i] * (int)numCols;
		dataOffsets[i] = pointOffsets[i] * (int)numCols;
	}
    size_t localRows = pointCounts[rank];
	std::vector<double> localData(localRows * numCols);
    // Scatter the data to all processes
	MPI_Scatterv(allData.data(), dataCounts.data(), dataOffsets.data(), MPI_DOUBLE, localData.data(), dataCounts[rank], MPI_DOUBLE, 0, MPI_COMM_WORLD);

    // All processes must know whether clusters are gathered for --trace
	int trace = clustersDebugFile.is_open() ? 1 : 0;
	MPI_Bcast(&trace, 1, MPI_INT, 0, MPI_COMM_WORLD);

	double bestDistSquaredSum = std::numeric_limits<double>::max();
	std::vector<int> bestClusters(localRows);
	std::vector<size_t> stepsPerRepetition(repetitions);
	std::vector<size_t> picked(numClusters);
	std::vector<double> centroids(numClusters * numCols);
	std::vector<int> clusters(localRows);
	std::vector<int> allClusters(rank == 0 ? numRows : 0);

    // One buffer for a single Allreduce: sums, counts, distance sum, changed
	size_t numSums = numClusters * numCols;
	std::vector<double> buffer(numSums + numClusters + 2);
	double *sums = buffer.data();
	double *counts = sums + numSums;

    for (int r = 0; r < repetitions; r++)
	{
		size_t numSteps = 0;
        //rank 0 picks random indices and broadcasts centroids to all processes
		if (rank == 0)
		{
			rng.pickRandomIndices(numRows, picked);
			for (int c = 0; c < numClusters; c++)
				for (size_t d = 0; d < numCols; d++)
					centroids[c * numCols + d] = allData[picked[c] * numCols + d];
		}
        // everyone starts with the same centroids 
		MPI_Bcast(centroids.data(), (int)numSums, MPI_DOUBLE, 0, MPI_COMM_WORLD);
		clusters.assign(localRows, -1);
		if (centroidDebugFile.is_open())
			centroidDebugFile.write(centroids, numCols);

		double distSquaredSum = 0;
		bool changed = true;
		while (changed)
		{
			buffer.assign(buffer.size(), 0.0);
            // each process computes through its own points
			for (size_t p = 0; p < localRows; p++)
			{
				const double *point = &localData[p * numCols];
				double dist;
				int newCluster = getClosestCluster(point, centroids, numClusters, numCols, dist);
				buffer[numSums + numClusters] += dist;

				if (newCluster != clusters[p])
				{
					clusters[p] = newCluster;
					buffer[numSums + numClusters + 1] = 1;
				}

				counts[newCluster]++;
				for (size_t d = 0; d < numCols; d++)
					sums[newCluster * numCols + d] += point[d];
			}
            //count the buffers of all processes so everyone gets the totals
			MPI_Allreduce(MPI_IN_PLACE, buffer.data(), (int)buffer.size(), MPI_DOUBLE, MPI_SUM, MPI_COMM_WORLD);
			distSquaredSum = buffer[numSums + numClusters];
			changed = buffer[numSums + numClusters + 1] > 0;
			numSteps++;

			if (trace && r == 0){
				MPI_Gatherv(clusters.data(), pointCounts[rank], MPI_INT, allClusters.data(), pointCounts.data(), pointOffsets.data(), MPI_INT, 0, MPI_COMM_WORLD);
				if (rank == 0)
					clustersDebugFile.write(allClusters);
			}
            // Update centroids only if there was a change
			if (changed)
			{
				for (int c = 0; c < numClusters; c++)
					if (counts[c] > 0)
						for (size_t d = 0; d < numCols; d++)
							centroids[c * numCols + d] = sums[c * numCols + d] / counts[c];

				if (centroidDebugFile.is_open())
					centroidDebugFile.write(centroids, numCols);
			}
		}
		if (distSquaredSum < bestDistSquaredSum)
		{
			bestDistSquaredSum = distSquaredSum;
			bestClusters = clusters;
		}

		stepsPerRepetition[r] = numSteps;
        // debug logging is only done on first iteration 

		centroidDebugFile.close();
		clustersDebugFile.close();
	}

	// Gather the labels of the best repetition (just once)
	MPI_Gatherv(bestClusters.data(), pointCounts[rank], MPI_INT, allClusters.data(), pointCounts.data(), pointOffsets.data(), MPI_INT, 0, MPI_COMM_WORLD);

	double duration_time = MPI_Wtime() - startTime;

	if (rank == 0)
	{
		std::cerr << "# Type,blocks,processes,file,seed,clusters,repetitions,bestdistsquared,timeinseconds" << std::endl;
		std::cout << "mpi," << numBlocks << "," << size << "," << inputFile << ","
		          << rng.getUsedSeed() << "," << numClusters << ","
		          << repetitions << "," << bestDistSquaredSum << "," << duration_time << std::endl;

		csvOutputFile.write(stepsPerRepetition, "# Steps: ");
		csvOutputFile.write(allClusters);
	}
	return 0;
}
int mainCxx(const std::vector<std::string> &args)
{
	if (args.size()%2 != 0)
		usage();

	std::string inputFileName, outputFileName, centroidTraceFileName, clusterTraceFileName;
	unsigned long seed = 0;

	int numClusters = -1, repetitions = -1;
	int numBlocks = 1;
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
			; // ignore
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
			      numBlocks, centroidTraceFileName, clusterTraceFileName);
}

int main(int argc, char *argv[])
{
	MPI_Init(&argc, &argv);

	std::vector<std::string> args;
	for (int i = 1 ; i < argc ; i++)
		args.push_back(argv[i]);

	int result = mainCxx(args);
	MPI_Finalize();
	return result;
}