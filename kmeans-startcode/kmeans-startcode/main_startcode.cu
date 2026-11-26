#include <iostream>
#include <fstream>
#include <string>
#include <cstdlib>
#include "CSVReader.hpp"
#include "CSVWriter.hpp"
#include "rng.h"
#include "timer.h"
#include <omp.h>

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

double squaredDistance(const double *a, const double *b, size_t dim) {
	double sum = 0;
	for (size_t d = 0; d < dim; d++)
	{
		double diff = a[d] - b[d];
		sum += diff * diff;
	}
	return sum;
}

__global__ void squaredDistanceKernel(const double* a, const double *b, double *c, size_t dim) {
    int id = blockIdx.x * blockDim.x + threadIdx.x;

    if (id < dim)
        c[id] = (a[id] - b[id]) * (a[id] - b[id]);
}

int getClosestCluster(const double *point, const std::vector<double> &centroids, int numClusters, size_t dim, double &bestDist) {
	int best = 0;
    double* pointsPointer;
    double* centroidsPointer;
    double* bestDistPointer;
    std::vector<double> result = std::vector<double>(dim);

    cudaMalloc(&pointsPointer, dim * sizeof(double));
    cudaMalloc(&centroidsPointer, centroids.size() * sizeof(double));
    cudaMalloc(&bestDistPointer, dim * sizeof(double));

    cudaMemcpy(pointsPointer, &point, sizeof(double), cudaMemcpyHostToDevice);
    cudaMemcpy(centroidsPointer, centroids.data(), centroids.size() * sizeof(double), cudaMemcpyHostToDevice);

	//bestDist = squaredDistance(point, &centroids[0], dim);

    squaredDistanceKernel<<<1, 256>>>(pointsPointer, centroidsPointer, bestDistPointer, dim);

    cudaMemcpy(result.data(), bestDistPointer, dim * sizeof(double), cudaMemcpyDeviceToHost);

    for (int i = 0; i < dim; i++)
        bestDist += result[i];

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
//k < 10
void updateCentroidsPerCluster(const std::vector<double> &allData, const std::vector<int> &clusters, size_t numRows, size_t dim, int numClusters, std::vector<double> &centroids, std::vector<double> &sums, size_t sumStride) {
	
	#pragma omp parallel for schedule(static)
    for (int c = 0; c < numClusters; c++)
    {
        double* s = &sums[c * sumStride];
        for (size_t d = 0; d < dim; d++)
            s[d] = 0.0;

        size_t count = 0;

        for (size_t p = 0; p < numRows; p++)
        {
            if (clusters[p] == c)
            {
                count++;
                const double* point = &allData[p * dim];
                for (size_t d = 0; d < dim; d++)
                    s[d] += point[d];
            }
        }
        if (count > 0)
            for (size_t d = 0; d < dim; d++)
                centroids[c * dim + d] = s[d] / count;
    }
}
//k >=10
void updateCentroidsReduction(const std::vector<double> &allData, const std::vector<int> &clusters,
                              size_t numRows, size_t dim, int numClusters,
                              std::vector<double> &centroids)
{
	std::vector<double> sums(numClusters * dim, 0.0);
	std::vector<size_t> counts(numClusters, 0);

	double* sumPointer = sums.data();
	size_t* countPointer = counts.data();

	#pragma omp parallel for schedule(static) reduction(+:sumPointer[:numClusters*dim], countPointer[:numClusters])
	for (size_t p = 0; p < numRows; p++)
	{
		int c = clusters[p];
		countPointer[c]++;
		for (size_t d = 0; d < dim; d++)
			sumPointer[c * dim + d] += allData[p * dim + d];
	}

	for (int c = 0; c < numClusters; c++)
	{
		if (counts[c] == 0)
			continue;
		for (size_t d = 0; d < dim; d++)
			centroids[c * dim + d] = sums[c * dim + d] / counts[c];
	}
}


int kmeans(Rng &rng, const std::string &inputFile, const std::string &outputFileName,
           int numClusters, int repetitions, int numBlocks, int numThreads,
           const std::string &centroidDebugFileName, const std::string &clusterDebugFileName)
{
	// If debug filenames are specified, this opens them. The is_open method
	// can be used to check if they are actually open and should be written to.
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

	// This is a basic timer from std::chrono ; feel free to use the appropriate timer for
	// each of the technologies, e.g. OpenMP has omp_get_wtime()
	Timer timer;

	double bestDistSquaredSum = std::numeric_limits<double>::max(); // can only get better
	std::vector<int> bestClusters(numRows);
	std::vector<size_t> stepsPerRepetition(repetitions); // to save the number of steps each rep needed

    // Do the k-means routine a number of times, each time starting from
    // different random centroids (use Rng::pickRandomIndices), and keep 
    // the best result of these repetitions.
	std::vector<size_t> picked(numClusters);
	std::vector<double> centroids(numClusters * numCols);
	std::vector<int> clusters(numRows);

	size_t sumStride = numCols;
	std::vector<double> sums(numClusters * sumStride);
	const bool useReduction = (numClusters > 9);

	omp_set_num_threads(numThreads);
	std::vector<double> dists(numRows);

	for (int r = 0 ; r < repetitions ; r++)
	{
		size_t numSteps = 0;

		// Thread unsage action ==> can't parallelize this loop
		rng.pickRandomIndices(numRows, picked);

		for (int c = 0; c < numClusters; c++)
			for (size_t d = 0; d < numCols; d++)
				centroids[c * numCols + d] = allData[picked[c] * numCols + d];
		clusters.assign(numRows, -1);

		if (centroidDebugFile.is_open())
			centroidDebugFile.write(centroids, numCols);

		double distSquaredSum = 0;

		int changed = 1;
		while (changed) {
			changed = 0;

			if (useReduction)
			{
				distSquaredSum = 0;

				#pragma omp parallel for schedule(static) reduction(+:distSquaredSum) reduction(||:changed)
				for (size_t p = 0; p < numRows; p++){
					double dist;
					int newCluster = getClosestCluster(&allData[p * numCols], centroids, numClusters, numCols, dist);
					distSquaredSum += dist;

					if (newCluster != clusters[p])
					{
						clusters[p] = newCluster;
						changed = 1;
					}
				}
			}
			else
			{
				#pragma omp parallel for schedule(static) reduction(||:changed)
				for (size_t p = 0; p < numRows; p++)
				{
					double dist;
					int newCluster = getClosestCluster(&allData[p * numCols], centroids, numClusters, numCols, dist);
					dists[p] = dist;  

					if (newCluster != clusters[p])
					{
						clusters[p] = newCluster;
						changed = 1;
					}
				}
			}

			
			numSteps++;

			if (clustersDebugFile.is_open())
					clustersDebugFile.write(clusters);

			if (changed) {
				if (useReduction)
					updateCentroidsReduction(allData, clusters, numRows, numCols, numClusters, centroids);
				else
					updateCentroidsPerCluster(allData, clusters, numRows, numCols, numClusters, centroids, sums, sumStride);

				if (centroidDebugFile.is_open())
					centroidDebugFile.write(centroids, numCols);
			}
		}
		if (!useReduction) {

			//sommatie erbuiten zodat threads geen blokken verdeelt krijgen(associativiteit error output, seriele versie directe sommatie in de parallel for loop)
			distSquaredSum = 0;
			for (size_t p = 0; p < numRows; p++)
					distSquaredSum += dists[p];
		}

		if (distSquaredSum < bestDistSquaredSum) {
			bestDistSquaredSum = distSquaredSum;
			bestClusters = clusters;
		}

		stepsPerRepetition[r] = numSteps;

		// Make sure debug logging is only done on first iteration ; subsequent checks
		// with is_open will indicate that no logging needs to be done anymore.
		centroidDebugFile.close();
		clustersDebugFile.close();
	}

	timer.stop();

	// Some example output, of course you can log your timing data anyway you like.
	std::cerr << "# Type,blocks,threads,file,seed,clusters,repetitions,bestdistsquared,timeinseconds" << std::endl;
	std::cout << "openmp," << numBlocks << "," << numThreads << "," << inputFile << "," 
			  << rng.getUsedSeed() << "," << numClusters << ","
		      << repetitions << "," << bestDistSquaredSum << "," << timer.durationNanoSeconds()/1e9
			  << std::endl;

	// Write the number of steps per repetition, kind of a signature of the work involved
	csvOutputFile.write(stepsPerRepetition, "# Steps: ");
	// Write best clusters to csvOutputFile, something like
	// csvOutputFile.write( best cluster indices )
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
