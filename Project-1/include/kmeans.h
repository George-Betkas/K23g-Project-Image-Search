#ifndef K_MEANS
#define K_MEANS
#include <vector>
#include <string>
using namespace std;

//stores one feature vector
struct Desc 
{
    std::vector<double> values;
};

//Stores k-means centers, assignments and iterations
struct KResult
{
    std::vector<Desc> centroids;
    std::vector<int> assignments;
    int iterations;
};

//Returns squared Euclidean distance of two vectors
double distance(const Desc& a, const Desc& b);

//Selects the initial k centroids
std::vector<Desc> initialiazeKMeans(const std::vector<Desc>& Descs, int K, int seed);


//Executes the k-means and returns the final clusters
KResult runKMeans(const std::vector<Desc>& Descs, int K, int seed);

// function to save centroids to a file
void SaveCentroids(const std::string& filename, const std::vector<Desc>& centroids);

// function to read centroids from a file
bool LoadCentroids(const std::string& filename, std::vector<Desc>& centroids);

#endif