#ifndef K_MEANS
#define K_MEANS
#include <vector>
#include <string>
using namespace std;


//Stores k-means centers, assignments and iterations
struct KResult
{
    std::vector<std::vector<double>> centroids;
    std::vector<int> assignments;
    int iterations;
};

//Returns squared Euclidean distance of two vectors
double distance(const std::vector<double>& a, const std::vector<double>& b);

//Selects the initial k centroids
std::vector<std::vector<double>> initialiazeKMeans(const std::vector<std::vector<double>>& Descs, int K, int seed);


//Executes the k-means and returns the final clusters
KResult runKMeans(const std::vector<std::vector<double>>& Descs, int K, int seed);

// function to save centroids to a file
void SaveCentroids(const std::string& filename, const std::vector<std::vector<double>>& centroids);

// function to read centroids from a file
bool LoadCentroids(const std::string& filename, std::vector<std::vector<double>>& centroids);

#endif