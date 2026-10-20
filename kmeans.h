#ifndef K_MEANS
#define K_MEANS

#include <vector>

struct Desc 
{
    std::vector<float> values;
};

struct KResult
{
    std::vector<Desc> centroids;
    std::vector<int> assignments;
    int iterations;
};


double distance(const Desc& a, const Desc& b);

std::vector<Desc> initialiazeKMeans(const std::vector<Desc>& Descs, int K, int seed);

KResult runKMeans(const std::vector<Desc>& Descs, int K, int seed);

#endif
