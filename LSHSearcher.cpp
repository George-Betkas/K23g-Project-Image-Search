#include "LSHSearcher.h"
#include <cmath>
#include <algorithm>
#include <unordered_set>
#include <random>

using namespace std;

// Computing the euclidean_distance between two vectors
static double euclidean_distance(const vector<double>& v1, const vector<double>& v2) {
    double sum = 0.0;
    for (size_t i = 0; i < v1.size(); i++) {
        double diff = v1[i] - v2[i];
        sum += diff * diff;
    }   
    return sqrt(sum);
}

//Initialize the argument values and distributions
LSHSearcher::LSHSearcher(int k, int L, double w, int seed, int dim)
    : k(k), L(L), w(w), seed(seed), dimension(dim) 
{
    mt19937 generator(seed); //initialize random generator with seed
    // assign distributions for the random variables a, b and r
    normal_distribution<double> normal_dist(0.0, 1.0);
    uniform_real_distribution<double> uniform_dist(0.0, w);
    uniform_int_distribution<long long> int_dist(1, 1000000); 

    hash_funcs.resize(L);
    // create and save the hash functions for each hash table L
    for (int i = 0; i < L; ++i) {
        for (int j = 0; j < k; ++j) {
            HashFunction hf;
            hf.b = uniform_dist(generator);
            hf.r = int_dist(generator);
            for (int d = 0; d < dimension; ++d) {
                hf.a.push_back(normal_dist(generator));
            }
            hash_funcs[i].push_back(hf);
        }
    }
}