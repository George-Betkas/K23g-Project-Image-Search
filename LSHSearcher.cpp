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

//Compute the ID of each image
unsigned int LSHSearcher::computeID(const vector<double>& v, int l_index) const {
    long long id = 0;
    //apply the formula from theory to compute the images ids
    for (int j = 0; j < k; ++j) {
        double dot_product = 0.0;
        for (int d = 0; d < dimension; ++d) {
            dot_product += hash_funcs[l_index][j].a[d] * v[d];
        }
        
        long long h = static_cast<long long>(floor((dot_product + hash_funcs[l_index][j].b) / w));
        
        // we use this trick to work only with positive values
        long long pos_h= ((h % M) + M) % M;
        
        /*
        compute r_i * h_i based on the series of the notes,
        utilizing the properties of modulo %
        */
        long long term = (hash_funcs[l_index][j].r * pos_h) % M;
        id = (id + term) % M;
    }
    // unsigned int cast, because we care only about positive values
    return static_cast<unsigned int>(id); 
}

// assign each id to its desired bucket based on hashing
void LSHSearcher::buildIndex(const vector<Image>& images) {
    int n = images.size();
    table_size = max(1, n / 4); // we used n / 4 as per the recommendations, 1 to prevent divisons with zero
    // initialize the hash tables
    hash_tables.assign(L, vector<Bucket>(table_size));

    for (int i = 0; i < n; i++) {
        const vector<double>& image_vec = images[i].getImageVector();
        // put every image in the corresponding bucket for every hash table j
        for (int j = 0; j < L; ++j) {
            unsigned int id = computeID(image_vec, j);
            int g_p = id % table_size; 
            hash_tables[j][g_p].push_back({i, id});
        }
    }