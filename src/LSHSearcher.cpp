#include "../include/LSHSearcher.h"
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
}

// Search through potential candidates and return top 10 closest images
vector<SearchResult> LSHSearcher::search(const vector<double>& query_vector, const vector<Image>& images) {
    unordered_set<int> unique_candidates; // avoid computing Euclidean distance for the same image multiple times across other tables

    for (int i = 0; i < L; ++i) {
        unsigned int  query_id_val = computeID(query_vector, i);
        int g_q = query_id_val % table_size;
        
        const auto& bucket = hash_tables[i][g_q]; // return vector(bucket) where my image vector is hashed
        
        for (auto j = bucket.begin(); j != bucket.end(); ++j) {
            // only make it candidate if it has the same ID with our query vector
            if (j->id_val == query_id_val) {
                unique_candidates.insert(j->image_id);
            }
        }   
    }

    vector<SearchResult> results;
    // reserve empty space for the potential image candidates
    results.reserve(unique_candidates.size());
    // compute euclidean distance only for potential unique closest images
    for (auto i = unique_candidates.begin(); i != unique_candidates.end(); ++i) {
        const int image_id = *i;
        if (image_id < 0 || static_cast<size_t>(image_id) >= images.size()) { // Check if the image_id is valid
            continue; // Skip if the image_id is not found in the dataset
        }
        else {
            double dist = euclidean_distance(query_vector, images[image_id].getImageVector());
            results.push_back({images[image_id].getImageId(), dist});
        }
    }
    //Sort only the top 10 closest images
    
    size_t limit = min(results.size(), 10UL); // Limit to 10 results
    partial_sort(results.begin(),results.begin() + limit,results.end());
    results.resize(limit); 
    
    return results;
}