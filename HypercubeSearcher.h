#ifndef HYPERCUBE_SEARCHER_H
#define HYPERCUBE_SEARCHER_H

#include <vector>
#include <unordered_map>
#include "ImageVector.h"
#include <random>

class HyperCubeSearcher{
    private:
    // structure useful for the projection function
        struct HashFunction {
            std::vector<double> a;
            double b;
        };
    // values that are essential for the method to work
        int dimension; // for vector a
        int kproj; // nubmer of hash functions
        double w;
        
        // limits
        int M; // points(images) upper limit
        int probes; //buckets(vertices) upper limit
       
        int total_buckets; 
        // avoiding double usage, for convenience
        std::mt19937 generator;
        // bucket entries
        using Bucket = std::vector<int>;

        using HashTable = std::vector<Bucket>;
        // projection(hash) function h_i
        std::vector<HashFunction> hash_funcs;
        // f function that converts h value to bit (1|0)
        std::vector<std::unordered_map<long long, int>> f_map;
        HashTable hash_table;
        int computeVertex(const std::vector<double>& v);
        // get nearby neighbors based on the hamming distance
        void getHammingNeighbors(int query_vertex, int start, int hum, int kproj, std::vector<int>&neighbors);
    public:
        //constructor
        HyperCubeSearcher(int d, int kproj, double w, int M, int probes, int seed);
        //make the hashing
        void buildIndex(const std::vector<Image>& images);
        // search and return the 10 closest images
        std::vector<SearchResult> search(const std::vector<double>& query_vector, const std::vector<Image>& images);
};
#endif