#ifndef LSH_SEARCHER_H
#define LSH_SEARCHER_H

#include <vector>
#include <string>
#include "ImageVector.h"

// for the projection function
struct HashFunction {
    std::vector<double> a;
    double b;
    long long r; 
};

/* 
bucket properties for reducing unnecessary euclidean distance calculations
for images that went to the same bucket due %(modulo) table size
*/
struct BucketEntry {
    int image_id;
    unsigned int id_val; 
};

// for convenience 
using Bucket = std::vector<BucketEntry>;
using HashTable = std::vector<Bucket>;

class LSHSearcher {
private:
    // necessary values for the lsh algorithm
    int k; 
    int L;
    double w;
    int seed;
    int dimension;
    
    // constant M = 2^32 - 5 (from theory)
    const long long M = 4294967291LL;
    int table_size; 

    // L tables x k functions
    std::vector<std::vector<HashFunction>> hash_funcs;

    // L hash tables with constant size (TableSize)
    // every cell contains a vector of bucket entries (check aliases for bucket and hash table)
    std::vector<HashTable> hash_tables;

    // compute ID based on the notes formula (from theory)
    unsigned int computeID(const std::vector<double>& v, int l_index) const;

public:
    //constructor
    LSHSearcher(int k, int L, double w, int seed, int dim);
    
    //make the hashing
    void buildIndex(const std::vector<Image>& images);
    
    // search and return the vector with the top 10 closest images
    std::vector<SearchResult> search(const std::vector<double>& query_vector, const std::vector<Image>& images);
};

#endif