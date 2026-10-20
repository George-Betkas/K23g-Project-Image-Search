#ifndef EXACT_SEARCHER_H
#define EXACT_SEARCHER_H

#include <vector>
#include <string>
#include <unordered_map>
#include <random>
#include <cstdint>
#include "ImageVector.h"

class ExactSearcher {
private:
    //Store the search results as a vector of SearchResult objects
    std::vector<SearchResult> entries;   
public:
    // store each image vector and their distance from our query vector 
    void store(const std::vector<double>& query_vector, const std::vector<Image>& images);  
    // search for the closest images to our query vector
    std::vector<SearchResult> search();
};

#endif