#include "../include/ExactSearcher.h"
#include <algorithm> //needed for std::partial_sort

using namespace std;

void ExactSearcher::store(const vector<double>& query_vector, const vector<Image>& images) {
    entries.clear();
    entries.reserve(images.size());
    for (auto i = images.begin(); i != images.end(); i++) {
        // get the image name as well as vector to compute distance and save those in our vector
        const string& image_id = i->getImageId();
        const vector<double>& vector = i->getImageVector();
        double dist = euclidean_distance(query_vector, vector);
        entries.push_back({image_id, dist});
    }
}

vector<SearchResult> ExactSearcher::search(size_t C) {
    // Sort the entries based on distance and keep only the top 10 closest images
    size_t limit = min(entries.size(), C); 
    // use partial sort for sorting only the top 10 closest images
    partial_sort(entries.begin(),entries.begin() + limit, entries.end());
    // keep only the top 10 closest images and discard the rest
    entries.resize(limit); 
    // return the closest images
    return entries;
}
