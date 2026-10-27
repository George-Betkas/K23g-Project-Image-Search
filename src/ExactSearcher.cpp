#include "../include/ExactSearcher.h"
#include <cmath>
#include <algorithm> //needed for std::partial_sort

using namespace std;

// Compute the euclidean distance between two vectors
static double euclidean_distance(const vector<double>& v1, const vector<double>& v2) {
    double sum = 0.0;
    for (size_t i = 0; i < v1.size(); i++) {
        double diff = v1[i] - v2[i];
        sum += diff * diff;
    }   
    return sqrt(sum);
}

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

vector<SearchResult> ExactSearcher::search() {
    // Sort the entries based on distance and keep only the top 10 closest images
    size_t limit = min(entries.size(), 10UL); 
    // use partial sort for sorting only the top 10 closest images
    partial_sort(entries.begin(),entries.begin() + limit, entries.end());
    // keep only the top 10 closest images and discard the rest
    entries.resize(limit); 
    // return the closest images
    return entries;
}
