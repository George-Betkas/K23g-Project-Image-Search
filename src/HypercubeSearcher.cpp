#include "../include/HypercubeSearcher.h"
#include <algorithm>
#include <cmath>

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

// Initialize Constructor
HyperCubeSearcher::HyperCubeSearcher(int d, int kproj, double w, int M, int probes, int seed)
    :dimension(d), kproj(kproj), w(w), M(M), probes(probes), generator(seed)
{
    // assign distributions for the random variables a and b
    normal_distribution<double> normal_dist(0.0, 1.0);
    uniform_real_distribution<double> uniform_dist(0.0, w);
    // allocate the necessary space for the data structures
    hash_funcs.resize(kproj);
    f_map.resize(kproj);
    total_buckets = 1 << kproj; // based on theory 2^kproj
    hash_table.resize(total_buckets);
    for (int j = 0; j < kproj; ++j) {
        HashFunction hf;
        // apply distributions to random variables
        hf.b = uniform_dist(generator);
        for (int d = 0; d < dimension; ++d) {
            hf.a.push_back(normal_dist(generator));
        }
        hash_funcs[j] = hf;
    }
}

// compute the vertex of a given vector and return it
int HyperCubeSearcher::computeVertex(const std::vector<double>& v){
    int vertex = 0;
    // calculate the h_i based on the known formula
    for (int i = 0; i < kproj; i++) {
        double dot_product = 0.0;
        for (int d = 0; d < dimension; ++d) {
            dot_product += hash_funcs[i].a[d] * v[d];
        }
        
        long long h = static_cast<long long>(floor((dot_product + hash_funcs[i].b) / w));
        // distribute randomly the bit values (0 or 1) if not already associated
        int bit;
        uniform_int_distribution<int> bit_dist(0, 1);
        /* check if bit value in h_i exists 
        if it doesnt, then apply the random bit value
        else keep the already present
        */
        auto entry = f_map[i].find(h);
        if (entry == f_map[i].end()) {
            bit = bit_dist(generator);
            f_map[i][h] = bit;
        } 
        else {
            bit = entry->second;
        }
        //bits concatenation, create the final vertex (bucket number)
        vertex = (vertex << 1) | bit;
    }
    return vertex;
}

//assign every image to its designated bucket based on its binary vertex
void HyperCubeSearcher::buildIndex(const std::vector<Image>& images){
    size_t n = images.size();
    for (size_t i = 0; i < n; i++){
        const vector<double>& image_vec = images[i].getImageVector();
        int vertex = computeVertex(image_vec);
        hash_table[vertex].push_back(i);
    }
}

// Recursive function that gives us neighboring buckets based on the hamming distance
void HyperCubeSearcher::getHammingNeighbors(int query_vertex, int start, int hum, int kproj, vector<int>&neighbors){
    // if no more bits need to be changed, add neighbor bucket and return
    if (hum == 0){
        neighbors.push_back(query_vertex);
        return;
    }
    // for every bit starting from the first (start), change one bit and call recursively the function with the necessary changes
    /*
        this function makes sure to check all possible combination of bit changes
        for example in a humming distance of 2, and with a bit string 1011
        it will also consider 0001 and not only 0111 (so basically it doesnt only work continuously but also with random selection of bits)
    */
    for (int i = start; i < kproj; i++){
        int next_vertex = query_vertex ^ (1U << i); // the inner value in parentheses with the combination of XOR makes sure to change only 1 bit by shifting the 00001 bitstring
        getHammingNeighbors(next_vertex, i + 1, hum - 1, kproj, neighbors);
    }

}

//search and return the top 10 closest images
vector<SearchResult> HyperCubeSearcher::search(const vector<double>& query_vector, const vector<Image>& images){
    // necessary limits for the search to stop
    int images_checked = 0;
    int probes_checked =  0;
    // get the vertex of our vector
    int query_vertex = computeVertex(query_vector);
    vector<SearchResult> results;
    /*
    for every humming distance that we are allowed to search (kproj),
    checking also the quantity of search images to be in our range (images),
    and the number of buckets we have checked (probes)
    */
    for (int hum = 0; hum <= kproj && images_checked < M && probes_checked < probes; hum++){
        vector<int> neighbors;
        getHammingNeighbors(query_vertex, 0, hum, kproj, neighbors); // find the neighbors based on the humming distance
        // pass through every neighbor(bucket) and with the checks in place, start the procedure of finding the closest images
        for (auto i = neighbors.begin(); i != neighbors.end() && images_checked < M && probes_checked < probes; i++){
            probes_checked++; // check another bucket
            // check every image as long as we are in limits, compute euclidean distance with our image and then save it in vector result
            for (auto j = hash_table[*i].begin(); j != hash_table[*i].end() && images_checked < M; j++){        
                const vector<double>& entry_vector = images[*j].getImageVector();
                double dist = euclidean_distance(query_vector, entry_vector);
                results.push_back({images[*j].getImageId(), dist});
                images_checked++; // update checked entries
            }
        }
    }
    // known procedure using partial sort, find and return closest 10 images (used in other algorithms as well)
    size_t limit = min(results.size(), 10UL); // Limit to 10 results
    partial_sort(results.begin(),results.begin() + limit,results.end());
    results.resize(limit); 
    
    return results;
}