#include "HypercubeSearcher.h"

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
    int total_buckets = 1 << kproj; // based on theory 2^kproj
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
        vector<double> image_vec = images[i].getImageVector();
        int vertex = computeVertex(image_vec);
        hash_table[vertex].push_back(i);
    }
}

//search and return the top 10 closest images
vector<SearchResult> HyperCubeSearcher::search(const vector<double>& query_vector, const vector<Image>& images){
    int images_checked = 0;
    int probes_checked =  0;
    // get the vertex of our vector
    int query_vertex = computeVertex(query_vector);
    vector<SearchResult> results;
    // save in vector the euclidean distance and image_index of every image inside same bucket staying below upper limit
    for (auto i = hash_table[query_vertex].begin(); i != hash_table[query_vertex].end() && images_checked < M; i++){
        ++images_checked; //vertex checked counter
        int image_index = *i;
        vector<double> entry_vector = images[image_index].getImageVector();
        double dist = euclidean_distance(query_vector, entry_vector);
        results.push_back({images[image_index].getImageId(), dist});
    }
    ++probes_checked; //end of for, bucket is checked (either fully or partially depending on images_checked)
    
    /* potential implementation of a recursive function for the approximation of the buckets
    with the given humming distance so that we compare also the images from those neighbours that
    are close to our query's vector bucket location
    */
}