#ifndef K_MEANS
#define K_MEANS
    #include <vector>

    using namespace std;

    //stores one feature vector
    struct Desc 
    {
        vector<double> values;
    };

    //Stores k-means centers, assignments and iterations
    struct KResult
    {
        vector<Desc> centroids;
        vector<int> assignments;
        int iterations;
    };

    //Returns squared Euclidean distance of two vectors
    double distance(const Desc& a, const Desc& b);

    //Selects the initial k centroids
    vector<Desc> initialiazeKMeans(const vector<Desc>& Descs, int K, int seed);


    //Executes the k-means and returns the final clusters
    KResult runKMeans(const vector<Desc>& Descs, int K, int seed);

#endif
