#ifndef K_MEANS
#define K_MEANS
    #include <vector>
    #include <string>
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

    // function to save centroids to a file
    void SaveCentroids(const string& filename, const vector<Desc>& centroids);

    // function to read centroids from a file
    bool LoadCentroids(const string& filename, vector<Desc>& centroids);
#endif
