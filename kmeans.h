#ifndef K_MEANS
#define K_MEANS
    #include <vector>

    using namespace std;

    struct Desc 
    {
        vector<double> values;
    };

    struct KResult
    {
        vector<Desc> centroids;
        vector<int> assignments;
        int iterations;
    };


    double distance(const Desc& a, const Desc& b);

    vector<Desc> initialiazeKMeans(const vector<Desc>& Descs, int K, int seed);


    
    KResult runKMeans(const vector<Desc>& Descs, int K, int seed);

#endif
