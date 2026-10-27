#ifndef IVFPQ_SEARCH
#define IVFPQ_SEARCH
    #include "ImageVector.h"
    #include "kmeans.h"
    #include <vector>

    using namespace std;

    //Searches image vectors using an inverted file index
    class IVFPQSearch
    {
        private:
            int kClusters; //Number of clusters in the index
            int nProbe; //Number of clusters searched per img query
            int seed;
            
            int M;
            int nbits;

            vector<vector<Desc>> pqCodebooks;
            vector<vector<int>> imgCodes;

            vector<Desc> centroids; //Cluster centers for the img vectors
            vector<vector<int>> invertedLists; //images grouped by cluster
        
        public:
            IVFPQSearch(int kClusters, int nProbe, int seed, int codebits, int MsubVectors);

            //Builds the clusters and their inverted lists
            void buildIndex(const vector<Image>& images);

            //Searches selected lists and returns the nearest images
            vector<SearchResult> search(const vector<double>& query, const vector<Image>& images) const;
    };

    
    

#endif