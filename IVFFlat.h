#ifndef IVFFLAT_SEARCH
#define IVFFLAT_SEARCH
    #include "ImageVector.h"
    #include "kmeans.h"
    #include <vector>

    using namespace std;

    //Searches image vectors using an inverted file index
    class IVFFlatSearch
    {
        private:
            int kClusters; //Number of clusters in the index
            int nProbe; //Number of clusters searched per img query
            int seed;

            vector<Desc> centroids; //Cluster centers for the img vectors
            vector<vector<int>> invertedLists; //images grouped by cluster
        
        public:
            IVFFlatSearch(int kClusters, int nProbe, int seed);

            //Builds the clusters and their inverted lists
            void buildIndex(const vector<Image>& images);

            //Searches selected lists and returns the nearest images
            vector<SearchResult> search(const vector<double>& query, const vector<Image>& images) const;
    };

    
    

#endif