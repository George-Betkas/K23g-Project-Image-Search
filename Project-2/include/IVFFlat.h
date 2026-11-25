#ifndef IVFFLAT_SEARCH
#define IVFFLAT_SEARCH
#include "ImageVector.h"

//Searches image vectors using an inverted file index
class IVFFlatSearch
{
    private:
        int kClusters; //Number of clusters in the index
        int nProbe; //Number of clusters searched per img query
        int seed;

        std::vector<std::vector<double>> centroids; //Cluster centers for the img vectors
        std::vector<std::vector<int>> invertedLists; //images grouped by cluster
        
    public:
        IVFFlatSearch(int kClusters, int nProbe, int seed);

        //Builds the clusters and their inverted lists
        void buildIndex(const std::vector<Image>& images);

        //Searches selected lists and returns the nearest images
        std::vector<SearchResult> search(const std::vector<double>& query, const std::vector<Image>& images, std::size_t C) const;
    };

#endif