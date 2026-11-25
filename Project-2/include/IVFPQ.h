#ifndef IVFPQ_SEARCH
#define IVFPQ_SEARCH
#include "ImageVector.h"

//Searches image vectors using an inverted file index
class IVFPQSearch
{
    private:
        int kClusters; //Number of clusters in the index
        int nProbe; //Number of clusters searched per img query
        int seed;
            
        int M;
        int nbits;

        std::vector<std::vector<std::vector<double>>> pqCodebooks;
        std::vector<std::vector<int>> imgCodes;

        std::vector<std::vector<double>> centroids; //Cluster centers for the img vectors
        std::vector<std::vector<int>> invertedLists; //images grouped by cluster
        
    public:
        IVFPQSearch(int kClusters, int nProbe, int seed, int codebits, int MsubVectors);

        //Builds the clusters and their inverted lists
        void buildIndex(const std::vector<Image>& images);

        //Searches selected lists and returns the nearest images
        std::vector<SearchResult> search(const std::vector<double>& query, const std::vector<Image>& images, std::size_t C) const;
    };

    
    

#endif