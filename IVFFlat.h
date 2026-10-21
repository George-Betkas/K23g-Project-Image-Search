#ifndef IVFFLAT_SEARCH
#define IVFFLAT_SEARCH
    #include "ImageVector.h"
    #include "SearchResult.h"
    #include "kmeans.h"
    #include <vector>

    using namespace std;

    struct ImgVectorRecord
    {
        string dataset;
        string set; //validation/train/test or 0
        string sequence;
        int imgId;
        vector<double> histogram;
    };


    class IVFFlatSearch
    {
        private:
            int kClusters;
            int nProbe;
            int seed;

            vector<Desc> centroids;
            vector<vector<int>> invertedLists;
        
        public:
            IVFFlatSearch(int kClusters, int nProbe, int seed);

            void buildIndex(const vector<ImgVectorRecord>& images);

            vector<SearchResult> search(const vector<double>& query, const vector<ImgVectorRecord>& images) const;
    };

    
    

#endif