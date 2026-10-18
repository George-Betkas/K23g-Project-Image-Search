#ifndef IMAGE_VECTOR
#define IMAGE_VECTOR

    #include <vector>
    #include "kmeans.h"

    using namespace std;

    vector<double> CreateImageVector(const vector<Desc>& imgDescriptors, const vector<Desc>& centroids);

#endif