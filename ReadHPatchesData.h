#ifndef HPATCHES_DATA
#define HPATCHES_DATA
    #include <vector>
    #include <string>
    #include "kmeans.h"

    using namespace std;


    vector<Desc> GetHPatchesTrainingDescriptors(const string& root, int S, int seed);

    vector<Desc> GetImageDescriptors(string imgPath);


#endif