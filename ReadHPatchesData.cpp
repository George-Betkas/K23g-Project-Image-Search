#include <iostream>
#include "ReadHPatchesData.h"
#include "ReadSplitData.h"
#include "StoreSplitData.h"
#include "kmeans.h"
#include <opencv2/opencv.hpp>
#include <filesystem>

#include <random>
#include <numeric>
#include <algorithm>

using namespace std;
using namespace cv;
namespace fs = filesystem;


vector<Desc> GetHPatchesTrainingDescriptors(const string& root, int S, int seed)
{
    vector<Desc> points;
    if(S<=0) return points;

    mt19937 gen(seed);

    for(int i=0; i<GetSplitSize(); i++)
    {
        Sequence seq = GetSplitSequence(i);

        if(seq.GetSubset()!= "train")
        {
            continue;
        }
        fs::path seqPath = fs::path(root) / seq.GetName();


        if(!fs::exists(seqPath) || !fs::is_directory(seqPath))
        {
            cerr << "Could not open directory: "<< seqPath << endl;
            continue;
        }

        vector<fs::path> imgPaths;

        for(const auto& entry : fs::directory_iterator(seqPath))
        {
            if(entry.is_regular_file() && entry.path().extension() == ".ppm")
            {
                imgPaths.push_back(entry.path());
            }
        }

        sort(imgPaths.begin(), imgPaths.end());

        for(const fs::path& imgPath : imgPaths)
        {

            vector<Desc> imgDescs = GetImageDescriptors(imgPath.string());

            //Shuffles the indices to get up to S random descriptors per image.
            vector<int> indices(imgDescs.size());
            iota(indices.begin(), indices.end(), 0);
            shuffle(indices.begin(), indices.end(), gen);

            int count = min(S, static_cast<int>(indices.size()));

            for(int j=0; j<count; j++)
            {
                points.push_back(imgDescs[indices[j]]);
            }
        }
    }
    return points;
}


vector<Desc> GetImageDescriptors(string imgPath)
{
    Ptr<SIFT> sift = SIFT::create();
    Mat img = imread(imgPath, IMREAD_GRAYSCALE);
    vector<Desc> res;

    if(img.empty())
    {
        cout << "Could not Open:" << imgPath << endl;
        return res;//αδειο vector??

    }

    vector<KeyPoint> keyPoints;
    Mat descriptors;

    sift->detectAndCompute(img, noArray(), keyPoints, descriptors);


    //βαζει ολα τα descriptors σε vector
    for(int r=0; r<descriptors.rows; r++)
    {
        Desc descriptor;
        for(int c=0; c<descriptors.cols; c++)
        {
            descriptor.values.push_back(descriptors.at<float>(r,c));
        }

        res.push_back(descriptor);
    }

    return res;
}

