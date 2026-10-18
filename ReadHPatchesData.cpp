#include <iostream>
#include "ReadHPatchesData.h"
#include "ReadSplitData.h"
#include "StoreSplitData.h"
#include "kmeans.h"
#include <opencv2/opencv.hpp>


#include <random>
#include <numeric>
#include <algorithm>

using namespace std;
using namespace cv;

static vector<Desc> points;


vector<Desc> GetHPImages(string path, int S, int seed)
{
    mt19937 gen(seed);

    Ptr<SIFT> sift = SIFT::create();
    
    for(int i=0; i<GetSplitSize(); i++)
    {
        Sequence seq = GetSplitSequence(i);

        if(seq.GetSubset()!= "train")
        {
            continue;
        }


        for(int j=1; j<=6; j++)
        {
            if(seq.GetSubset() == "train")
            {
                string imgPath = path + "/" + seq.GetName() + "/" + to_string(j) + ".ppm";
                
                Mat img = imread(imgPath, IMREAD_GRAYSCALE);

                if(img.empty())
                {
                    cout << "Could not Open:" << imgPath << endl;
                    continue; //Αν δεν ανοιξει
                }

                vector<KeyPoint> keyPoints;
                Mat descriptors;

                sift->detectAndCompute(img, noArray(), keyPoints, descriptors);

                cout << imgPath << "->" << descriptors.rows << " descs" << endl;

                //poia descriptors kratame
                int finalDescriptors = S;

                if(descriptors.rows < S){
                    finalDescriptors = descriptors.rows; 
                }

                for(int r=0; r<finalDescriptors; r++)
                {
                    Desc p;

                    for(int c=0; c< descriptors.cols; c++)
                    {
                        p.values.push_back(descriptors.at<float>(r,c));
                    }

                    points.push_back(p);
                }


            

            }
            else continue;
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

