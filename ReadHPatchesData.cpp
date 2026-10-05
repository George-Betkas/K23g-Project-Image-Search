#include <iostream>
#include "ReadHPatchesData.h"
#include "ReadSplitData.h"
#include "StoreSplitData.h"
#include <opencv2/opencv.hpp>

using namespace std;
using namespace cv;


void GetHPImages(string path)
{
    Ptr<SIFT> sift = SIFT::create();
    
    for(int i=0; i<GetSplitSize(); i++)
    {
        Sequence seq = GetSplitSequence(i);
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

            }
            else continue;
        }
    }

    

}

