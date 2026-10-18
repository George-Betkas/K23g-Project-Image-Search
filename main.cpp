#include <iostream>
#include <fstream>
#include <string>
#include <filesystem>
#include "ReadSplitData.h"
#include "StoreSplitData.h"
#include "ReadHPatchesData.h"
#include "kmeans.h"
#include "ImageVector.h"

#define ERROR -1

using namespace std;


int main(int argc, char* argv[])
{

    string hpFile, mirFile, splitFile;
    int S, seed;

    for (int i=1; i<argc; i++)
    {
        

        string arg = argv[i];

        hpFile = argv[2];
        mirFile = argv[4];
        splitFile = argv[6];
        S = stoi(argv[8]);
        seed = stoi(argv[10]);

        // if (arg == "-hp" && i+1 < argc)
        // {
        //     hpFile = argv[i+1];
        //     i++;
        // }
        // else if  (arg == "-mir" && i+1 < argc)
        // {
        //     mirFile = argv[i+1];
        //     i++;
        // }
        // else if(arg == "-split" && i+1 < argc)
        // {
        //     splitFile = argv[i+1];
        //     i++;
        // }
        // else if(arg =="-S" && i+1 <argc)
        // {
        //     S=stoi(argv[i+1]);
        //     i++;
        // }
        // else if(arg =="-seed" && i+1 <argc)
        // {
        //     seed=stoi(argv[i+1]);
        //     i++;
        // }
        // else
        // {
        //     cout << "Unexpected argument in command line\n";
        //     return -1;
        // }
    }

    if(ReadSplitData(splitFile) == ERROR)
    {
        return ERROR;
    }


    vector<Desc> trainDesc = GetHPImages(hpFile, S, seed);
    cout<<"Train descriptors:" << trainDesc.size() << endl;


    int K = 8;
    KResult res = runKMeans(trainDesc, K, seed);
    cout<< "Centers" << res.centroids.size() <<endl;
    cout<< "Clusters" << res.assignments.size() <<endl;
    cout<<"Iters"<< res.iterations<<endl;
    

    for(int i =0; i<GetSplitSize(); i++)
    {
        Sequence seq = GetSplitSequence(i);

        for(int n=1; n<=6; i++)
        {
            string imgPath = hpFile + "/"+seq.GetName()+"/"+to_string(n) + ".ppm";

            vector<Desc> descriptors = GetImageDescriptors(imgPath);

            if(descriptors.empty())
            {
                continue;
            }

            vector<double> imgVector = CreateImageVector(descriptors,res.centroids);

        }
    }
    return 0;
}