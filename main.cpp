#include <iostream>
#include <fstream>
#include <string>
#include <filesystem>

#include "ReadSplitData.h"
#include "StoreSplitData.h"
#include "ReadHPatchesData.h"
#include "kmeans.h"
#include "ImageVector.h"
#include "IVFFlat.h"
#include <cmath>


#define ERROR -1

using namespace std;
namespace fs = filesystem;




int main(int argc, char* argv[])
{

    string hpFile, mirFile, splitFile;
    int S, seed, D;

    for (int i=1; i<argc; i++)
    {
        

        string arg = argv[i];

        if (arg == "-hp" && i+1 < argc)
        {
            hpFile = argv[i+1];
            i++;
        }
        else if  (arg == "-mir" && i+1 < argc)
        {
            mirFile = argv[i+1];
            i++;
        }
        else if(arg == "-split" && i+1 < argc)
        {
            splitFile = argv[i+1];
            i++;
        }
        else if(arg =="-S" && i+1 <argc)
        {
            S=stoi(argv[i+1]);
            i++;
        }
        else if(arg =="-seed" && i+1 <argc)
        {
            seed=stoi(argv[i+1]);
            i++;
        }
        else if(arg =="-D" && i+1 <argc)
        {
            D=stoi(argv[i+1]);
            i++;
        }
        else
        {
            cout << "Unexpected argument in command line\n";
            return -1;
        }
    }

    //READ SPLIT FILE
    if(ReadSplitData(splitFile) == ERROR)
    {
        return ERROR;
    }

    //GET TRAINING DATA
    vector<Desc> trainDesc = GetHPatchesTrainingDescriptors(hpFile, S, seed);
    cout<<"Train descriptors:" << trainDesc.size() << endl;

    //K-MEANS
    int K = 8;
    KResult res = runKMeans(trainDesc, K, seed);
    cout<< "Centers: " << res.centroids.size() <<endl;
    cout<< "Cluster Assignments: " << res.assignments.size() <<endl;
    cout<<"Iters: "<< res.iterations<<endl;
    
    //GET HPATCHES IMAGE VECTORS
    vector<ImgVectorRecord> hpVectors;

    for(int i=0; i<GetSplitSize(); i++)
    {
        Sequence seq = GetSplitSequence(i);

        fs::path seqPath = fs::path(hpFile) / seq.GetName();

        for(int n=1; n<7; n++)
        {
            fs::path imgPath = seqPath / (to_string(n) + ".ppm");

            if(!fs::is_regular_file(imgPath))
            {
                cerr<< "Image not found: " << imgPath << endl;
                continue;
            }
            
            vector<Desc> descriptors = GetImageDescriptors(imgPath.string());

            if(descriptors.empty())
            {
                continue;
            }
            
            vector<double> histogram = CreateImageVector(descriptors, res.centroids);

            hpVectors.push_back({"HPatches", seq.GetSubset(),seq.GetName(), n, histogram});


        }
    }

    cout<<"HPatches image vectors: " << hpVectors.size() << endl;


    //HPATCHES QUERIES
    vector<ImgVectorRecord> validationQueries;
    vector<ImgVectorRecord> validationData;
    vector<ImgVectorRecord> testQueries;
    vector<ImgVectorRecord> testData;

    for(const ImgVectorRecord& image : hpVectors)
    {
        if(image.set == "validation")
        {
            if(image.imgId == 1)
            {
                validationQueries.push_back(image);
            }
            else
            {
                validationData.push_back(image);
            }
        }
        else if (image.set == "test")
        {
            if(image.imgId == 1)
            {
                testQueries.push_back(image);    
            }
            else
            {
                testData.push_back(image);
            }
        }
        
        
    }

    cout<<"Validation Queries: " << validationQueries.size() << endl;
    cout<<"Validation Database: " << validationData.size() << endl;

    cout<<"Test Queries: " << testQueries.size() << endl;
    cout<<"Test Database: " << testData.size() << endl;

    //GET MIRFLICKR IMAGE VECTORS
    vector<ImgVectorRecord> mirVectors;
    int validImg = 0;

    if(D != 1000 && D != 5000 && D != 10000 && D != 25000)
    {
        cerr << "Invalid value for D..." << endl;
        return ERROR;
    }
    
    for(int i=1; i<=25000 && validImg < D; i++)
    {
        fs::path imgPath = fs::path(mirFile) / ("im"+to_string(i)+".jpg");

        if(!fs::is_regular_file(imgPath))
        {
            continue;
        }

        vector<Desc> descriptors = GetImageDescriptors(imgPath.string());

        if(descriptors.empty())
        {
            continue;  
        }

        vector<double> histogram = CreateImageVector(descriptors, res.centroids);

        mirVectors.push_back({"MirFlickr", "0", imgPath.filename().string(), 0, histogram});

        validImg++;
    }

    //ADDING MIRFLICKR DISTRACTIONS TO HPATCHES QUERIES
    for(int i=0; i<mirVectors.size(); i++)
    {
        validationData.push_back(mirVectors[i]);
        testData.push_back(mirVectors[i]);
    }

    cout<< "MirFlickr vectors: " << mirVectors.size() <<endl;
    cout << "Validation data final: " << validationData.size() << endl;
    cout << "Test data final: " << testData.size() << endl;


    //IVFFLAT SEARCH
    int nProbe=5;
    int ivfcluster = ceil(sqrt(validationData.size()));
    
    IVFFlatSearch ivf(ivfcluster, nProbe, seed);
    ivf.buildIndex(validationData);

    for(int i=0; i<validationQueries.size(); i++)
    {
        vector<SearchResult> qres = ivf.search(validationQueries[i].histogram, validationData);

        cout<<"Query results: " << qres.size()<<endl;
    }


    int testClusters = ceil(sqrt(testData.size()));
    IVFFlatSearch testIndex(testClusters, nProbe, seed);
    testIndex.buildIndex(testData);

    for(int i=0; i<testQueries.size(); i++)
    {
        vector<SearchResult> qres = testIndex.search(testQueries[i].histogram, testData);

        cout<<"Test results: " << qres.size()<<endl;
    }
    

    return 0;
}