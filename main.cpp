#include <iostream>
#include <fstream>
#include <string>
#include <filesystem>
#include <vector>
// image and data manipulation headers
#include "ReadSplitData.h"
#include "StoreSplitData.h"
#include "ReadHPatchesData.h"
//Added includes
#include <opencv2/opencv.hpp>
#include "kmeans.h"
#include "ImageVector.h"
#include "IVFFlat.h"
#include <cmath>
#include "ExactSearcher.h"
#include "LSHSearcher.h"
#include "IVFPQ.h"


#define ERROR -1

// for convenience
using namespace std;
namespace fs = std::filesystem;

int main(int argc, char* argv[])
{
    string hpFile, mirFile, splitFile, given_set, outputFile;
    int vocab = 0, S = 500,  seed = 0, D=1000, kClusters = -1, nProbe = 5;
    // variables necessary for the methods (and their default values)
    string search_method = "";
    int L = 5;
    int K = 4;
    double w = 0.05;
    // Check the arguments of main
    for (int i=1; i<argc; i++)
    {
        if (i + 1 > argc){
            cout << "Missing argument for " << argv[i] << endl;
            return ERROR;
        }

        string arg = argv[i];

        if (arg == "-hp"){
            hpFile = argv[++i];
        }
        else if  (arg == "-mir"){
            mirFile = argv[++i];
        }
        else if(arg == "-split"){
            splitFile = argv[++i];
        }
        else if(arg == "-vocab"){
            vocab = atoi(argv[++i]);
        }
        else if(arg == "-S"){
            S = atoi(argv[++i]);
        }
        else if(arg == "-set"){
            given_set = argv[++i];
        }
        else if(arg == "-o"){
            outputFile = argv[++i];
        }
        else if(arg == "-seed"){
            seed = atoi(argv[++i]);
        }
        else if (arg == "-exact") {
            search_method = "exact";
        }
        else if (arg == "-lsh") {
            search_method = "lsh";
        }
        else if (arg == "-ivfflat") {
            search_method = "ivfflat";
        }
        else if (arg == "-ivfpq") {
            search_method = "ivfpq";
        }
        else if (arg == "-L") {
            L = atoi(argv[++i]);
        }
        else if (arg == "-D") {
            D = atoi(argv[++i]);
        }
        else if (arg == "-k") {
            K = atoi(argv[++i]);
        }
        else if (arg == "-w") {
            w = atof(argv[++i]);
        }
        else if (arg == "-kclusters") {
            kClusters = atoi(argv[++i]);
        }
        else if (arg == "-nprobe") {
            nProbe = atoi(argv[++i]);
        }
        else {
            continue; // for now
        }
    }
    // read data from split file
    if (ReadSplitData(splitFile) == ERROR)
    {
        return ERROR;
    }


    // Get random S SHIFT descriptors from training set of HPatches
    cout << "Get SIFT descriptors from training set HPatches" << endl;
    vector<Desc> trainDescs = GetHPatchesTrainingDescriptors(hpFile, S, seed);

    cout << "Train Kmeans with  K=" << vocab << endl;
    // find the kmeans and their centroids
    KResult kRes = runKMeans(trainDescs, vocab, seed);
    vector<Desc> centroids = kRes.centroids;
    
    // we dont need this vector anymore as we found the K centers
    trainDescs.clear(); 

    // Creation of the database and queries
    vector<Image> database;
    vector<Image> queries;

    cout << "Create the database and queries from this set: " << given_set << endl;
    cv::Ptr<cv::SIFT> sift = cv::SIFT::create(); 

    for (int i=0; i<GetSplitSize(); i++)
    {
        Sequence seq = GetSplitSequence(i);

        if (seq.GetSubset() != given_set) {
            continue;
        }
        // check if we have a valid folder and file
        fs::path seqPath = fs::path(hpFile) / seq.GetName();
        if(!fs::exists(seqPath) || !fs::is_directory(seqPath)) continue;
        // images that we want have the names (1 till 6)
        for (int img_num = 1; img_num <= 6; img_num++)
        {
            string imgName = to_string(img_num) + ".ppm";
            fs::path imgPath = seqPath / imgName;
            // get descriptors for these images only
            vector<Desc> descriptors = GetImageDescriptors(imgPath.string(), sift);
            
            //check for empty descriptors
            if(descriptors.empty())
            {
                continue;
            }
            // create the image object for each of the entries that we encounter
            string image_id = seq.GetName() + "/" + to_string(img_num);
            Image img(image_id, "hpatches", given_set);
            
            // store the inner image vector of each entry
            img.CreateImageVector(descriptors, centroids);

            // the first image is our query, the rest 5 are in the database
            if (img_num == 1) {
                queries.push_back(img);
            } else {
                database.push_back(img);
            }
        }
    }


    //Creation and addition of mirflickr distractors to our databases
    int validImg = 0;

    for(int id=1; id<=25000 && validImg < D; id++)
    {
        fs::path imgPath = fs::path(mirFile) / ("im" + to_string(id) + ".jpg");

        if(!fs::is_regular_file(imgPath))
        {
            continue;
        }

        vector<Desc> descriptors = GetImageDescriptors(imgPath.string(), sift);

        if(descriptors.empty())
        {
            continue;
        }

        Image img(imgPath.filename().string(), "mirflickr", "distractor");
        img.CreateImageVector(descriptors, centroids);
        database.push_back(img);

        validImg ++;
    }

    

    //Run LSH Search algorithm
    if (search_method == "lsh") 
    {
        cout << "LSH Search" << endl;

        LSHSearcher lsh(K, L, w, seed, vocab);
        lsh.buildIndex(database); 
        // for each query, search the top 10 closest images from the database
        for (size_t i = 0; i < queries.size(); i++) 
        {
            vector<SearchResult> result = lsh.search(queries[i].getImageVector(), database);
            cout << "Query: " << queries[i].getImageId() << endl;

            for (size_t j = 0; j < result.size(); j++) {
                cout << " Rank: " << (j + 1) << ": " << result[j].image_id << " (Distance: " << result[j].distance << ")" << endl;
            }
            cout << endl;
        }
    }
    // Run Exact Search Algorithm
    else if (search_method == "exact") 
    {
        cout << "Exhaustive Search" << endl;

        ExactSearcher exact;

        for (size_t i = 0; i < queries.size(); i++) 
        {
            // store query vector and distances from it and every other entry of database
            exact.store(queries[i].getImageVector(), database);
            vector<SearchResult> result = exact.search();
            cout << "Query: " << queries[i].getImageId() << endl;
            
            for (size_t j = 0; j < result.size(); j++) {
                 cout << " Rank: " << (j + 1) << ": " << result[j].image_id << " (Distance: " << result[j].distance << ")" << endl;
            }
            cout << endl;
        }
    }
    //Run IVFFlat algorithm
    else if (search_method == "ivfflat") 
    {   
        int clusters = kClusters;
        if(clusters == -1)
        {
            clusters = static_cast<int>(ceil(sqrt(static_cast<double>(database.size()))));
            
        }

        
        IVFFlatSearch ivf(clusters, nProbe, seed);
        ivf.buildIndex(database);

        for(size_t i = 0; i<queries.size(); i++)
        {
            vector<SearchResult> results = ivf.search(queries[i].getImageVector(), database);

            cout<<"Query: " << queries[i].getImageId() << " Results: " << results.size() << endl;

        }

    }

    else if(search_method == "ivfpq")
    {
        int nProbe=5;
        int M =4;
        int nbits=2;

        int clusters = static_cast<int>(ceil(sqrt(static_cast<double>(database.size()))));

        IVFPQSearch ivfpq(clusters, nProbe, seed, nbits, M);
        ivfpq.buildIndex(database);

        for(int i = 0; i<queries.size(); i++)
        {
            vector<SearchResult> results = ivfpq.search(queries[i].getImageVector(), database);

            cout<<"Query: " <<queries[i].getImageId()<< " Results: " << results.size() << endl;

            for(int j =0; j< results.size(); j++)
            {
                cout << " Rank: " << j+1 << ": " << results[j].image_id << " (Distance: " << results[j].distance << ")" <<endl;
            }
        }
    }
    

    return 0;
}