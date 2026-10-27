#include <iostream>
#include <fstream>
#include <string>
#include <filesystem>
#include <vector>
// image and data manipulation headers
#include "../include/ReadSplitData.h"
#include "../include/StoreSplitData.h"
#include "../include/ReadHPatchesData.h"
//Added includes
#include <opencv2/opencv.hpp>
#include "../include/kmeans.h"
#include "../include/ImageVector.h"
#include "../include/IVFFlat.h"
#include <cmath>
#include "../include/ExactSearcher.h"
#include "../include/LSHSearcher.h"
#include "../include/IVFPQ.h"
#include "../include/HypercubeSearcher.h"
#include "../include/LSHSearcher.h"
#include "../include/IVFPQ.h"
#include "../include/Recall.h"
#include <chrono>


#define ERROR -1

// for convenience
using namespace std;
namespace fs = std::filesystem;

int main(int argc, char* argv[])
{
    string hpFile, mirFile, splitFile, given_set, outputFile;
    int vocab = 0, S = 500,  seed = 0, D=1000, kClusters = -1, nProbe = 5;
    int kproj =0, M=0, probes =0;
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
        else if (arg == "-hypercube"){
            search_method = "hypercube";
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
        else if (arg == "-kproj") {
            kproj = atoi(argv[++i]);
        }
        else if (arg == "-M") {
            M = atoi(argv[++i]);
        }
        else if (arg == "-probes") {
            probes = atoi(argv[++i]);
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
    mt19937 gen(seed);
    cv::Ptr<SIFT> sift = SIFT::create();
    cout << "Get SIFT descriptors from training set HPatches" << endl;
    vector<Desc> trainDescs = GetHPatchesTrainingDescriptors(hpFile, S, seed, sift);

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

    //We have a table for every result of a query
    vector<vector<SearchResult>> allResults;

    vector<double> searchTime;

    //Run LSH Search algorithm
    if (search_method == "lsh") 
    {
        cout << "LSH Search" << endl;

        LSHSearcher lsh(K, L, w, seed, vocab);
        lsh.buildIndex(database); 
        // for each query, search the top 10 closest images from the database
        for (size_t i = 0; i < queries.size(); i++) 
        {   
            //We get the query vector before the timer starts
            vector<double> queryVector = queries[i].getImageVector();

            //timestamp
            auto start = chrono::steady_clock::now();

            vector<SearchResult> result = lsh.search(queryVector, database);

            //timestamp
            auto end = chrono::steady_clock::now();
            double elapsedTime = chrono::duration<double, milli> (end-start).count();
            //Adds the result to the all results vector for the later Recall@k
            allResults.push_back(result);
            searchTime.push_back(elapsedTime);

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

        
        for (size_t i = 0; i < queries.size(); i++) 
        {
            //We create a new ExactSearcher for every query so as to not affect the results in
            //case of reusing the same item
            ExactSearcher exact;
            
            //We get the query vector before the timer starts
            vector<double> queryVector = queries[i].getImageVector();

            //timestamp
            auto start = chrono::steady_clock::now();
            
            // store query vector and distances from it and every other entry of database
            exact.store(queryVector, database);
            
            vector<SearchResult> result = exact.search();

            //timestamp
            auto end = chrono::steady_clock::now();
            double elapsedTime = chrono::duration<double, milli> (end-start).count();


            //Adds the result to the all results vector for the later Recall@k
            allResults.push_back(result);
            searchTime.push_back(elapsedTime);

            cout << "Query: " << queries[i].getImageId() << endl;
            
            for (size_t j = 0; j < result.size(); j++) {
                 cout << " Rank: " << (j + 1) << ": " << result[j].image_id << " (Distance: " << result[j].distance << ")" << endl;
            }
            cout << endl;
        }
    }
    // Run Hypercube Search algorithm
    else if (search_method == "hypercube")
    {
        cout << "Hypercube Search" << endl;

        HyperCubeSearcher cube(vocab, kproj, w, M, probes, seed);
        cube.buildIndex(database);

        for (size_t i = 0; i < queries.size(); i++)
        {
            //We get the query vector before the timer starts
            vector<double> queryVector = queries[i].getImageVector();

            //timestamp
            auto start = chrono::steady_clock::now();

            vector<SearchResult> result = cube.search(queryVector, database);

            //timestamp
            auto end = chrono::steady_clock::now();
            double elapsedTime = chrono::duration<double, milli> (end-start).count();


            //Adds the result to the all results vector for the later Recall@k
            allResults.push_back(result);
            searchTime.push_back(elapsedTime);

            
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
            cerr<< "No -kclusters were given!"<< endl;
            return ERROR;            
        }

        
        IVFFlatSearch ivf(clusters, nProbe, seed);
        ivf.buildIndex(database);


        //We go through all the validation queries and passes each vector to the ivfflat along
        //with the database. We keep the vector to calculate the average at the end of the loop
        for(size_t i=0; i<queries.size(); i++)
        {
            //We get the query vector before the timer starts
            vector<double> queryVector = queries[i].getImageVector();

            //timestamp
            auto start = chrono::steady_clock::now();

            vector<SearchResult> results = ivf.search(queryVector, database);

            //timestamp
            auto end = chrono::steady_clock::now();
            double elapsedTime = chrono::duration<double, milli> (end-start).count();

            allResults.push_back(results);
            searchTime.push_back(elapsedTime);

        }

    }

    else if(search_method == "ivfpq")
    {
        int M =4;
        int nbits=2;

        int clusters = kClusters;

        if(clusters == -1)
        {
            cerr<< "No -kclusters were given!"<< endl;
            return ERROR;   
        }
        

        IVFPQSearch ivfpq(clusters, nProbe, seed, nbits, M);
        ivfpq.buildIndex(database);

        for(size_t i = 0; i<queries.size(); i++)
        {
            //We get the query vector before the timer starts
            vector<double> queryVector = queries[i].getImageVector();

            //timestamp
            auto start = chrono::steady_clock::now();

            vector<SearchResult> results = ivfpq.search(queryVector, database);

            //timestamp
            auto end = chrono::steady_clock::now();
            double elapsedTime = chrono::duration<double, milli> (end-start).count();

            //Adds the result to the all results vector for the later Recall@k
            allResults.push_back(results);
            searchTime.push_back(elapsedTime);

            cout<<"Query: " <<queries[i].getImageId()<< " Results: " << results.size() << endl;

        }
    }
    
    //Creates a vector with all the relevant images for every query
    vector<vector<string>> relevantImages;

    //For every query we get the id and create the rest of the relevant image ids
    for(size_t i=0; i<queries.size(); i++)
    {
        relevantImages.push_back(getHPatchesImageIds(queries[i].getImageId()));
    }

    //We must have a vector of results for every query. If a method missed a query then the sizes wont match
    if(allResults.size() != queries.size())
    {
        cerr<<"Search results are missing for some queries" << endl;
        return ERROR;
    }

    //Calculates the values for each query
    for(size_t i=0; i<queries.size(); i++)
    {
        double recall5 = RecallK(allResults[i], relevantImages[i], 5);

        double recall10 = RecallK(allResults[i], relevantImages[i], 10);

        double ap10 = APK(allResults[i], relevantImages[i], 10);

        cout<<"Query: " << queries[i].getImageId() << " Recall@5: " << recall5 << " Recall@10: " << recall10 << " AP@10: " << ap10 << endl;


    }

    //We then calculate the average of said values in all the queries
    double meanRecall5 = MeanRecallK(allResults, relevantImages, 5);

    double meanRecall10 = MeanRecallK(allResults, relevantImages, 10);

    double meanAP10 = MeanAPK(allResults, relevantImages, 10);

    double totalTime = 0.0;

    for(double time : searchTime)
    {
        totalTime += time;
    }

    double meanSearchTime = 0.0;

    if(!searchTime.empty())
    {
        meanSearchTime = totalTime / searchTime.size();
    }

    cout<< "Mean Recall@5: " << meanRecall5 << endl;
    cout << "Mean Recall@10: " << meanRecall10 << endl;
    cout << "mAP@10: " << meanAP10 << endl;
    cout << "Average search time per query: " << meanSearchTime << " ms." << endl;

    return 0;
}