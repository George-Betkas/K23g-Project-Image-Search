// image and data manipulation headers
#include "../include/ReadSplitData.h"
#include "../include/ReadHPatchesData.h"

//Added includes
#include "../include/ExactSearcher.h"
#include "../include/IVFPQ.h"
#include "../include/HypercubeSearcher.h"
#include "../include/LSHSearcher.h"
#include "../include/Recall.h"
#include "../include/kmeans.h"
#include "../include/ImageVector.h"
#include "../include/IVFFlat.h"
#include "../include/RANSAC.h"
#include <filesystem>
#include <chrono>


#define ERROR -1

// for convenience
using namespace std;
namespace fs = std::filesystem;

int main(int argc, char* argv[])
{
    string hpFile, mirFile, splitFile, given_set, outputFile;
    bool recompute = false;
    int vocab = 0, S = 500,  seed = 0, D=1000, kClusters = -1, nProbe = 5;
    int kproj =10, M=500, probes = 10, pqM = 16, nbits = 8;
    // variables necessary for the methods (and their default values)
    string search_method = "";
    int L = 5;
    int K = 4;
    double w = 0.05;

    // Variables needed for the second project
    int C = 50, Tmax = 2000, adaptive = 1;
    double rho = 0.8, tau = 3.0, p = 0.99;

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
            pqM = M;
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
        else if (arg == "-nbits") {
            nbits = atoi(argv[++i]);
        }
        else if (arg == "-recompute") { // if this flag is present then we will recompute the BoVW vectors + centroids and not use the cache files
            recompute = true;
        }
        else if (arg == "-C") {
            C = atoi(argv[++i]);
        }
        else if (arg == "-rho") {
            rho = stod(argv[++i]);
        }
        else if (arg == "-tau") {
            tau = stod(argv[++i]);
        }
        else if (arg == "-T") {
            Tmax = atoi(argv[++i]);
        }
        else if (arg == "-p") {
            p = stod(argv[++i]);
        }
        else if (arg == "-adaptive") {
            adaptive = atoi(argv[++i]);
        }
        else {
            cerr << "Unknown argument: " << arg << endl;
            return ERROR;
        }
    }

    // Creation of the database and queries
    vector<Image> database;
    vector<Image> queries;

    // create directory if it doesnt exist already
    fs::create_directories("data/cache");
    //check if specific bovwcache file exists with the necessary arguments
    string bovwCacheFile = "data/cache/bovw_" + given_set + "_v" + to_string(vocab) + "_S" + to_string(S) + "_D" + to_string(D) + "_seed" + to_string(seed) + ".txt";

    bool loadedFromCache = false;
    if (fs::exists(bovwCacheFile) && !recompute) { // if it doesnt need recompute load from cache file
        // if it exists then load it with the function else create it from the beginning
        cout << "Loading cached BoVW vectors from " << bovwCacheFile << endl;
        if (LoadBoVWCacheTxt(bovwCacheFile, queries, database)) {
            // show the details of each file loaded
            cout << "BoVW vectors loaded successfully! (Set: " << given_set << ", Queries: " << queries.size() << ", Database: " << database.size() << ")" << endl;
            loadedFromCache = true;
        } else {
            cerr << "Failed to load BoVW cache. Recomputing from scratch" << endl;
            // empty the vectors to start computing the cache BoVW
            queries.clear();
            database.clear();
        }
    }

    //We extract the SIFT descriptors and Keypoints for each query
    for(size_t i = 0; i< queries.size(); i++)
    {
        fs::path path = fs::path(hpFile) / (queries[i].getImageId() + ".ppm");
        queries[i].findSIFTdata(path.string());
    }

    //We extract the same SIFT data for each database image
    for(size_t i = 0; i< database.size(); i++)
    {
        Image& img = database[i];
        fs::path path;

        //We check if the image belongs to MIRFLICKR from the extension
        if(fs::path(img.getImageId()).extension() == ".jpg")
        {
            path = fs::path(mirFile) / img.getImageId();
        }
        else
        {
            path = fs::path(hpFile) / (img.getImageId() + ".ppm");
        }

        //We save the SIFT data to the image
        img.findSIFTdata(path.string());
    }



    // if we cant find the cache then create it from scratch
    if (!loadedFromCache)
    {
        // read data from split file
        if (ReadSplitData(splitFile) == ERROR)
        {
            return ERROR;
        }

        // Define a cache filename based on vocabulary size, S, and seed
        fs::create_directories("data/centroids");
        string centroidFile = "data/centroids/centroids_v" + to_string(vocab) + "_S" + to_string(S) + "_seed" + to_string(seed) + ".txt";
        vector<Desc> centroids;

        // if there is already the centroid file load it in our vector
        if (fs::exists(centroidFile) && !recompute) // && recompute == false
        {
            cout << "Loading cached centroids from " << centroidFile << endl;
            if (!LoadCentroids(centroidFile, centroids))
            {
                cerr << "Failed to load centroids from cache. Training from scratch." << endl;
            }
        }
        mt19937 gen(seed);
        cv::Ptr<cv::SIFT> sift = cv::SIFT::create();
        // if centroids is empty then we have to train kmeans
        if (centroids.empty())
        {
            // Get random S SIFT descriptors from training set of HPatches
            cout << "Get SIFT descriptors from training set HPatches" << endl;
            vector<Desc> trainDescs = GetHPatchesTrainingDescriptors(hpFile, S, sift, gen);
            
            cout << "Train Kmeans with K=" << vocab << endl;
            KResult kRes = runKMeans(trainDescs, vocab, seed);
            centroids = kRes.centroids;

            // Save trained centroids so we never have to retrain for this vocab,S,seed combination
            cout << "Saving centroids to " << centroidFile<< endl;
            SaveCentroids(centroidFile, centroids);
        }
        else
        {
            cout << "Centroids loaded successfully! Skipping K-Means training." << endl;
        }

        // Load images of HPatches based on the given set ("validation" ή "test")
        cout << "Create the database and queries from this set: " << given_set << endl;
        for (int i = 0; i < GetSplitSize(); i++)
        {
            Sequence seq = GetSplitSequence(i);

            if (seq.GetSubset() != given_set) {
                continue;
            }
            // check if we have a valid folder and file
            fs::path seqPath = fs::path(hpFile) / seq.GetName();
            if (!fs::exists(seqPath) || !fs::is_directory(seqPath)) continue;

            // images that we want have the names (1 till 6)
            for (int img_num = 1; img_num <= 6; img_num++)
            {
                string imgName = to_string(img_num) + ".ppm";
                fs::path imgPath = seqPath / imgName;

                // create the image object for each of the entries that we encounter
                string imageId = seq.GetName() + "/" + to_string(img_num);
                Image img(imageId, "hpatches", given_set);
                
                // check for empty descriptors
                if (img.getImageData().empty())
                {
                    continue;
                }

                // store the inner image vector of each entry
                img.CreateImageVector(centroids);
                // the first image is our query, the rest 5 are in the database
                if(img_num == 1)
                {
                    queries.push_back(img);
                }
                else
                {
                    database.push_back(img);
                }

            }
        }
        int validImg = 0;
        for (int id = 1; id <= 25000 && validImg < D; id++)
        {
            fs::path imgPath = fs::path(mirFile) / ("im" + to_string(id) + ".jpg");

            if (!fs::is_regular_file(imgPath))
            {
                continue;
            }

            Image img(imgPath.filename().string(), "mirflickr", "distractor");
            if (img.getImageData().empty())
            {
                continue;
            }

            img.CreateImageVector(centroids);
            database.push_back(img);
            
            validImg++;
        }

        if (validImg == 0 && D > 0) {
            cerr << "No mirflickr images were loaded from '" << mirFile<< " . Check your -mir path" << endl;
        }

        // Save the BoVW vectors to the cache file that we create
        cout << "Saving BoVW vectors to " << bovwCacheFile << "..." << endl;
        SaveBoVWCacheTxt(bovwCacheFile, queries, database, given_set);
    }
    //We have a table for every result of a query
    vector<vector<SearchResult>> allResults;

    vector<double> searchTime;
    vector<SearchResult> results;
    results.reserve(10); // maximum number of images: 10 (based on specifications)
    //Run LSH Search algorithm
    if (search_method == "lsh") 
    {
        LSHSearcher lsh(K, L, w, seed, vocab);
        lsh.buildIndex(database); 
        // for each query, search the top 10 closest images from the database
        for (size_t i = 0; i < queries.size(); i++) 
        {   
            //We get the query vector before the timer starts
            vector<double> queryVector = queries[i].getImageVector();

            //timestamp
            auto start = chrono::steady_clock::now();

            results = lsh.search(queryVector, database, C);

            //timestamp
            auto end = chrono::steady_clock::now();
            double elapsedTime = chrono::duration<double, milli> (end-start).count();
            //Adds the result to the all results vector for the later Recall@k
            allResults.push_back(results);
            searchTime.push_back(elapsedTime);
        }
    }
    // Run Exact Search Algorithm
    else if (search_method == "exact") 
    {   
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
            
            results = exact.search(C);

            //timestamp
            auto end = chrono::steady_clock::now();
            double elapsedTime = chrono::duration<double, milli> (end-start).count();


            //Adds the result to the all results vector for the later Recall@k
            allResults.push_back(results);
            searchTime.push_back(elapsedTime);
        }
    }
    // Run Hypercube Search algorithm
    else if (search_method == "hypercube")
    {
        HyperCubeSearcher cube(vocab, kproj, w, M, probes, seed);
        cube.buildIndex(database);

        for (size_t i = 0; i < queries.size(); i++)
        {
            //We get the query vector before the timer starts
            vector<double> queryVector = queries[i].getImageVector();

            //timestamp
            auto start = chrono::steady_clock::now();

            results = cube.search(queryVector, database, C);

            //timestamp
            auto end = chrono::steady_clock::now();
            double elapsedTime = chrono::duration<double, milli> (end-start).count();


            //Adds the result to the all results vector for the later Recall@k
            allResults.push_back(results);
            searchTime.push_back(elapsedTime);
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

            results = ivf.search(queryVector, database, C);

            //timestamp
            auto end = chrono::steady_clock::now();
            double elapsedTime = chrono::duration<double, milli> (end-start).count();

            allResults.push_back(results);
            searchTime.push_back(elapsedTime);
        }

    }

    else if(search_method == "ivfpq")
    {

        int clusters = kClusters;
        if(clusters == -1)
        {
            cerr<< "No -kclusters were given!"<< endl;
            return ERROR;            
        }
        

        IVFPQSearch ivfpq(clusters, nProbe, seed, nbits, pqM);
        ivfpq.buildIndex(database);

        for(size_t i = 0; i<queries.size(); i++)
        {
            //We get the query vector before the timer starts
            vector<double> queryVector = queries[i].getImageVector();

            //timestamp
            auto start = chrono::steady_clock::now();

            results = ivfpq.search(queryVector, database, C);

            //timestamp
            auto end = chrono::steady_clock::now();
            double elapsedTime = chrono::duration<double, milli> (end-start).count();

            //Adds the result to the all results vector for the later Recall@k
            allResults.push_back(results);
            searchTime.push_back(elapsedTime);
        }
    }

    // Keep the initial ranking and rerank a copy
    vector<vector<SearchResult>> afterResults = allResults;
    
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
    ofstream outFile(outputFile);
    if (!outFile.is_open()) {
        cerr << "Could not open output file: " << outputFile << std::endl;
        return ERROR;
    }
    outFile << search_method << "\n\n";

    //Seeds the generator to use it for the RANSAC samples
    mt19937 ransacGen(seed);
    //We will store the results for each query in this vector of Candidates
    vector<vector<Candidate>> verifiedCandidates(queries.size());

    for(size_t i = 0; i < queries.size(); i++)
    {
        Image& query = queries[i];

        //We go through all the candidate images to get their path and keypoints/descriptors
        for (size_t j=0; j<afterResults[i].size(); j++)
        {
            //Gets the j result for i query and locates the image in the database by it's id
            SearchResult& result = afterResults[i][j];

            //Goes through the database images to find the result
            for(size_t k = 0; k < database.size(); k++)
            {
                if(database[k].getImageId() == result.image_id)
                {
                    Image& candidate = database[k];
                    //Keeps the search result along with the inliers and median error
                    Candidate checked{result, 0, -1.0};
                    RANSAC ransac; //We make sure to use our class and cv's
                    Eigen::Matrix3d H;
                    
                    //We match the descriptors and estimate the H homography for the query-candidate pair
                    //Then it stores the inlier count and median error in checked
                    ransac.compareImages(query, candidate, rho, tau, Tmax, p, adaptive, ransacGen, H, checked.inliers, checked.medianErr);
                    //We keep every candidate
                    verifiedCandidates[i].push_back(checked);
                    //Stops scannind the database cause we found the said id
                    break;

                }
            }
        }
        //Ranks the querys candidates by inlier count or using the median error when they are equal
        rerankCandidates(verifiedCandidates[i], afterResults[i]);

    }

    //Metric sums and counts for illumination sequences
    double i_Recall5_sum = 0.0;
    double i_Recall10_sum = 0.0;
    double i_AP10_sum = 0.0;
    double i_timeSum = 0.0;
    size_t i_count = 0;

    //Metric sums and counts for viewpoint sequences
    double v_Recall5_sum = 0.0;
    double v_Recall10_sum = 0.0;
    double v_AP10_sum = 0.0;
    double v_timeSum = 0.0;
    size_t v_count = 0;

    //Calculates the values for each query
    for(size_t i=0; i<queries.size(); i++)
    {
        outFile << "Query: " << queries[i].getImageId() << "\n";

        double recall5 = RecallK(allResults[i], relevantImages[i], 5);
        double recall10 = RecallK(allResults[i], relevantImages[i], 10);
        double ap10 = APK(allResults[i], relevantImages[i], 10);

        double afterRecall5 = RecallK(afterResults[i], relevantImages[i], 5);
        double afterRecall10 = RecallK(afterResults[i], relevantImages[i], 10);
        double afterAP10 = APK(afterResults[i], relevantImages[i], 10);

        //id the category from the query's sequence name
        string queryId = queries[i].getImageId();

        if(queryId.substr(0, 2) == "i_")
        {
            i_Recall5_sum += recall5;
            i_Recall10_sum += recall10;
            i_AP10_sum += ap10;
            i_timeSum += searchTime[i];
            i_count++;
        }
        else if(queryId.substr(0, 2) == "v_")
        {
            v_Recall5_sum += recall5;
            v_Recall10_sum += recall10;
            v_AP10_sum += ap10;
            v_timeSum += searchTime[i];
            v_count++;
        }


        outFile << "Candidates: " << allResults[i].size() << endl;

        for (size_t j = 0; j < allResults[i].size() && j < 10; j++)
        {
            outFile << "Before-Rank-" << j + 1 << ": "<< allResults[i][j].image_id << endl;
        }

        // First 10 images after RANSAC 
        for (size_t j = 0; j < verifiedCandidates[i].size() && j < 10; j++)
        {
            const Candidate& checked = verifiedCandidates[i][j];

            outFile << "After-Rank-" << j + 1 << ": "<< checked.result.image_id << endl;
            outFile << "After-Inliers-" << j + 1 << ": "<< checked.inliers << endl;
            outFile << "After-MedianError-" << j + 1 << ": ";
            if (checked.medianErr >= 0.0)
            {
                outFile << checked.medianErr << endl;
            }
            else
            {
                outFile << "NA"<<endl;
            }
        }

        outFile << "Before-Recall@5: "<< recall5 << endl;
        outFile << "Before-Recall@10: "<< recall10 << endl;
        outFile << "Before-AP@10: " << ap10 << endl;
        outFile << "After-Recall@5: " << afterRecall5 << endl;
        outFile << "After-Recall@10: "<< afterRecall10 << endl;
        outFile << "After-AP@10: "<< afterAP10 << endl;
        
        
    }
    
    //We then calculate the average of said values in all the queries
    double meanRecall5 = MeanRecallK(allResults, relevantImages, 5);
    double meanRecall10 = MeanRecallK(allResults, relevantImages, 10);
    double meanAP10 = MeanAPK(allResults, relevantImages, 10);

    double meanAfterRecall5 = MeanRecallK(afterResults, relevantImages, 5);
    double meanAfterRecall10 = MeanRecallK(afterResults, relevantImages, 10);
    double meanAfterAP10 = MeanAPK(afterResults, relevantImages, 10);
    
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
    
    outFile << "\nOverall\n";
    outFile << "MeanBeforeRecall@5: "  << meanRecall5 << endl;
    outFile << "MeanBeforeRecall@10: " << meanRecall10 << endl;
    outFile << "MeanBeforeMAP@10: "    << meanAP10 << endl;
    outFile << "MeanAfterRecall@5: "   << meanAfterRecall5 << endl;
    outFile << "MeanAfterRecall@10: "  << meanAfterRecall10 << endl;
    outFile << "MeanAfterMAP@10: "     << meanAfterAP10 << endl;
    outFile << "AverageTime: "     << meanSearchTime << endl;

    
    //Write the mean stats for the illumination queries
    if(i_count > 0)
    {
        outFile << "\nIllumination\n";
        outFile << "Queries: " << i_count << "\n";
        outFile << "Mean Recall@5: " << i_Recall5_sum / i_count << "\n";
        outFile << "Mean Recall@10: " << i_Recall10_sum / i_count << "\n";
        outFile << "mAP@10: " << i_AP10_sum / i_count << "\n";
        outFile << "Average query time: " << i_timeSum / i_count << "\n";
    }

    //Write the mean stats for the viewpoint queries
    if(v_count > 0)
    {
        outFile << "\nViewpoint\n";
        outFile << "Queries: " << v_count << "\n";
        outFile << "Mean Recall@5: " << v_Recall5_sum / v_count << "\n";
        outFile << "Mean Recall@10: " << v_Recall10_sum / v_count << "\n";
        outFile << "mAP@10: " << v_AP10_sum / v_count << "\n";
        outFile << "Average query time: " << v_timeSum / v_count << "\n";
    }

    return 0;
}