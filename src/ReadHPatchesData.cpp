#include "../include/ReadHPatchesData.h"
#include "../include/ReadSplitData.h"
#include "../include/StoreSplitData.h"
#include <iostream>
#include <filesystem>
#include <numeric>
#include <algorithm>

// for convenience
using namespace std;
using namespace cv;
namespace fs = filesystem;

// function to extract SIFT descriptors from the HPatches training set
vector<Desc> GetHPatchesTrainingDescriptors(const string& root, int S, Ptr<SIFT>& sift, std::mt19937& gen)
{
    vector<Desc> points;
    if(S<=0) return points;

    for(int i=0; i<GetSplitSize(); i++)
    {
        Sequence seq = GetSplitSequence(i);
        
        // find only the training images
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
            Image img(seq.GetName(), "HPatches", "train");
            vector<Desc> imgDescs = GetImageDescriptors(imgPath.string(), sift);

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

// function to extract SIFT descriptors from a single image
vector<Desc> GetImageDescriptors(const string& imgPath, Ptr<SIFT>& sift)
{
    Mat img = imread(imgPath, IMREAD_GRAYSCALE);
    vector<Desc> res;

    if(img.empty())
    {
        cout << "Could not Open:" << imgPath << endl;
        return res;

    }

    vector<KeyPoint> keyPoints;
    Mat descriptors;

    sift->detectAndCompute(img, noArray(), keyPoints, descriptors);


    // puts all descriptors into a vector of Desc struct
    for(int r=0; r<descriptors.rows; r++)
    {
        Desc descriptor;
        descriptor.values.reserve(descriptors.cols);
        for(int c=0; c<descriptors.cols; c++)
        {
            descriptor.values.push_back(descriptors.at<float>(r,c));
        }

        res.push_back(descriptor);
    }

    return res;
}

// save in a txt file the cache of the BoVW
bool SaveBoVWCacheTxt(const string& cachePath, const vector<Image>& queries, const vector<Image>& database, const string& given_set)
{
    // check if file open was successful
    ofstream out(cachePath);
    if (!out.is_open()){
        return false;
    }
    // return dimension of query's image vector
    size_t dim = queries.empty() ? 0 : queries[0].getImageVector().size();
    // write in file the size of both vectors and image_vector size
    out << queries.size() << " " << database.size() << " " << dim << "\n";

    // save image vectors from given set (validation or test)
    for (auto img = queries.begin(); img != queries.end(); img++){
        out << img->getImageId() << " hpatches " << given_set;

        const auto& vec = img->getImageVector();
        // print every image vector of this query
        for (auto valImg = vec.begin(); valImg != vec.end(); valImg++) {
            out << " " << *valImg;
        }
        out << "\n";
    }

    // Save database vectors (hp patches remainings + mirflickr distractors)
    for (auto dbp = database.begin(); dbp != database.end(); dbp++){
        out << dbp->getImageId() << " hpatches " << given_set;

        const auto& vec = dbp->getImageVector();
        // print every image vector of this query
        for (auto valDbp = vec.begin(); valDbp != vec.end(); valDbp++) {
            out << " " << *valDbp;
        }
        out << "\n";
    }

    return out.good(); //safety check: returns bool depending on the success of the procedure
}


bool LoadBoVWCacheTxt(const string& cachePath, vector<Image>& queries, vector<Image>& database)
{
    // check if file can be opened
    ifstream in(cachePath);
    if (!in.is_open()){ 
        return false;
    }
    size_t qCount = 0, dbCount = 0, dim = 0;
    // if any variable has zero value then no valid entry
    if (!(in >> qCount >> dbCount >> dim) || qCount == 0 || dbCount == 0 || dim == 0) {
        return false;
    }
    // reserve space for the vectors
    queries.clear();
    queries.reserve(qCount);
    database.clear();
    database.reserve(dbCount);

    // we start by loading the queries
    for (size_t i = 0; i < qCount; i++){
        string id, src, sub;
        // check if we got all the values
        if (!(in >> id >> src >> sub)) return false;

        vector<double> vec(dim);
        // check if the image vector was loaded correctly
        for (size_t d = 0; d < dim; ++d) {
            if (!(in >> vec[d])) return false;
        }
        // store in the constructor of each image you create the appropriate values
        Image img(id, src, sub);
        // assign the image vector
        img.setImageVector(vec);
        queries.push_back(img);
    }

    // loading now the database
    for (size_t i = 0; i < dbCount;i++){
        // check if we got valid values
        string id, src, sub;
        if (!(in >> id >> src >> sub)) return false;

        vector<double> vec(dim);
        for (size_t d = 0; d < dim; ++d) {
            if (!(in >> vec[d])) return false;
        }
        // construct image as before and store the object in the database vector
        Image img(id, src, sub);
        img.setImageVector(vec);
        database.push_back(img);
    }
    return true; // we reached the end, so no problems encountered
}