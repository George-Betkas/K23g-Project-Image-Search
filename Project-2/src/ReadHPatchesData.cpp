#include "../include/ReadHPatchesData.h"
#include "../include/ReadSplitData.h"
#include <filesystem>
#include <numeric>
#include <algorithm>

// for convenience
using namespace std;
using namespace cv;
namespace fs = filesystem;

// depending on directory file (hpatches/mirflickr) return the appropriate image path
fs::path ResolveImagePath(const string& imageId, const string& hpFile, const string& mirFile)
{
    // jpg is for mirflickr
    if (fs::path(imageId).extension() == ".jpg") {
        return fs::path(mirFile) /imageId;
    }
    // ppm is for hpatches
    return fs::path(hpFile) /(imageId + ".ppm");
}
// check if we loaded sift data and respond appropriately
bool EnsureSiftLoaded(Image& img, const string& hpFile, const string& mirFile,
                      const string& siftCacheDir, bool forceRecompute)
{
    // if image data is not empty, then we have loaded the sift
    if (!img.getImageData().empty()) {
        return true;
    }
    string cacheFile;
    // if directory is not empty, search for cache file
    if (!siftCacheDir.empty()) {
        string safeId = img.getImageId();
        replace(safeId.begin(), safeId.end(), '/', '_'); // for name of the cache file
        // get cache file name
        cacheFile = (fs::path(siftCacheDir) / (safeId + ".bin")).string();
        // if we dont need to recompute, cache file exists then load and return with success
        if (!forceRecompute && fs::exists(cacheFile) && LoadSiftCache(cacheFile, img)) {
            return true;
        }
    }
    // get image path and find the image data
    fs::path imgPath = ResolveImagePath(img.getImageId(), hpFile, mirFile);
    img.findSIFTdata(imgPath.string());
    // check if we need to save the image data to the image object
    if (!img.getImageData().empty() && !cacheFile.empty()) {
        SaveSiftCache(cacheFile, img);
    }
    // return true if we have image data, else false
    return !img.getImageData().empty();
}

// function to extract SIFT descriptors from the HPatches training set
vector<vector<double>> GetHPatchesTrainingDescriptors(const string& root, int S, mt19937& gen,
                                                      const string& siftCacheDir, bool forceRecompute)
{
    vector<vector<double>> points;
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
            // extract image id from path
            string imageId = seq.GetName() + "/" + imgPath.stem().string();
            Image img(imageId, "hpatches", "train");
            
            // make sure sift data from hpatches is saved in the image else if it failed continue to the next one
            if (!EnsureSiftLoaded(img, root, "", siftCacheDir, forceRecompute))
            {
                continue;
            }
            // extract image data
            const auto& data = img.getImageData();

            //Shuffles the indices to get up to S random descriptors per image.
            vector<int> indices(data.size());
            iota(indices.begin(), indices.end(), 0);
            shuffle(indices.begin(), indices.end(), gen);

            int count = min(S, static_cast<int>(indices.size()));

            for(int j=0; j<count; j++)
            {
                points.push_back(data[indices[j]].descriptors);
            }
        }
    }
    return points;
}


// save in a txt file the cache of the BoVW
bool SaveBoVWCacheTxt(const string& cachePath, const vector<Image>& queries, const vector<Image>& database, const string& given_set)
{
    (void)given_set;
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
        out << img->getImageId() << " " << img->getDataset() << " " << img->getKind();

        const auto& vec = img->getImageVector();
        // print every image vector of this query
        for (auto valImg = vec.begin(); valImg != vec.end(); valImg++) {
            out << " " << *valImg;
        }
        out << "\n";
    }

    // Save database vectors (hp patches remainings + mirflickr distractors)
    for (auto dbp = database.begin(); dbp != database.end(); dbp++){
        out << dbp->getImageId() << " " << dbp->getDataset() << " " << dbp->getKind();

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

// save in a bin file the cache of image data
bool SaveSiftCache(const string& cachePath, const Image& img)
{
    ofstream out(cachePath, ios::binary);
    if (!out) return false;

    const auto& data = img.getImageData();

    // Saves the image dimensions and the keypoint count
    int width = img.getWidth();
    int height = img.getHeight();
    int count = static_cast<int>(data.size());

    out.write((const char*)&width, sizeof(width));
    out.write((const char*)&height, sizeof(height));
    out.write((const char*)&count, sizeof(count));

    // For every keypoint we store its x, y coordinates and its descriptor values
    for (const SiftData& point : data) {
        if (point.descriptors.size() != 128) return false;

        out.write((const char*)(point.coords.data()), 2 * sizeof(double));
        out.write((const char*)(point.descriptors.data()), 128 * sizeof(double));
    }

    out.close();
    return out.good();
}

// load image data from bin cache shift file 
bool LoadSiftCache(const string& cachePath, Image& img)
{
    ifstream in(cachePath, ios::binary);
    if (!in) return false;

    // Reads and checks the image dimensions and number of keypoints
    int width, height, count;
    if (!in.read((char*)&width, sizeof(width)) ||
        !in.read((char*)&height, sizeof(height)) ||
        !in.read((char*)&count, sizeof(count))) {
        return false;
    }
    if (width <= 0 || height <= 0 || count < 0){
        return false;
    }
    vector<SiftData> data(count);

    // For every keypoint we read its coordinates along with descriptor values
    for (SiftData& point : data){
        if (!in.read((char*)(point.coords.data()), 2 * sizeof(double))){
            return false;
        }
        // each descriptor is of size 128
        point.descriptors.resize(128);
        if (!in.read((char*)(point.descriptors.data()), 128 * sizeof(double))){
            return false;
        }
    }
    // Update the image after all keypoints have been read successfully
    img.setWidth(width);
    img.setHeight(height);
    img.setImageData(data);
    return true;
}