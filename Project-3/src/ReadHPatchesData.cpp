#include "../include/ReadHPatchesData.h"
#include "../include/ReadSplitData.h"
#include <filesystem>
#include <numeric>
#include <algorithm>
#include <cstdint>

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
                      const string& siftCacheDir, bool forceRecompute, int maxFeatures)
{
    fs::path imgPath = ResolveImagePath(img.getImageId(), hpFile, mirFile);
    // if image data is not empty and we dont need to recompute, then we have loaded the sift
    if (!forceRecompute && !img.getImageData().empty()) {
        if (img.getImagePath().empty()){
            img.setImagePath(imgPath.string());
        }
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
            if (img.getImagePath().empty()){
                img.setImagePath(imgPath.string());
            }
            return true;
        }
    }
    // get image path and find the image data
    img.findSIFTdata(imgPath.string(), maxFeatures);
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
            if (!EnsureSiftLoaded(img, root, "", siftCacheDir, forceRecompute, S))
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

namespace {
constexpr uint32_t SIFT_CACHE_MAGIC = 0x53465433; // "SFT3" (RootSIFT + scale/angle)
}

//Saves SIFT data in uint8 if possible to achieve lowest space capacity
bool SaveSiftCache(const string& cachePath, const Image& img)
{
    const auto& data = img.getImageData();

    // Detect the most compact lossless representation for coords and descriptors
    bool coordsAreFloat = true;
    bool descsAreU8 = true;
    bool descsAreFloat = true;

    for (const SiftData& point : data) {
        if (point.descriptors.size() != 128) return false;

        if (coordsAreFloat) {
            if (static_cast<double>(static_cast<float>(point.coords[0])) != point.coords[0] ||
                static_cast<double>(static_cast<float>(point.coords[1])) != point.coords[1]) {
                coordsAreFloat = false;
            }
        }
        for (double v : point.descriptors) {
            if (descsAreU8 && !(v >= 0.0 && v <= 255.0 && static_cast<double>(static_cast<uint8_t>(v)) == v)) {
                descsAreU8 = false;
            }
            if (descsAreFloat && static_cast<double>(static_cast<float>(v)) != v) {
                descsAreFloat = false;
            }
        }
    }

    uint8_t coordType = coordsAreFloat ? 0 : 1;               // 0: float, 1: double
    uint8_t descType = descsAreU8 ? 0 : (descsAreFloat ? 1 : 2); // 0: uint8_t, 1: float, 2: double

    ofstream out(cachePath, ios::binary);
    if (!out) return false;

    int width = img.getWidth();
    int height = img.getHeight();
    int count = static_cast<int>(data.size());

    out.write(reinterpret_cast<const char*>(&SIFT_CACHE_MAGIC), sizeof(SIFT_CACHE_MAGIC));
    out.write(reinterpret_cast<const char*>(&coordType), sizeof(coordType));
    out.write(reinterpret_cast<const char*>(&descType), sizeof(descType));
    out.write(reinterpret_cast<const char*>(&width), sizeof(width));
    out.write(reinterpret_cast<const char*>(&height), sizeof(height));
    out.write(reinterpret_cast<const char*>(&count), sizeof(count));

    uint8_t u8Buf[128];
    float f32Buf[128];

    for (const SiftData& point : data) {
        if (coordType == 0) {
            float xy[2] = { static_cast<float>(point.coords[0]), static_cast<float>(point.coords[1]) };
            out.write(reinterpret_cast<const char*>(xy), sizeof(xy));
        } else {
            out.write(reinterpret_cast<const char*>(point.coords.data()), 2 * sizeof(double));
        }
        double sa[2] = { point.scale, point.angle };
        out.write(reinterpret_cast<const char*>(sa), sizeof(sa));
        if (descType == 0) {
            for (int d = 0; d < 128; ++d) u8Buf[d] = static_cast<uint8_t>(point.descriptors[d]);
            out.write(reinterpret_cast<const char*>(u8Buf), sizeof(u8Buf));
        } else if (descType == 1) {
            for (int d = 0; d < 128; ++d) f32Buf[d] = static_cast<float>(point.descriptors[d]);
            out.write(reinterpret_cast<const char*>(f32Buf), sizeof(f32Buf));
        } else {
            out.write(reinterpret_cast<const char*>(point.descriptors.data()), 128 * sizeof(double));
        }
    }

    out.flush();
    bool ok = out.good();
    out.close();
    if (!ok) {
        error_code ec;
        fs::remove(cachePath, ec);
        return false;
    }
    return true;
}

// load image data from compact bin cache file and converts directly into double values
bool LoadSiftCache(const string& cachePath, Image& img)
{
    ifstream in(cachePath, ios::binary);
    if (!in) return false;

    uint32_t magic = 0;
    uint8_t coordType = 0, descType = 0;
    int width = 0, height = 0, count = 0;

    if (!in.read(reinterpret_cast<char*>(&magic), sizeof(magic)) ||
        magic != SIFT_CACHE_MAGIC ||
        !in.read(reinterpret_cast<char*>(&coordType), sizeof(coordType)) ||
        !in.read(reinterpret_cast<char*>(&descType), sizeof(descType)) ||
        !in.read(reinterpret_cast<char*>(&width), sizeof(width)) ||
        !in.read(reinterpret_cast<char*>(&height), sizeof(height)) ||
        !in.read(reinterpret_cast<char*>(&count), sizeof(count))) {
        return false;
    }
    if (width <= 0 || height <= 0 || count <= 0 || coordType > 1 || descType > 2) {
        return false;
    }

    vector<SiftData> data(count);
    uint8_t u8Buf[128];
    float f32Buf[128];

    for (SiftData& point : data) {
        if (coordType == 0) {
            float xy[2];
            if (!in.read(reinterpret_cast<char*>(xy), sizeof(xy))) return false;
            point.coords[0] = static_cast<double>(xy[0]);
            point.coords[1] = static_cast<double>(xy[1]);
        } else {
            if (!in.read(reinterpret_cast<char*>(point.coords.data()), 2 * sizeof(double))) {
                return false;
            }
        }
        double sa[2];
        if (!in.read(reinterpret_cast<char*>(sa), sizeof(sa))) return false;
        point.scale = sa[0];
        point.angle = sa[1];
        point.descriptors.resize(128);
        if (descType == 0) {
            if (!in.read(reinterpret_cast<char*>(u8Buf), sizeof(u8Buf))) return false;
            for (int d = 0; d < 128; ++d) point.descriptors[d] = static_cast<double>(u8Buf[d]);
        } else if (descType == 1) {
            if (!in.read(reinterpret_cast<char*>(f32Buf), sizeof(f32Buf))) return false;
            for (int d = 0; d < 128; ++d) point.descriptors[d] = static_cast<double>(f32Buf[d]);
        } else {
            if (!in.read(reinterpret_cast<char*>(point.descriptors.data()), 128 * sizeof(double))) {
                return false;
            }
        }
    }

    img.setWidth(width);
    img.setHeight(height);
    img.setImageData(data);
    return true;
}