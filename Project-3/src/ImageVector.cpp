#include "../include/ImageVector.h"
#include <algorithm>
#include <cmath>

using namespace std;

using namespace cv;

//Constructor of each image
Image::Image(string id, string ds, string k) : image_id(id)
{
    type.dataset = ds;
    type.kind = k;

}

//Implementation of getters

string Image::getImageId() const
{
    return image_id;
}

string Image::getImagePath() const
{
    return image_path;
}

void Image::setImageVector(const vector<double> vec)
{   
    image_vector = vec;
}

void Image::setImageKind(const string& newKind)
{
    type.kind = newKind;
}

void Image::setHeight(int h)
{
    height = h;
}

void Image::setWidth(int w)
{
    width = w;
}

void Image::setImageData(const std::vector<SiftData>& data)
{
    image_data = data;
}

void Image::setImagePath(const string& path)
{
    image_path = path;
}

vector<double> Image::getImageVector() const
{
    return image_vector;
}

string Image::getDataset() const
{
    return type.dataset;
}

string Image::getKind() const
{
    return type.kind;
}

const vector<SiftData>& Image::getImageData() const
{
    return image_data;
}

// Compute the euclidean distance between two vectors
double euclidean_distance(const vector<double>& v1, const vector<double>& v2) {
    double sum = 0.0;
    for (size_t i = 0; i < v1.size(); i++) {
        double diff = v1[i] - v2[i];
        sum += diff * diff;
    }   
    return sqrt(sum);
}

void Image::CreateImageVector(const vector<vector<double>>& centroids)
{
    // initialization of the histogram with zeros
    vector<double> histogram(centroids.size(), 0.0);

    // return  initialized histogram in case we dont have descriptors or centroids
    if(image_data.empty() || centroids.empty())
    {
        image_vector = histogram;
        return;
    }

    // parse descriptors and find the closest centroid for each one
    for(size_t i = 0; i<image_data.size(); i++)
    {
        int closest = 0;
        //Accessing the descriptors through the new image_data
        vector<double> descriptor = image_data[i].descriptors;

        for(size_t c=1; c<centroids.size(); c++)
        {
            if(euclidean_distance(descriptor,centroids[c])<euclidean_distance(descriptor, centroids[closest]))
            {
                closest = c;

            }
        }
        //update histogram for each closest centroid that you find
        histogram[closest]++;


    }

    double totalDesc = static_cast<double>(image_data.size());
    // apply the formula to normalize the histogram, creating the final image vector
    for(size_t i=0; i< histogram.size(); i++)
    {
        histogram[i] /= totalDesc;
    }
    double l2Norm = 0.0;
    for (double v : histogram){
        l2Norm += v * v;
    }
    l2Norm = sqrt(l2Norm);
    if (l2Norm > 0.0) {
        for (double& v : histogram){
             v /= l2Norm;
        }
    }
    // assign it to the image vector
    image_vector = histogram;
}

int Image::getWidth() const{
    return width;
}

int Image::getHeight() const{
    return height;
}

void Image::findSIFTdata(const string& imgPath, int maxFeatures)
{
    image_data.clear();
    // keep width and height of the image
    width = 0;
    height = 0;
    image_path.clear();
    Mat img = imread(imgPath, IMREAD_GRAYSCALE);
    // check if we read image sucessfully
    if (img.empty()) {
        return;
    }
    width = img.cols;
    height = img.rows;
    image_path = imgPath;
    Ptr<SIFT> sift = SIFT::create(maxFeatures);

    vector<KeyPoint> imgKeypoints;

    Mat imgDesc;

    sift->detectAndCompute(img, noArray(),imgKeypoints, imgDesc);
    // check if we found descriptors
    if (imgDesc.empty()) {
        return;
    }
    // Filter out zero-norm descriptors and cache their L1 norms
     vector<pair<int, double>> valid;
     for (int i = 0; i < imgDesc.rows; i++){
        double l1 = 0.0;
        for (int j = 0; j < imgDesc.cols; j++){
            l1 += max(0.0, static_cast<double>(imgDesc.at<float>(i, j)));
        }
        if (l1 > 1e-12){ 
            valid.push_back({i, l1});
        }
     }
     if (maxFeatures > 0 && static_cast<int>(valid.size()) > maxFeatures) {
        valid.resize(maxFeatures);
    }

     image_data.reserve(valid.size());
     for (const auto& [i, l1] : valid)
     {
        SiftData data;
        // make coordinates double type with casting
        data.coords.x() = static_cast<double>(imgKeypoints[i].pt.x);
        data.coords.y() = static_cast<double>(imgKeypoints[i].pt.y);
        data.scale = static_cast<double>(imgKeypoints[i].size);
        data.angle = (imgKeypoints[i].angle >= 0.0f) ? static_cast<double>(imgKeypoints[i].angle) * (CV_PI / 180.0) : 0.0; // convert angle to radians, set to 0 if negative
        // allocate memory space for the descriptors
        data.descriptors.reserve(imgDesc.cols);
        // compute RootSIFT descriptors
        for(int j=0; j<imgDesc.cols; j++)
        {
            double v = max(0.0, static_cast<double>(imgDesc.at<float>(i, j)));
            data.descriptors.push_back(sqrt(v / l1));
        }

        image_data.push_back(data);


    }
    
}