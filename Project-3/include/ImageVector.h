#ifndef IMAGE_VECTOR
#define IMAGE_VECTOR

#include "../include/kmeans.h"
#include <cmath>
#include <Eigen/Dense>
#include <opencv2/opencv.hpp>




// function for computing the euclidean distance between two vectors
double euclidean_distance(const std::vector<double>& v1, const std::vector<double>& v2);

// struct for the results of the search
struct SearchResult {
    std::string image_id;
    double distance;
    // helpful function to sort the results based on distance
    bool operator<(const SearchResult& other) const {
        return distance < other.distance;
    }
};

struct SiftData{
    Eigen::Vector2d coords;
    double scale = 0.0;
    double angle = 0.0; // radians
    std::vector<double> descriptors;
};

// Class representing an image with its ID and vector representation
class Image {
private:
    std::string image_path;
    std::string image_id;
    std::vector<double> image_vector;
    int width = 0;
    int height = 0;
    // type of image (HPatches or MIRFLICKR | validation or test)
    struct ImageType{ 
        std::string dataset;
        std::string kind;
    };

    
    std::vector<SiftData> image_data;

    ImageType type;


public: 
    // constructor of each image
    Image(std::string id, std::string ds, std::string k);

    // creates the image vector based on the descriptors and centroids
    void CreateImageVector(const std::vector<std::vector<double>>& centroids);
  
    //Setter 
    void setImagePath(const std::string& path);
    void setImageVector(const std::vector<double> vec);
    void setImageKind(const std::string& newKind);
    void setHeight(int h);
    void setWidth(int w);
    void setImageData(const std::vector<SiftData>& data);


    void findSIFTdata(const std::string& imgPath, int maxFeatures = 500);

    //Getters
    std::string getImageId() const;
    std::string getImagePath() const;
    std::vector<double> getImageVector() const;
    std::string getDataset() const;
    std::string getKind() const;
    const std::vector<SiftData>& getImageData() const;
    int getWidth() const;
    int getHeight() const;
};
#endif