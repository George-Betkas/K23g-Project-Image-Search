#ifndef RANSAC_H
#define RANSAC_H

#include "ImageVector.h"
#include <vector>
#include <Eigen/Dense>
#include <random>
#include <algorithm>
#include <cmath>
#include <iostream>
#include <limits>


class RANSAC {
private:
    
    //For each match we store a point from image 1 and its corresponding point in image 2
    std::vector<std::pair<Eigen::Vector2d, Eigen::Vector2d>> matches; // Store matched points


public:
    /// constructor
    RANSAC();
    // find matches of points between two images based on their descriptors
    void findmatches(const Image& img1, const Image& img2, double rho);

    //Samples 4 different matches and adds their coordinates to StartPoints and EndPoints vectors
    bool findSampling(std::mt19937& gen, std::vector<Eigen::Vector2d>& startPoints, std::vector<Eigen::Vector2d>& endPoints) const;
    //Updates the total trial limit by assessing the most inlier count from a homography and calculating the probability of a successful p
    int adaptiveLimit(int bestInlierCount, double p, int limit) const;
    //Projects the startPoint with H and returns its euclidean distance from the real endPoint in pixels
    double reprojectionError(const Eigen::Matrix3d& H, const Eigen::Vector2d& startPoint, const Eigen::Vector2d& endPoint) const;
    //Returns true if there is a duplicate point in one image or a triplet that is almost collinear
    bool isSampleDegenerate(const std::vector<Eigen::Vector2d>& points) const;
    
    // implement next
    void compareImages();
};
#endif