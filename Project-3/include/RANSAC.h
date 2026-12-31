#ifndef RANSAC_H
#define RANSAC_H

#include "ImageVector.h"
#include "DLT.h"
#include <vector>
#include <utility>
#include <random>
#include <cmath>
#include <limits>

// useful struct to find the best model (homography + inliers)
struct BestModel {
    bool valid = false; // false means that it doesnt exist
    Eigen::Matrix3d H = Eigen::Matrix3d::Identity(); // initialize with identity matrtix
    std::vector<size_t> inliers; // vector of indices into matches
    int inlierCount;
    double medianError = std::numeric_limits<double>::max(); // for tie-breaking, initialize with positive infinity
};

class RANSAC {
private:
    //For each match we store a point from image 1 and its corresponding point in image 2
    std::vector<std::pair<Eigen::Vector2d, Eigen::Vector2d>> matches; // Store matched points
    std::vector<std::pair<int, int>> match_indices; // Store matched 0-based keypoint indices
    int matches_count;
    // dlt object
    DLT dlt;
    double computeMedian(std::vector<double>& errors) const;
    BestModel selectBest(const BestModel& b, const BestModel& c) const;
    // refine the homography using inliers
    bool refitHomography(const std::vector<size_t>& inlierIndices, double tau, Eigen::Matrix3d& H, int& Inliers, double& MedianError);
    // run RANSAC + DLT refit on the currently stored matches
    bool estimateHomography(double tau, int Tmax, double p, bool adaptive, std::mt19937& gen, Eigen::Matrix3d& H, int& inLiers, double& MedianError);
public:
    // find matches of points between two images based on their descriptors
    bool findmatches(const Image& img1, const Image& img2, double rho);
    //Getter for returning the matches size that were found
    size_t getMatchCount() const;
    //Getter for returning the matched keypoint index pairs
    const std::vector<std::pair<int, int>>& getMatchIndices() const;

    //Samples 4 different matches and adds their coordinates to StartPoints and EndPoints vectors
    bool findSampling(std::mt19937& gen, std::vector<Eigen::Vector2d>& startPoints, std::vector<Eigen::Vector2d>& endPoints) const;
    //Updates the total trial limit by assessing the most inlier count from a homography and calculating the probability of a successful p
    int adaptiveLimit(int bestInlierCount, double p, int limit) const;
    //Projects the startPoint with H and returns its euclidean distance from the real endPoint in pixels
    double reprojectionError(const Eigen::Matrix3d& H, const Eigen::Vector2d& startPoint, const Eigen::Vector2d& endPoint, double h2Limit,
                            double pNorm, double tau2) const;
    //Returns true if there is a duplicate point in one image or a triplet that is almost collinear
    bool isSampleDegenerate(const std::vector<Eigen::Vector2d>& points) const;
    // compare images using ransac algorithm
    bool compareImages(Image& img1, Image& img2, double rho, double tau, int Tmax, double p, bool adaptive, 
                       std::mt19937& gen, Eigen::Matrix3d& H, int& inLiers, double& MedianError);
    // compare externally supplied (query_idx, target_idx) matches using the same ransac algorithm
    bool compareMatches(const Image& img1, const Image& img2, const std::vector<std::pair<int, int>>& indexPairs,
                        double tau, int Tmax, double p, bool adaptive, std::mt19937& gen, Eigen::Matrix3d& H, int& inLiers, double& MedianError);
    // count how many externally supplied matches have reprojection error < tau under H
    int countMatchesUnderH(const Image& img1, const Image& img2, const std::vector<std::pair<int, int>>& indexPairs, const Eigen::Matrix3d& H, double tau) const;
};
#endif