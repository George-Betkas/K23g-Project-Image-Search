#ifndef DLT_H
#define DLT_H

#include "SVD.h"
#include <vector>

class DLT {
    private:
        Eigen::Matrix3d T;  // Transformation matrix for start points
        Eigen::Matrix3d Th; // Transformation matrix for end points 
        SVD svd; // SVD object for computing null space
    public:
        // constructor initialize the transformation matrices as identity matrices
        DLT(): T(Eigen::Matrix3d::Identity()), Th(Eigen::Matrix3d::Identity()) {};
        // normalize points
        bool normalizePoints(const std::vector<Eigen::Vector2d>& startPoints, const std::vector<Eigen::Vector2d>& endPoints,
                                        std::vector<Eigen::Vector2d>& normStart, std::vector<Eigen::Vector2d>& normEnd);
        // build DLT matrix with the normalized points
        Eigen::MatrixXd buildDLTMatrix(const std::vector<Eigen::Vector2d>& normStart, const std::vector<Eigen::Vector2d>& normEnd);
        // compute the homography
        bool computeHomography(const std::vector<Eigen::Vector2d>& startPoints, const std::vector<Eigen::Vector2d>& endPoints, Eigen::Matrix3d& H);
};
#endif