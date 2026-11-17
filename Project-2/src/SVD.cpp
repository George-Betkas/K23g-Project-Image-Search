#include "../include/SVD.h"
#include <Eigen/SVD>
#include <iostream>

using namespace std;

// Compute SVD and return the null space vector (last column of V)
Eigen::Matrix3d computeNullSpace(const Eigen::MatrixXd& matrix, const Eigen::Matrix3d& T, const Eigen::Matrix3d& Tr)
{
    if (matrix.cols() == 0){
        cerr << "Error: Matrix is empty." << endl;
    }
    Eigen::JacobiSVD<Eigen::MatrixXd> svd(matrix, Eigen::ComputeFullV);

    // create the 3x3 matrix from the last column of V (the null space vector)
    Eigen::Matrix3d H = svd.matrixV().col(8).reshaped(3, 3);
    // denormalize the matrix using the provided transformation matrices
    H = Tr * H * T;
    return H;
}