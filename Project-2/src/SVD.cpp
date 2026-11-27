#include "../include/SVD.h"
#include <iostream>

using namespace std;

// Compute SVD and return the null space vector (last column of V)
bool SVD::computeNullSpace(const Eigen::MatrixXd& matrix, Eigen::VectorXd& h) const
{
    // check if specifications of matrix are correct
    if (matrix.rows() < 8 || matrix.cols() != 9 || !matrix.allFinite()){
        cerr << "Error: Wrong matrix size." << endl;
        return false;
    }

    // if matrix is 8x9 known dimensions dont heap allocate the matrix for faster computations
    if (matrix.rows() == 8){
        Eigen::Matrix<double, 8, 9> A = matrix;
        Eigen::JacobiSVD<Eigen::Matrix<double, 8, 9>> svd(A, Eigen::ComputeFullV);
        h = svd.matrixV().col(8);
        return true;
    }

    // if m > 4 inliers then dynamic size, generic type
    Eigen::JacobiSVD<Eigen::MatrixXd> svd(matrix, Eigen::ComputeFullV);
    h = svd.matrixV().col(8);
    return true;
}

// check if matrix is invertible utlizing singular values
bool SVD::isInvertible(const Eigen::Matrix3d& H, double eRank) const
{
    if (!H.allFinite()) {
        return false;
    }
    Eigen::JacobiSVD<Eigen::Matrix3d> svdH(H);
    const Eigen::Vector3d s = svdH.singularValues();
    // check if singular values comparison are valid using formula
    return (s.allFinite() && s(0) > 0.0 && (s(2) / s(0)) > eRank);
}