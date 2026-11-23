#include "../include/SVD.h"
#include <iostream>

using namespace std;

// Compute SVD and return the null space vector (last column of V)
bool SVD::computeNullSpace(const Eigen::MatrixXd& matrix, Eigen::VectorXd& h) const
{
    // check if specifications of matrix are correct
    if (matrix.cols() != 9 || !matrix.allFinite()){
        cerr << "Error: Wrong matrix size." << endl;
        return false;
    }
    Eigen::JacobiSVD<Eigen::MatrixXd> svd(matrix, Eigen::ComputeFullV);

    // keep the vector of the last column of V (the null space vector)
    h = svd.matrixV().col(8);
    return true;
}