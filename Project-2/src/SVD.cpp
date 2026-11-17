#include "../include/SVD.h"
#include <Eigen/SVD>
#include <iostream>

using namespace std;

// Compute SVD and return the null space vector (last column of V)
Eigen::VectorXd computeNullSpace(const Eigen::MatrixXd& matrix)
{
    if (matrix.cols() == 0){
        cerr << "Error: Matrix is empty." << endl;
    }
    Eigen::JacobiSVD<Eigen::MatrixXd> svd(matrix, Eigen::ComputeFullV);

    return svd.matrixV().col(8);
}