#ifndef SVD_H
#define SVD_H

#include <Eigen/Dense>

Eigen::Matrix3d computeNullSpace(const Eigen::MatrixXd& matrix, const Eigen::Matrix3d& T, const Eigen::Matrix3d& Tr);

#endif