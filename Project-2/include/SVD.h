#ifndef SVD_H
#define SVD_H

#include <Eigen/Dense>

Eigen::VectorXd computeNullSpace(const Eigen::MatrixXd& matrix);

#endif