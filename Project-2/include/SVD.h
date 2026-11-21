#ifndef SVD_H
#define SVD_H

#include <Eigen/Dense>

class SVD {
    public:
        bool SVD::computeNullSpace(const Eigen::MatrixXd& matrix, Eigen::VectorXd& h) const;
};

#endif