#ifndef SVD_H
#define SVD_H

#include <Eigen/Dense>

class SVD {
    public:
        bool computeNullSpace(const Eigen::MatrixXd& matrix, Eigen::VectorXd& h) const;
        bool isInvertible(const Eigen::Matrix3d& H, double eRank = 1e-12) const;
};

#endif