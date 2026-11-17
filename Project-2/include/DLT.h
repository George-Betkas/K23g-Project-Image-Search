#ifndef DLT_H
#define DLT_H

#include <Eigen/Dense>
#include <vector>

Eigen::MatrixXd buildDLTMatrix(const std::vector<Eigen::Vector2d>& startPoints,const std::vector<Eigen::Vector2d>& endPoints);

#endif