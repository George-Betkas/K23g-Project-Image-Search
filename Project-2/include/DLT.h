#ifndef DLT_H
#define DLT_H

#include <Eigen/Dense>
#include <vector>

void normalizePoints(std::vector<Eigen::Vector2d>& startPoints, std::vector<Eigen::Vector2d>& endPoints, Eigen::Matrix3d T, Eigen::Matrix3d& Tr);
Eigen::MatrixXd buildDLTMatrix(const std::vector<Eigen::Vector2d>& startPoints, const std::vector<Eigen::Vector2d>& endPoints);

#endif