#ifndef DLT_H
#define DLT_H

#include <Eigen/Dense>
#include <vector>

Eigen::Matrix3d createT(double nx, double ny, double s);
Eigen::Matrix3d createT_inv(double nx, double ny, double s);
void normalizePoints(std::vector<Eigen::Vector2d>& startPoints, std::vector<Eigen::Vector2d>& endPoints, Eigen::Matrix3d& T, Eigen::Matrix3d& Th);
Eigen::MatrixXd buildDLTMatrix(const std::vector<Eigen::Vector2d>& startPoints, const std::vector<Eigen::Vector2d>& endPoints);


#endif