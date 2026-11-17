#include "../include/DLT.h"
#include <iostream>

using namespace std;

// Builds the 8x9 matrix used for the DLT. Each point correspondence contributes with 2 equations for the A
Eigen::MatrixXd buildDLTMatrix(const std::vector<Eigen::Vector2d>& startPoints,const std::vector<Eigen::Vector2d>& endPoints)
{
    if (startPoints.size() != endPoints.size())
        cerr << "Source and destination point counts must match" << endl;

    if (startPoints.size() < 4)
        cerr << "At least four point correspondences are required" << endl;

    Eigen::MatrixXd A(8, 9); // Degree of freedom 8

    for (int i = 0; i < 8; i++) {
        const double x = startPoints[i].x();
        const double y = startPoints[i].y();
        const double v = endPoints[i].x();
        const double u = endPoints[i].y();

        A.row(2 * i) << -x, -y, -1.0, 0.0, 0.0, 0.0, v * x, v * y, v;

        A.row(2 * i + 1) << 0.0, 0.0, 0.0, -x, -y, -1.0, u * x, u * y, u;
    }

    return A;
}