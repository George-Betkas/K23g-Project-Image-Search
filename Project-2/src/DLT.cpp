#include "../include/DLT.h"
#include <iostream>
#include <cmath>

using namespace std;




Eigen::Matrix3d createT(double nx, double ny, double s)
{
    Eigen::Matrix3d T;
    T.row(0) << s, 0.0, -s * nx;
    T.row(1) << 0.0, s, -s * ny;
    T.row(2) << 0.0, 0.0, 1.0;

    return T;
}

Eigen::Matrix3d createT_inv(double nx, double ny, double s)
{
    Eigen::Matrix3d T_inv;
    double inv_s = 1.0 / s;

    T_inv.row(0) << inv_s, 0.0,   nx;
    T_inv.row(1) << 0.0,   inv_s, ny;
    T_inv.row(2) << 0.0,   0.0,   1.0;

    return T_inv;
}

void normalizePoints(std::vector<Eigen::Vector2d>& startPoints, std::vector<Eigen::Vector2d>& endPoints, Eigen::Matrix3d& T, Eigen::Matrix3d& Th)
{
    if (startPoints.size() != endPoints.size()) {
        cerr << "Source and destination point counts must match" << endl;
        return;
    }

    if (startPoints.size() < 4) {
        cerr << "At least four point correspondences are required" << endl;
        return;
    }

    double nx = 0.0, ny = 0.0, nu = 0.0, nv = 0.0;
    
    for (int i = 0; i < 4; i++) {
        nx += startPoints[i].x();
        ny += startPoints[i].y();
        nv += endPoints[i].x();
        nu += endPoints[i].y();
    }
    
    // compute the centroid of the points
    nx = nx / 4.0;
    ny = ny / 4.0;
    nv = nv / 4.0;
    nu = nu / 4.0;

    // compute the euclidean distance from the centroid to each point and sum them up
    double ds = 0.0;
    for (int i = 0; i < 4; i++){
        ds += sqrt(pow((startPoints[i].x() - nx), 2) + pow((startPoints[i].y() - ny), 2));
    }
    
    double de = 0.0;
    for (int i = 0; i < 4; i++){
        de += sqrt(pow((endPoints[i].x() - nv), 2) + pow((endPoints[i].y() - nu), 2));
    }
    
    // compute s 
    double sS = (ds > 0.0) ? (sqrt(2) / ds) : 1.0;
    double sE = (de > 0.0) ? (sqrt(2) / de) : 1.0;    

    T = createT(nx, ny, sS);
    Th = createT(nv, nu, sE);

    for (int i = 0; i < 4; i++){
        startPoints[i] = (T * startPoints[i].homogeneous()).hnormalized();
        endPoints[i] = (Th * endPoints[i].homogeneous()).hnormalized();
    }
}


Eigen::MatrixXd buildDLTMatrix(const std::vector<Eigen::Vector2d>& startPoints, const std::vector<Eigen::Vector2d>& endPoints)
{
    Eigen::MatrixXd A(8, 9);

    for (int i = 0; i < 4; i++){
        const double x = startPoints[i].x();
        const double y = startPoints[i].y();
        const double v = endPoints[i].x();
        const double u = endPoints[i].y();
        
        A.row(2 * i)     << -x, -y, -1.0, 0.0,  0.0,  0.0,  v * x, v * y, v;
        A.row(2 * i + 1) <<  0.0,  0.0,  0.0, -x, -y, -1.0, u * x, u * y, u;
    }
    
    return A;
}




// Builds the 8x9 matrix used for the DLT. Each point correspondence contributes with 2 equations for the A
Eigen::MatrixXd buildDLTMatrix(std::vector<Eigen::Vector2d>& startPoints,std::vector<Eigen::Vector2d>& endPoints)
{
    if (startPoints.size() != endPoints.size())
        cerr << "Source and destination point counts must match" << endl;

    if (startPoints.size() < 4)
        cerr << "At least four point correspondences are required" << endl;

    Eigen::MatrixXd A(8, 9); // Degree of freedom 8

    // Process of normalizing the points 
    double nx = 0.0, ny = 0.0, nu = 0.0, nv = 0.0;
    for (int i = 0; i < 4; i++) {
        const double x = startPoints[i].x();
        const double y = startPoints[i].y();
        const double v = endPoints[i].x();
        const double u = endPoints[i].y();
        // keep sum for each coordinate
        nx += x;
        ny += y;
        nu += u;
        nv += v;
    }
    // compute the centroid of the points
    nx = nx / 4.0;
    ny = ny / 4.0;
    nv = nv/ 4.0;
    nu = nu / 4.0;

    // compute the euclidean distance from the centroid to each point and sum them up
    double ds = 0.0;
    for (int i = 0; i < 4; i++){
        ds += sqrt(pow((startPoints[i].x() - nx), 2) + pow((startPoints[i].y() - ny), 2));
    }
    double de = 0.0;
    for (int i = 0; i < 4; i++){
        de += sqrt(pow((endPoints[i].x() - nv), 2) + pow((endPoints[i].y() - nu), 2));
    }
    // compute s
    double sS = sqrt(2) / ds;
    double sE = sqrt(2) / de;
    // create T and T' matrices
    Eigen::Matrix3d T;
    T.row(0) << sS, 0.0, -sS * nx;
    T.row(1) << 0.0, sS, -sS * ny;
    T.row(2) << 0.0, 0.0, 1.0;

    Eigen::Matrix3d Th;
    Th.row(0) << sS, 0.0, -sS * nx;
    Th.row(1) << 0.0, sS, -sS * ny;
    Th.row(2) << 0.0, 0.0, 1.0;

    Eigen::Matrix3d Tr;
    Tr.row(0) << 1/sE, 0.0, nv;
    Tr.row(1) << 0.0, 1/sE, nu;
    Tr.row(2) << 0.0, 0.0, 1.0;

    for (int i = 0; i < 4; i++){
        startPoints[i] = (T * startPoints[i].homogeneous()).hnormalized();
        endPoints[i] = (Th * endPoints[i].homogeneous()).hnormalized();
        const double x = startPoints[i].x();
        const double y = startPoints[i].y();
        const double v = endPoints[i].x();
        const double u = endPoints[i].y();
        A.row(2 * i) << -x, -y, -1.0, 0.0, 0.0, 0.0, v * x, v * y, v;
        A.row(2 * i + 1) << 0.0, 0.0, 0.0, -x, -y, -1.0, u * x, u * y, u;
    }
    return A;
}