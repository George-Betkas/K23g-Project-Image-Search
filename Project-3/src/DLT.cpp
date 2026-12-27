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

bool DLT::normalizePoints(const vector<Eigen::Vector2d>& startPoints, const vector<Eigen::Vector2d>& endPoints,
                                vector<Eigen::Vector2d>& normStart, vector<Eigen::Vector2d>& normEnd)
{
    // get the size of the vector of points and do the necessary checks
    const size_t m = startPoints.size();
    if (m < 4) {
        cerr << "At least four point correspondences are required" << endl;
        return false;
    }
    if (m != endPoints.size()) {
        cerr << "Source and destination point counts must match" << endl;
        return false;
    }

    double nx = 0.0, ny = 0.0, nu = 0.0, nv = 0.0;
    for (size_t i = 0; i < m; i++) {
        nx += startPoints[i].x();
        ny += startPoints[i].y();
        nu += endPoints[i].x();
        nv += endPoints[i].y();
    }
    
    // compute the centroid of the points
    const double dm = static_cast<double>(m);
    nx = nx / dm;
    ny = ny / dm;
    nv = nv / dm;
    nu = nu / dm;

    // compute the euclidean distance from the centroid to each point and sum them up
    double ds = 0.0;
    for (size_t i = 0; i < m; i++){
        double dx = startPoints[i].x() - nx;
        double dy = startPoints[i].y() - ny;
        ds += sqrt(dx * dx + dy * dy);
    }
    ds /= dm;
    double de = 0.0;
    for (size_t i = 0; i < m; i++){
        double dx = endPoints[i].x() - nu;
        double dy = endPoints[i].y() - nv;
        de += sqrt(dx * dx + dy * dy);
    }
    de /= dm;
    // check if d values are valid and not close to zero
    const double e = 1e-12;
    if (ds <= e || de <= e){
        return false;
    }
    // compute s 
    double sS = sqrt(2) / ds;
    double sE = sqrt(2) / de;

    // create the transformation matrices
    T = createT(nx, ny, sS);
    Th = createT(nu, nv, sE);
    normStart.resize(m); 
    normEnd.resize(m);
    // store normalized point values in the appropriate vectors
    for (size_t i = 0; i < m; i++){
        normStart[i] = (T * startPoints[i].homogeneous()).hnormalized();
        normEnd[i] = (Th * endPoints[i].homogeneous()).hnormalized();
    }
    return true;
}

// build dlt matrix using the normalized points
Eigen::MatrixXd DLT::buildDLTMatrix(const vector<Eigen::Vector2d>& normStart, const vector<Eigen::Vector2d>& normEnd)
{
    const size_t m = normStart.size();
    Eigen::MatrixXd A(2*m, 9);

    for (size_t i = 0; i < m; i++){
        const double x = normStart[i].x();
        const double y = normStart[i].y();
        const double v = normEnd[i].x();
        const double u = normEnd[i].y();
        
        A.row(2 * i)     << -x, -y, -1.0, 0.0,  0.0,  0.0,  v * x, v * y, v;
        A.row(2 * i + 1) <<  0.0,  0.0,  0.0, -x, -y, -1.0, u * x, u * y, u;
    }
    
    return A;
}

// compute the homography by combining DLT and SVD functions
bool DLT::computeHomography(const vector<Eigen::Vector2d>& startPoints, const vector<Eigen::Vector2d>& endPoints, Eigen::Matrix3d& H)
{
    vector<Eigen::Vector2d> normStart, normEnd;
    // Normalize the points and check if everything went good
    if (!normalizePoints(startPoints, endPoints, normStart, normEnd)){
        return false;
    }

    // Build the DLT matrix based on the normalized points
    Eigen::MatrixXd A = buildDLTMatrix(normStart, normEnd);

    // Compute the null space of A using SVD
    Eigen::VectorXd h;
    if (!svd.computeNullSpace(A, h)){
        return false;
    }
    // make it 3x3 matrix
    H.row(0) << h(0), h(1), h(2);
    H.row(1) << h(3), h(4), h(5);
    H.row(2) << h(6), h(7), h(8);

    // reject non invertible matrix(determinant close to 0) or matrix with Nan or infinity elements inside it
    if (!H.allFinite()) {
        return false;
    }

    // denormalize the matrix using the provided transformation matrices
    H = Th.inverse() * H * T;

    // check if H is still valid
    if (!H.allFinite()){
        return false;
    }

   // check finiteness and scale-invariant invertibility (sigma3 / sigma1 > 1e-12)
    if (!svd.isInvertible(H)) {
        return false;
    }

    return true;
}