#include "../include/RANSAC.h"
#include <numeric>    
#include <cmath>      
#include <limits>     
#include <algorithm>

using namespace std;

// find matches of points between two images based on their descriptors
bool RANSAC::findmatches(const Image& img1, const Image& img2, double rho) {
    // clear matches and reset counter for new pair of images
    matches.clear();
    matches_count = 0;
    // get image data
    const auto& img1data = img1.getImageData();
    const auto& img2data = img2.getImageData();

    // keep size of image data from each image
    const size_t n1 = img1data.size();
    const size_t n2 = img2data.size();

    // if we dont have at least one point in the first and 2 in the second return
    if (n1 == 0 || n2 < 2){
        return false;
    }
    // we use a dynamic 2d matrix with row major property
    using RowMatrixXd = Eigen::Matrix<double, Eigen::Dynamic, Eigen::Dynamic, Eigen::RowMajor>;
    // make one for the first and another for the second image
    RowMatrixXd A(n1, 128), B(n2, 128);
    // save to the matrices each descriptor at each row of the matrix
    for (size_t i = 0; i < n1; i++){
        A.row(i) = Eigen::Map<const Eigen::RowVectorXd>(img1data[i].descriptors.data(), 128);
    }
    for (size_t i = 0; i < n2; i++){
        B.row(i) = Eigen::Map<const Eigen::RowVectorXd>(img2data[i].descriptors.data(), 128);
    }
    // keep in column vectors the squared euclidean norm for each descriptor in each row of the matrix images
    const Eigen::VectorXd a2 = A.rowwise().squaredNorm();
    const Eigen::VectorXd b2 = B.rowwise().squaredNorm();

    // Compute all dot products (a_i . b_j) via matrix multiplication
    const RowMatrixXd dot = A * B.transpose();

    // criterion of Lowe now needs the squared rho, because we avoid the square root version
    const double rho2 = rho * rho;
    for (size_t i = 0; i < n1; ++i) {
        double min1 = std::numeric_limits<double>::max();
        double min2 = std::numeric_limits<double>::max();
        size_t best_j = n2;

        const double av2 = a2(i);
        // compute the dot product
        const double* dotRow = dot.row(i).data();

        for (size_t j = 0; j < n2; ++j) {
            const double bv2 = b2(j);
            // using formula for faster computations: ||a_i - b_j||^2 = ||a_i||^2 + ||b_j||^2 - 2 * (a_i . b_j)
            const double d = max(0.0, av2 + bv2 - 2.0 * dotRow[j]); // avoid negative value if descriptors are identical and result might not be exactly zero
            if (d < min1) {
                min2 = min1;
                min1 = d;
                best_j = j;
            } else if (d < min2) {
                min2 = d;
            }
        }

        // Lowe's ratio test in squared form
        if (best_j < n2 && min1 < rho2 * min2){
            matches.push_back(make_pair(img1data[i].coords, img2data[best_j].coords));
        }
    }
    matches_count = matches.size();
    // return successfully if we have found matches else false
    return matches_count != 0;
}

// Getter that returns the total number of matches
size_t RANSAC::getMatchCount() const 
{ 
    return matches_count;
}

bool RANSAC::findSampling(mt19937& gen, vector<Eigen::Vector2d>& startPoints, vector<Eigen::Vector2d>& endPoints) const
{
    //We clear the point vectors in case of repeated use
    startPoints.clear();
    endPoints.clear();

    //We need at least 4 matches for a sample
    if(matches.size() < 4)
    {
        return false;
    }

    uniform_int_distribution<size_t> pick(0, matches.size() - 1);
    size_t selected[4];

    for (int i = 0; i < 4; i++) {
        size_t index;

        // Draw again if this match was already selected.
        do {
            index = pick(gen);
        } while (find(selected, selected + i, index) != selected + i);

        selected[i] = index;
        startPoints.push_back(matches[index].first);
        endPoints.push_back(matches[index].second);
    }
    
    return true;
}


double RANSAC::reprojectionError(const Eigen::Matrix3d& H, const Eigen::Vector2d& startPoint, const Eigen::Vector2d& endPoint) const
{
    //Tolerance for the projection
    const double eProj = 1e-12;

    //Converts the point to homogeneous coords (a,b,1)
    Eigen::Vector3d p = startPoint.homogeneous(); 

    //We apply H to get the homogeneous point (a,b,c)
    Eigen::Vector3d proj = H* p; 

    //We compute the minimum acceptable c
    double limit = eProj * H.row(2).norm() * p.norm();

    //We reject invalid projections, Nan or inf, before dividing with c
    if(!proj.allFinite() || abs(proj.z()) <= limit)
        return -1.0; // Our own return value 

    //We convert the projection point to image coords (a/c, b/c)
    Eigen::Vector2d predicted = proj.hnormalized();

    //Same check 
    if(!predicted.allFinite())
        return -1.0;

    //We return the euclidean distance from the prediction to
    //the real matched point coords
    return(endPoint - predicted).norm();
}

bool RANSAC::isSampleDegenerate(const std::vector<Eigen::Vector2d>& points) const
{
    //The threshold for points that are almost collinear, from theory
    const double eCol = 1e-4;

    //The sample has to contain exactly 4 points
    if(points.size() != 4)
    {
        return true;
    }

    // We check all possible combinations
    for(int i=0; i<4; i++)
    {
        for(int j=i+1; j<4; j++)
        {
            //Vector from points a to b
            Eigen::Vector2d ab = points[j]  - points[i];


            // Check for repeated points
            if (ab.squaredNorm() == 0.0)
                return true;    


            for (int k = j + 1; k < 4; k++) {
                //We make the triangle with point c
                Eigen::Vector2d ac = points[k] - points[i];
                Eigen::Vector2d bc = points[k] - points[j];

                //We compute the cross product 
                double cross = ab.x() * ac.y() - ab.y() * ac.x();

                //We get the squared length of the longest side of the triangle
                double L2 = max({ab.squaredNorm(),ac.squaredNorm(),bc.squaredNorm()});

                //we reject the sample if the triplet is almost collinear.
                if (abs(cross) / L2 < eCol)
                {
                    return true;
                }
            }
        }
    }

    //We passed the check for all triplets
    return false;
}


int RANSAC::adaptiveLimit(int mostInliers, double p, int limit) const
{
    // if we have no inliers yet we keep the Tmax limit
    if (mostInliers == 0)
        return limit;

    //We calculate the ratio of inliers to matches
    double w = static_cast<double>(mostInliers) / matches.size();

    //We calculate the probability of all sampled matches are inliers
    double cleanSampleProb = pow(w, 4);
    // check boundary values
    if (cleanSampleProb == 1.0){
        return 0;
    }
    // prevent division by zero
    else if(cleanSampleProb == 0.0){
        return limit; 
    }
    //We get the most number of trials required for a successfull p probability
    double newLimit = ceil(log1p(-p) / log1p(-cleanSampleProb));

    //In case the new limit is higher than the default one or its infinity, we reject it
    if (!isfinite(newLimit) || limit < newLimit)
        return limit;

    //Returns the new limit, casts it to int due to ceil() giving a double
    return static_cast<int>(newLimit);
}


// compute the median of the errors
double RANSAC::computeMedian(std::vector<double>& errors) const
{
    if (errors.empty()) {
        return std::numeric_limits<double>::max();
    }

    std::sort(errors.begin(), errors.end());

    const size_t n = errors.size();
    if (n % 2 == 1) {
        return errors[n / 2];
    }
    return 0.5 * (errors[n / 2 - 1] + errors[n / 2]);
}

// find the best model by comparing the validation, inliers count and median error if necessary
BestModel RANSAC::selectBest(const BestModel& b, const BestModel& c) const{
    if (!c.valid){
        return b;
    }
    if (!b.valid){
        return c;
    }

    if (c.inlierCount > b.inlierCount){
        return c;
    }
    if (c.inlierCount == b.inlierCount && c.medianError < b.medianError) {
        return c;
    }
    return b;
}

// recompute homography using all the inliers and recompute projection errors and find the final values of our newly improved homography
bool RANSAC::refitHomography(const vector<size_t>& inlierIndices, double tau, Eigen::Matrix3d& H, int& Inliers, double&MedianError){
    // check for valid size
    if (inlierIndices.size() < 4){
        return false;
    }
    // Collect all inlier point correspondences
    vector<Eigen::Vector2d> refitStart;
    vector<Eigen::Vector2d> refitEnd;
    // alllocate size for the vectors
    refitStart.reserve(inlierIndices.size());
    refitEnd.reserve(inlierIndices.size());

    for (auto i = inlierIndices.begin(); i != inlierIndices.end(); i++){
        refitStart.push_back(matches[*i].first);
        refitEnd.push_back(matches[*i].second);
    }

    // Compute the refined homography using all inliers
    Eigen::Matrix3d H_refit;
    // check if computation was successful
    if (!dlt.computeHomography(refitStart, refitEnd, H_refit)){
        return false;
    }
    // Re-evaluate all matches under the refined homography
    int finalInliers = 0;
    vector<double> finalErrors;
    finalErrors.reserve(matches.size());
    for (size_t i = 0; i < matches.size(); i++){
        double err = reprojectionError(H_refit, matches[i].first, matches[i].second);
        if (err != -1 && err < tau) {
            ++finalInliers; // compute final inliers
            finalErrors.push_back(err);
        }
    }
    // check for valid number of inliers
    if (finalInliers < 4){
        return false;
    }
    // store final results in the appropriate variables
    H = H_refit;
    Inliers = finalInliers;
    MedianError = computeMedian(finalErrors);
    return true;
}

// compare the two images using the ransac algorithm
 bool RANSAC::compareImages(Image& img1, Image& img2, double rho, double tau, int Tmax, double p, bool adaptive, 
                            std::mt19937& gen, Eigen::Matrix3d& H, int& inLiers, double& MedianError)
{
    // initialize output values
    H.setIdentity();
    inLiers = 0;
    MedianError = -1.0;
    // find matches with the criterion of Lowe as well
    if (!findmatches(img1, img2, rho)){
        return false;
    }
    if (getMatchCount() < 4){
        return false;
    }
    BestModel best;
    int limit = Tmax;
    vector<Eigen::Vector2d> sampleStart;
    vector<Eigen::Vector2d> sampleEnd;
    for (int i = 1; i <= Tmax; i ++){
        if (adaptive && i > limit){
            break;
        }
        // if sampling failed exit
        if (!findSampling(gen, sampleStart, sampleEnd))
        {
            break;
        }
        //check degeneracy in both images
        if (isSampleDegenerate(sampleStart) || isSampleDegenerate(sampleEnd)) {
            continue;
        }
        Eigen::Matrix3d H_cand;
        // compute the homography using DLT
        if (!dlt.computeHomography(sampleStart, sampleEnd, H_cand)){
            continue;
        }
        vector<size_t> currentInliers;
        vector<double> currentErrors;
        // reserve space for the vectors
        currentInliers.reserve(matches.size());
        currentErrors.reserve(matches.size());
        for (size_t j = 0; j < matches.size(); j++){
            double err = reprojectionError(H_cand, matches[j].first, matches[j].second);
            // store the current valid inliers as well as errors
            if (err != -1 && err < tau){
                currentInliers.push_back(j);
                currentErrors.push_back(err);
            }
        }
        if (currentInliers.empty()) {
            continue; // No match agreed with H
        }
        // recompute adaptive limit when inlier count increases
        int countOldInliers = best.inlierCount;
        // compute the Median and create the candidate model
        double currentMedian = computeMedian(currentErrors);
        BestModel candidate = {true, H_cand, currentInliers, static_cast<int>(currentInliers.size()), currentMedian};
        // get best model
        best = selectBest(best, candidate);
        if (adaptive && best.inlierCount > countOldInliers) {
            limit = adaptiveLimit(static_cast<int>(best.inlierCount), p, limit);
        }
    }
    // fail if no valid homography was found or the inliers were less than 4
    if (!best.valid || best.inlierCount < 4){
            return false;
    }
    // Refit homography using all inliers of the best model
    return refitHomography(best.inliers, tau, H, inLiers, MedianError);
}