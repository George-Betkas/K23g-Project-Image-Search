#include "../include/RANSAC.h"
#include <numeric>    
#include <cmath>      
#include <limits>     
#include <algorithm>

using namespace std;

bool RANSAC::findmatches(const Image& img1, const Image& img2, double rho) {
    matches.clear();
    match_indices.clear();
    matches_count = 0;
    const auto& img1data = img1.getImageData();
    const auto& img2data = img2.getImageData();
    const size_t n1 = img1data.size();
    const size_t n2 = img2data.size();

    if (n1 == 0 || n2 < 2) {
        return false;
    }
    
    //Uses a fixed column size since we know SIFT descriptors have 128 dimensions
    using DescMatrix = Eigen::Matrix<double, Eigen::Dynamic, 128, Eigen::RowMajor>;
    using RowMatrixXd = Eigen::Matrix<double, Eigen::Dynamic, Eigen::Dynamic, Eigen::RowMajor>;

    //Stores the descriptors of each image as rows for the matrix
    DescMatrix A(n1, 128), B(n2, 128);

    //Maps the descriptor data with fixed-size vectors
    for (size_t i = 0; i < n1; ++i) {
        A.row(i) = Eigen::Map<const Eigen::Matrix<double, 1, 128>>(img1data[i].descriptors.data());
    }
    for (size_t i = 0; i < n2; ++i) {
        B.row(i) = Eigen::Map<const Eigen::Matrix<double, 1, 128>>(img2data[i].descriptors.data());
    }

    //We precompute the squared norms to use it multiple distances
    const Eigen::VectorXd a2 = A.rowwise().squaredNorm();
    const Eigen::VectorXd b2 = B.rowwise().squaredNorm();
    //We access the norms directly with pointer
    const double* b2Ptr = b2.data(); 
    const double rho2 = rho * rho;

    //We transpose B only once and we use the default colmnMajor
    const Eigen::Matrix<double, 128, Eigen::Dynamic> Bt = B.transpose();

    //We will process 128 descriptors at a time in a block to reduce memory usage
    constexpr size_t BLOCK = 128;
    //We use a reusable matrix instead of storing all n1*n2 products
    RowMatrixXd dotBlock(min(BLOCK, n1), n2);

    //Processes first image in 128 sized blocks
    for (size_t i0 = 0; i0 < n1; i0 += BLOCK) {
        const size_t rows = min(BLOCK, n1 - i0);
        //We multiply the current block with the entire transposed B
        //We use noalias to avoid any temporary matrix
        dotBlock.topRows(rows).noalias() = A.middleRows(i0, rows) * Bt;

        //We examine every descriptor of the block
        for (size_t r = 0; r < rows; ++r) {
            const size_t i = i0 + r;
            double min1 = std::numeric_limits<double>::max();
            double min2 = std::numeric_limits<double>::max();
            size_t best_j = n2;

            const double av2 = a2(i); 
            //We get the row of dot products in the current block
            const double* dotRow = dotBlock.row(r).data();

            //Compares the descriptor with every descriptor of image b
            for (size_t j = 0; j < n2; ++j) {

                //Computes squared distances with precomputed norms to save time
                const double d = max(0.0, av2 + b2Ptr[j] - 2.0 * dotRow[j]);
                if (d < min1) {
                    min2 = min1;
                    min1 = d;
                    best_j = j;
                } else if (d < min2) {
                    min2 = d;
                }
            }

            if (best_j < n2 && min1 < rho2 * min2) {
                //Constructs the match directly
                matches.emplace_back(img1data[i].coords, img2data[best_j].coords);
                match_indices.emplace_back(static_cast<int>(i), static_cast<int>(best_j));
            }
        }
    }

    matches_count = matches.size();
    return matches_count != 0;
}

// Getter that returns the total number of matches
size_t RANSAC::getMatchCount() const 
{ 
    return matches_count;
}

// Getter that returns the matched keypoint index pairs
const vector<pair<int, int>>& RANSAC::getMatchIndices() const
{
    return match_indices;
}

// Computes how many externally supplied matches have reprojection error < tau under H
int RANSAC::countMatchesUnderH(const Image& img1, const Image& img2, const vector<pair<int, int>>& indexPairs,
                            const Eigen::Matrix3d& H, double tau) const
{
    // check validity of H and indexPairs
    if (!H.allFinite() || indexPairs.empty()){
        return 0;
    }
    // get data from images and compute limits for reprojection error
    const auto& d1 = img1.getImageData();
    const auto& d2 = img2.getImageData();
    const double h2Limit = 1e-12 * H.row(2).norm();
    const double tau2 = tau * tau;

    int count = 0;
    // iterate over indexpairs and compute reprojection error for each pair of matches
    for (const auto& [qi, ti] : indexPairs){
        // check if indices are valid
        if (qi < 0 || ti < 0 || static_cast<size_t>(qi) >= d1.size() || static_cast<size_t>(ti) >= d2.size()){
            continue;
        }
        const double x = d1[qi].coords.x();
        const double y = d1[qi].coords.y();
        const double pNorm = sqrt(x * x + y * y + 1.0);
        double err = reprojectionError(H, d1[qi].coords, d2[ti].coords, h2Limit, pNorm, tau2);
        // check if error is valid and within threshold
        if (err >= 0.0 && err < tau){
            ++count; // increase counter
        }
    }
    return count;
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

double RANSAC::reprojectionError(const Eigen::Matrix3d& H, const Eigen::Vector2d& startPoint, const Eigen::Vector2d& endPoint, double h2Limit, double pNorm, double tau2) const
{
    const double x = startPoint.x();
    const double y = startPoint.y();
    
    //Calculates the 3rd homogeneous coordinate first
    const double pz = H(2, 0) * x + H(2, 1) * y + H(2, 2);
    //We se precomputed norms to check whether the denominator is close to zero
    if (!isfinite(pz) || abs(pz) <= h2Limit * pNorm) {
        return -1.0;
    }

    const double invZ = 1.0 / pz;
    //Calculates the projected coordinates directly without conversions to homogeneous
    const double px = (H(0, 0) * x + H(0, 1) * y + H(0, 2)) * invZ;
    const double py = (H(1, 0) * x + H(1, 1) * y + H(1, 2)) * invZ;

    //Rejects invalid projections
    if (!isfinite(px) || !isfinite(py)) {
        return -1.0;
    }

    //Calculates the squared distance from the projected point and the actual point
    const double dx = endPoint.x() - px;
    const double dy = endPoint.y() - py;
    const double err2 = dx * dx + dy * dy;

    //Reject outliers using squared distance to avoid sqrt calculations
    if (err2 >= tau2) {
        return -1.0;
    }

    //We end up calculating the error only for inliers 
    return sqrt(err2);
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
    const double eProj = 1e-12;
    const double h2Limit = eProj * H_refit.row(2).norm();
    const double tau2 = tau * tau;

    int finalInliers = 0;
    vector<double> finalErrors;
    finalErrors.reserve(matches.size());

    for (size_t i = 0; i < matches.size(); i++) {
        const double x = matches[i].first.x();
        const double y = matches[i].first.y();
        const double pNorm = sqrt(x * x + y * y + 1.0);

        double err = reprojectionError(H_refit, matches[i].first, matches[i].second, h2Limit, pNorm, tau2);
        if (err >= 0.0 && err < tau) {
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

bool RANSAC::compareImages(Image& img1, Image& img2, double rho, double tau, int Tmax, double p, bool adaptive, std::mt19937& gen, 
                        Eigen::Matrix3d& H, int& inLiers, double& MedianError)
{
    // Initialize output values
    H.setIdentity();
    inLiers = 0;
    MedianError = -1.0;

    // Find matches with Lowe's ratio test
    if (!findmatches(img1, img2, rho)) {
        return false;
    }
    return estimateHomography(tau, Tmax, p, adaptive, gen, H, inLiers, MedianError);
}

// compare externally supplied (query_idx, target_idx) matches using the same ransac algorithm
bool RANSAC::compareMatches(const Image& img1, const Image& img2, const vector<pair<int, int>>& indexPairs,
                double tau, int Tmax, double p, bool adaptive, std::mt19937& gen, Eigen::Matrix3d& H, int& inLiers, double& MedianError)
{
    H.setIdentity();
    inLiers = 0;
    MedianError = -1.0;
    matches.clear();
    match_indices.clear();
    matches_count = 0;

    const auto& d1 = img1.getImageData();
    const auto& d2 = img2.getImageData();
    matches.reserve(indexPairs.size());
    match_indices.reserve(indexPairs.size());

    for (const auto& [qi, ti] : indexPairs) {
        if (qi < 0 || ti < 0 || static_cast<size_t>(qi) >= d1.size() || static_cast<size_t>(ti) >= d2.size()) {
            return false;
        }
        // save matches and their indices for later use in RANSAC
        matches.emplace_back(d1[qi].coords, d2[ti].coords);
        match_indices.emplace_back(qi, ti);
    }

    matches_count = matches.size();
    return estimateHomography(tau, Tmax, p, adaptive, gen, H, inLiers, MedianError);
}

bool RANSAC::estimateHomography(double tau, int Tmax, double p, bool adaptive, std::mt19937& gen, Eigen::Matrix3d& H, int& inLiers, double& MedianError)
{
    H.setIdentity();
    inLiers = 0;
    MedianError = -1.0;

    if (getMatchCount() < 4) {
        return false;
    }

    BestModel best = {false, Eigen::Matrix3d::Identity(), {}, 0, -1.0};
    int limit = Tmax;

    //Reserves memory for the samples required by DLT
    vector<Eigen::Vector2d> sampleStart;
    vector<Eigen::Vector2d> sampleEnd;
    sampleStart.reserve(4);
    sampleEnd.reserve(4);

    const size_t M = matches.size();
    vector<double> pNorms(M);
    
    //Precomputes the norms of all source points. They remain unchanged
    for (size_t j = 0; j < M; ++j) {
        const double x = matches[j].first.x();
        const double y = matches[j].first.y();
        pNorms[j] = sqrt(x * x + y * y + 1.0);
    }

    // Hoist buffers outside the loop to avoid heap alloc/free on every trial
    vector<size_t> currentInliers;
    vector<double> currentErrors;
    currentInliers.reserve(M);
    currentErrors.reserve(M);

    //Precomputes constraints to remain unchanges for every trial
    const double eProj = 1e-12;
    const double tau2 = tau * tau;

    for (int i = 1; i <= Tmax; i++) {

        if (adaptive && i > limit) {
            break;
        }
        if (!findSampling(gen, sampleStart, sampleEnd)) {
            break;
        }
        if (isSampleDegenerate(sampleStart) || isSampleDegenerate(sampleEnd)) {
            continue;
        }

        Eigen::Matrix3d H_cand;
        if (!dlt.computeHomography(sampleStart, sampleEnd, H_cand)) {
            continue;
        }

        //Calculates the tolerance once per trial
        const double h2Limit = eProj * H_cand.row(2).norm();
        currentInliers.clear();
        currentErrors.clear();
        
        //A candidate must have at least four inliers
        const size_t minNeeded = max(static_cast<size_t>(4), static_cast<size_t>(best.inlierCount));

        for (size_t j = 0; j < M; j++) {

            // Early exit if remaining matches cannot reach at least max(4, best.inlierCount)
            if (currentInliers.size() + (M - j) < minNeeded) {
                break;
            }

            //Evaluates every match with the precomputed norms and the squared threshold
            double err = reprojectionError(H_cand, matches[j].first, matches[j].second, h2Limit, pNorms[j], tau2);
            if (err >= 0.0 && err < tau) {
                currentInliers.push_back(j);
                currentErrors.push_back(err);
            }
        }

        const int currCount = static_cast<int>(currentInliers.size());
        // Skip median sorting and BestModel copying if this trial cannot tie or beat best
        if (currCount < 4 || currCount < best.inlierCount) {
            continue;
        }

        int countOldInliers = best.inlierCount;
        double currentMedian = computeMedian(currentErrors);
        BestModel candidate = {true, H_cand, currentInliers, currCount, currentMedian};
        best = selectBest(best, candidate);

        if (adaptive && best.inlierCount > countOldInliers) {
            limit = adaptiveLimit(best.inlierCount, p, limit);
        }
    }

    if (!best.valid || best.inlierCount < 4) {
        return false;
    }

    // Refit homography using all inliers of the best model
    return refitHomography(best.inliers, tau, H, inLiers, MedianError);
}