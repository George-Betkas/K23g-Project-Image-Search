#include "../include/RANSAC.h"


#include <algorithm>  
#include <numeric>    
#include <cmath>      
#include <limits>     


using namespace std;

// find matches of points between two images based on their descriptors
void RANSAC::findmatches(const Image& img1, const Image& img2, double rho) {
    const auto img1data= img1.getImageData();
    const auto img2data= img2.getImageData();
    for (auto i = img1data.begin(); i != img1data.end(); i++) {
        // initialize with infinity the minimum distances
        double min1  = std::numeric_limits<double>::max();
        double min2 =  std::numeric_limits<double>::max();

        auto best_j = img2data.end();
        const auto& desc1 = i->descriptors;
        for (auto j = img2data.begin(); j != img2data.end(); j++) {
            const auto& desc2 = j->descriptors;
            // compute euclidean distance between descriptors
            double distance = euclidean_distance(desc1, desc2);
            if (distance < min1){
                min2 = min1;
                min1 = distance;
                best_j = j; //keep coordinate of best match 
            } 
            else if (distance < min2){
                min2 = distance;
            }
        }
        // successful finish and Lowe criterion
        if (best_j != img2data.end() && min1 < rho * min2) {
            // If the ratio of the closest distance to the second closest distance is below a certain threshold,
            // consider this a valid match and add it to the list of matches.
            matches.push_back(std::make_pair(i->coords, best_j->coords));
        }
    }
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

    //We create an index for each match and we shuffle them
    vector<int> indices(matches.size());
    iota(indices.begin(), indices.end(), 0);
    shuffle(indices.begin(), indices.end(), gen);

    //We keep the first 4 matches
    for(int i=0; i<4; i++)
    {
        int index = indices[i];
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

    //We convert the projection point to image coords (a/b, b/c)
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

    //We get the most number of trials required for a successfull p probability
    double newLimit = ceil(log1p(-p) / log1p(-cleanSampleProb));

    //In case the new limit is higher than the default one, we reject it
    if (limit < newLimit)
        return limit;

    //Returns the new limit, casts it to int due to ceil() giving a double
    return static_cast<int>(newLimit);
}