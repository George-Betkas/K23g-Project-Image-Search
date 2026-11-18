#include "../include/RANSAC.h"
#include "../include/ImageVector.h"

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