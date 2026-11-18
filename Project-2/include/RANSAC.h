#include <vector>
#include <Eigen/Dense>


class RANSAC {
private:
    vector<std::pair<Eigen::Vector2d, Eigen::Vector2d>> matches; // Store matched points
public:
    /// constructor
    RANSAC();
    // find matches of points between two images based on their descriptors
    void findmatches(const Image& img1, const Image& img2, double rho);
    // implement next
    void findSampling();
    void compareImages();
};