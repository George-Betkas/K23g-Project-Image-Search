#ifndef RECALL
#define RECALL
#include "ImageVector.h"
#include "RANSAC.h"


struct Candidate {
    SearchResult result;
    BestModel best;
};


//Gets the results of the search, the ids relevant to the query and the k pos that we are going to inspect
double RecallK(const std::vector<SearchResult>& results, const std::vector<std::string>& imageIds, size_t k);

double MeanRecallK(const std::vector<std::vector<SearchResult>>& allResults, const std::vector<std::vector<std::string>>& imageIds, size_t k);

//Gets the query id as string and returns the relevant images
std::vector<std::string> getHPatchesImageIds(const std::string& queryImageId);


double APK(const std::vector<SearchResult>& results, const std::vector<std::string>& imageIds, size_t k);

double MeanAPK(const std::vector<std::vector<SearchResult>>& allResults, const std::vector<std::vector<std::string>>& imageIds, size_t k);


void rerankCandidates(std::vector<Candidate>& candidates,std::vector<SearchResult>& results);

double computeCornerError(const Eigen::Matrix3d H, const Eigen::Matrix3d& Hgt, int width, int height);


#endif