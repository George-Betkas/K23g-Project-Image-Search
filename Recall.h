#ifndef RECALL
#define RECALL
#include "ImageVector.h"
#include <string>
#include <vector>

using namespace std;

//Gets the results of the search, the ids relevant to the query and the k pos that we are going to inspect
double RecallK(const vector<SearchResult>& results, const vector<string>& imageIds, size_t k);

double MeanRecallK(const vector<vector<SearchResult>>& allResults, const vector<vector<string>>& imageIds, size_t k);

//Gets the query id as string and returns the relevant images
vector<string> getHPatchesImageIds(const string& queryImageId);


double APK(const vector<SearchResult>& results, const vector<string>& imageIds, size_t k);

double MeanAPK(const vector<vector<SearchResult>>& allResults, const vector<vector<string>>& imageIds, size_t k);

#endif