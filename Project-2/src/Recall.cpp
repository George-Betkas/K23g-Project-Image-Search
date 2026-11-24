#include "../include/Recall.h"
#include <algorithm>
#include <unordered_set>

using namespace std;

double RecallK(const vector<SearchResult>& results, const vector<string>& imageIds, size_t k)
{
    //If there are no relevant image ids then we return 0.0, as we cannot divide with zero
    if(imageIds.empty())
    {
        return 0.0;
    }

    //We check in case there are less than k results back from the search.
    size_t pendingResults = min(k, results.size());

    //We chose an unordered set so that we cannot count the same id twice
    unordered_set<string> foundImages;

    //Checks all the k positions
    for(size_t i =0; i<pendingResults; i++)
    {
        //We check if the id belongs to the relevant images ids
        for(const string& id : imageIds)
        {
            //If the current image id belongs to the image id we add it to the unordered set
            if(results[i].image_id == id)
            {
                foundImages.insert(id);
                break;
            }
        }
    }
    //We divide the relevant ids found in the k position. We cast it into a double to get the float value
    return static_cast<double>(foundImages.size()) / imageIds.size();
}

//
double MeanRecallK(const vector<vector<SearchResult>>& allResults, const vector<vector<string>>& imageIds, size_t k)
{

    //We cannot compute the Recall if there are no queries or the results and the relevant images do not have an equal size
    if(allResults.empty() || allResults.size() != imageIds.size())
    {
        return 0.0;
    }

    double recallSum = 0.0;

    //for every query we have, we compute the Recall@k and add it's result to the sum
    for(size_t i=0; i<allResults.size(); i++)
    {
        recallSum += RecallK(allResults[i], imageIds[i], k);
    }

    return recallSum / allResults.size();

}



vector<string> getHPatchesImageIds(const string& queryImageId)
{
    //Creates a vector with the ids. At the end it should have all 5
    //of the relevant image ids
    vector<string> imageIds;

    //It looks for the "/" in the image name. If it doesn't have the
    //expected format then it returns an empty vector
    size_t slashPos = queryImageId.find("/");

    if(slashPos == string::npos)
    {
        return imageIds;
    }

    //Gets the sequence name, meaning the section of the image name before the "/"
    string seqName = queryImageId.substr(0, slashPos);

    //Gets the rest of the images from 2-6
    for(int i = 2; i<=6; i++)
    {
        imageIds.push_back(seqName + "/" + to_string(i));
    }

    //Returns the vector of the relevant images
    return imageIds;

}


//Calculates the average precision at k for a single query
double APK(const vector<SearchResult>& results, const vector<string>& imageIds, size_t k)
{
    //When there are no relevant pictures we cannot proceed with the division
    if(imageIds.empty())
    {
        return 0.0;
    }

    //We go through k results at most, or as many as the results are, in case of being less than k
    size_t pendingResults = min(k, results.size());
    //Number of images found at current rank
    size_t found = 0;
    //Sum of values at ranks with relevant images
    double sum = 0;

    for(size_t i = 0; i < pendingResults; i++)
    {
        //We check whether the current result is relevant to the query
        for(const string& id : imageIds)
        {
            if(results[i].image_id == id)
            {
                found++;
                
                //Adds precision at this rank only for relevant results
                sum += static_cast<double>(found) / (i+1);
    
                break;
            }
        }
    }

    
    return sum / imageIds.size();
}

//Calculates the average precision at k for all queries
double MeanAPK(const vector<vector<SearchResult>>& allResults, const vector<vector<string>>& imageIds, size_t k)
{

    //Every query must have a result lit and an image list or else we cannot proceed with the div
    if(allResults.empty() || allResults.size() != imageIds.size())
    {
        return 0.0;
    }

    double sum = 0;

    //Gets AP@K for each query
    for(size_t i = 0; i< allResults.size(); i++)
    {
        sum += APK(allResults[i], imageIds[i], k);
    }

    return sum / allResults.size();
}

//helper func
static bool comesFirst(const Candidate& a, const Candidate& b)
{
    if (a.inliers == b.inliers)
    {
        return a.medianErr < b.medianErr;
    }

    return a.inliers > b.inliers;
}

void rerankCandidates(std::vector<Candidate>& candidates,std::vector<SearchResult>& results)
{
    std::stable_sort(candidates.begin(), candidates.end(), comesFirst);
    results.clear();

    for (size_t j = 0; j < candidates.size(); j++)
    {
        results.push_back(candidates[j].result);
    }
}