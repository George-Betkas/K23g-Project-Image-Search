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



double APK(const vector<SearchResult>& results, const vector<string>& imageIds, size_t k)
{
    if(imageIds.empty())
    {
        return 0.0;
    }

    size_t pendingResults = min(k, results.size());
    size_t found = 0;
    double sum = 0;

    for(size_t i = 0; i < pendingResults; i++)
    {
        for(const string& id : imageIds)
        {
            if(results[i].image_id == id)
            {
                found++;
    
                sum += static_cast<double>(found) / (i+1);
    
                break;
            }
        }
    }

    return sum / imageIds.size();
}


double MeanAPK(const vector<vector<SearchResult>>& allResults, const vector<vector<string>>& imageIds, size_t k)
{
    if(allResults.empty() || allResults.size() != imageIds.size())
    {
        return 0.0;
    }

    double sum = 0;

    for(size_t i = 0; i< allResults.size(); i++)
    {
        sum += APK(allResults[i], imageIds[i], k);
    }

    return sum / allResults.size();


}