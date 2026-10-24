#include "IVFFlat.h"
#include "kmeans.h"
#include <algorithm>
#include <cmath>


using namespace std;

IVFFlatSearch::IVFFlatSearch(int clusters, int probes, int rseed)
{
    kClusters = clusters;
    nProbe = probes;
    seed = rseed;
}

void IVFFlatSearch::buildIndex(const vector<Image>& images)
{
    //Do not build an index for an empty database
    if(images.empty())
    {
        return;
    }
    
    //Converts image vectors to the format used by kmeans
    vector<Desc> imgVectors;

    for(int i=0; i<images.size(); i++)
    {
        Desc point;
        point.values = images[i].getImageVector();
        imgVectors.push_back(point);
    }

    //Cluster the database image vectors
    KResult result = runKMeans(imgVectors, kClusters, seed);

    centroids = result.centroids;
    invertedLists.clear();
    invertedLists.resize(centroids.size());

    //Adds each image index to its assigned inverted list
    for(int i=0; i<result.assignments.size(); i++)
    {
        int cluster = result.assignments[i];
        invertedLists[cluster].push_back(i);
    }
}

//Computes the Euclidean distance of two image vectors
double vectorDistance(const vector<double>& a, const vector<double>& b)
{
    double sum =0;

    for(int i=0; i<a.size(); i++)
    {
        double diff = a[i] - b[i];
        sum += diff * diff;
    }

    return sqrt(sum);
}

vector<SearchResult> IVFFlatSearch::search(const vector<double>& query, const vector<Image>& images) const
{
    vector<SearchResult> results;

    //Returns no results if the index is not ready
    if(centroids.empty() || nProbe <= 0)
    {
        return results;
    }

    Desc qPoint;
    qPoint.values = query;

    //Compute the image distance to every cluster center
    vector<double> centroidDist(centroids.size());

    for(int c=0; c<centroids.size(); c++)
    {
        centroidDist[c] = distance(qPoint, centroids[c]);
    }

    //Keep track of selected clusters
    vector<bool> searched(centroids.size(), false);

    int clusterToSearch = nProbe;

    if(clusterToSearch > centroids.size())
    {
        clusterToSearch = centroids.size();
    }

    //Select the nearest clusters to search
    for(int p=0; p<clusterToSearch; p++)
    {
        int closestCluster = -1;

        for(int c=0; c<centroids.size(); c++)
        {
            if(searched[c])
            {
                continue;
            }

            if(closestCluster == -1 || centroidDist[c] < centroidDist[closestCluster])
            {
                closestCluster = c;
            }
        }

        searched[closestCluster] = true;

        //Compare the query with the images in given cluster
        for(int j=0; j<invertedLists[closestCluster].size(); j++)
        {
            int imgIndex = invertedLists[closestCluster][j];

            double dist = vectorDistance(query, images[imgIndex].getImageVector());


            string imageId = images[imgIndex].getImageId();

            results.push_back({imageId, dist});
        }
    }

    //Sort the selected images by distance
    for(int i=0; i<results.size();i++)
    {
        for(int j=i+1; j<results.size(); j++)
        {
            if(results[i].distance > results[j].distance)
            {
                SearchResult temp = results[i];
                results[i] = results[j];
                results[j] = temp;
            }
        }
    }

    //Keep only the top 10 results
    if(results.size() > 10)
    {
        results.resize(10);
    }

    return results;

}