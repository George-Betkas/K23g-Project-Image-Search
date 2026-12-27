#include "../include/IVFFlat.h"
#include <algorithm>
#include <random>


using namespace std;

IVFFlatSearch::IVFFlatSearch(int clusters, int probes, int rseed)
{
    kClusters = clusters; //IVF clusters to create
    nProbe = probes; //Number of nearby clusters to search for every query
    seed = rseed; //Seed for the initialization of kmeans
}

void IVFFlatSearch::buildIndex(const vector<Image>& images)
{
    //Do not build an index for an empty database
    if(images.empty())
    {
        return;
    }
    
    //Converts image vectors to the format used by kmeans
    vector<vector<double>> imgVectors;

    for(size_t i=0; i<images.size(); i++)
    {
        vector<double> point = images[i].getImageVector();
        imgVectors.push_back(point);
    }
    
    //Creates and shuffles the database indexes to select a random sample
    vector<size_t> randVectors(imgVectors.size());

    for(size_t i =0; i< randVectors.size(); i++)
    {
        randVectors[i] = i;
    }

    mt19937 generator(seed);
    shuffle(randVectors.begin(), randVectors.end(), generator);

    //As per recommendations the sample contains ~sqrt(n) image vectors
    size_t sampleSize = static_cast<size_t>(ceil(sqrt(static_cast<double>(imgVectors.size()))));

    //Copies the selected image vectors into the k-means sample
    vector<vector<double>> sample;
    
    for(size_t i = 0; i<sampleSize; i ++)
    {
        sample.push_back(imgVectors[randVectors[i]]);
    }

    //Finds the IVF centroids only on the random sample
    KResult result = runKMeans(sample, kClusters, seed);
    centroids = result.centroids;

    //Creates one inverted list for every centroid
    invertedLists.clear();
    invertedLists.resize(centroids.size());

    //Assigns every database image to the nearest centroid
    //Every database image is used 
    for(size_t i=0; i<imgVectors.size(); i++)
    {
        int closestCluster = 0;
        double minDist = distance(imgVectors[i], centroids[0]);

        //Compares the image with the remaining centroids and finds the nearest
        for(size_t j = 0; j< centroids.size(); j++)
        {
            double currDist = distance(imgVectors[i], centroids[j]);

            if(currDist < minDist)
            {
                minDist = currDist;
                closestCluster = j;
            }
        }
        //Stores the database image index in the nearest centroid list
        invertedLists[closestCluster].push_back(i);
    }
}

vector<SearchResult> IVFFlatSearch::search(const vector<double>& query, const vector<Image>& images, size_t C) const
{
    vector<SearchResult> results;

    //Returns no results if the index is not ready
    if(centroids.empty() || nProbe <= 0)
    {
        return results;
    }

    //We convert the query to Desc so we can use distance()
    vector<double> qPoint = query;
    
    //Compute the image distance to every cluster center
    vector<pair<double, size_t>> centroidDist(centroids.size());

    for(size_t c=0; c<centroids.size(); c++)
    {
        //The query is not already stored in a cluster, so we compare it with every
        //centroid to decide which lists to go to
        centroidDist[c] = {distance(qPoint, centroids[c]), c};
    }
    sort(centroidDist.begin(), centroidDist.end()); // use the default sort to sort by distance
    //Keep track of selected clusters
    vector<bool> searched(centroids.size(), false);

    //We start with the nProbe amount of clusters
    size_t clusterToSearch = min(static_cast<size_t>(nProbe), centroids.size()); //We cannot search more clusters than we have

    //Select the nearest clusters to search
    // we allocate for the candidates then find n probe nearest clusters with the help of our double vector of pairs
    for(size_t c=0; c<clusterToSearch; c++)
    {
        size_t closerCluster = centroidDist[c].second;
        // we compare the query with every image in the selected cluster and store the results
        for(size_t i=0; i<invertedLists[closerCluster].size(); i++)
        {
            size_t imgIndex = invertedLists[closerCluster][i];
            double dist = distance(qPoint, vector<double>{images[imgIndex].getImageVector()});
            results.push_back({images[imgIndex].getImageId(), dist});
        }
    }
    // Sort the entries based on distance and keep only the top 10 closest images
    size_t limit = min(results.size(), C);
    // use partial sort for sorting only the top 10 closest images
    partial_sort(results.begin(), results.begin() + limit, results.end());
    // keep only the top 10 closest images and discard the rest
    results.resize(limit);

    return results;

}