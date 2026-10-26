#include "IVFFlat.h"
#include "kmeans.h"
#include <algorithm>
#include <cmath>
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
    vector<Desc> imgVectors;

    for(size_t i=0; i<images.size(); i++)
    {
        Desc point;
        point.values = images[i].getImageVector();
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
    vector<Desc> sample;
    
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

//Computes the Euclidean distance of two image vectors
double vectorDistance(const vector<double>& a, const vector<double>& b)
{
    double sum =0;

    for(size_t i=0; i<a.size(); i++)
    {
        double diff = a[i] - b[i]; //difference between the vectors at dimension i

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

    //We convert the query to Desc so we can use distance()
    Desc qPoint;
    qPoint.values = query;

    //Compute the image distance to every cluster center
    vector<double> centroidDist(centroids.size());

    for(size_t c=0; c<centroids.size(); c++)
    {
        //The query is not already stored in a cluster, so we compare it with every
        //centroid to decide which lists to go to
        centroidDist[c] = distance(qPoint, centroids[c]);
    }

    //Keep track of selected clusters
    vector<bool> searched(centroids.size(), false);

    //We start with the nProbe amount of clusters
    size_t clusterToSearch = static_cast<size_t>(nProbe);

    //We cannot search more clusters than we have
    if(clusterToSearch > centroids.size())
    {
        clusterToSearch = centroids.size();
    }

    //Select the nearest clusters to search
    for(size_t p=0; p<clusterToSearch; p++)
    {
        int closestCluster = -1; //Default value as to "No cluster has been selected"

        for(size_t c=0; c<centroids.size(); c++)
        {   
            //We skip searched clusters
            if(searched[c])
            {
               continue;
            }

            //We keep the nearest cluster that has not been selected yet
            if(closestCluster == -1 || centroidDist[c] < centroidDist[closestCluster])
            {
                closestCluster = c;
            }
        }

        //We flag it so we cannot select it again
        searched[closestCluster] = true;

        //Compare the query with the images in given cluster
        for(size_t j=0; j<invertedLists[closestCluster].size(); j++)
        {
            //Gets a database image index in this cluster
            int imgIndex = invertedLists[closestCluster][j];

            //We compare the query with the image vector
            double dist = vectorDistance(query, images[imgIndex].getImageVector());

            //Saves the image id and it's exact distance
            string imageId = images[imgIndex].getImageId();
            results.push_back({imageId, dist});
        }
    }

    //Sort the selected images by distance
    for(size_t i=0; i<results.size();i++)
    {
        for(size_t j=i+1; j<results.size(); j++)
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