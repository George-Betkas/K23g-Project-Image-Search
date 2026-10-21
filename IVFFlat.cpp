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

void IVFFlatSearch::buildIndex(const vector<ImgVectorRecord>& images)
{
    if(images.empty())
    {
        return;
    }
    
    
    vector<Desc> imgVectors;

    for(int i=0; i<images.size(); i++)
    {
        Desc point;
        point.values = images[i].histogram;
        imgVectors.push_back(point);
    }

    KResult result = runKMeans(imgVectors, kClusters, seed);

    centroids = result.centroids;
    invertedLists.clear();
    invertedLists.resize(centroids.size());

    for(int i=0; i<result.assignments.size(); i++)
    {
        int cluster = result.assignments[i];
        invertedLists[cluster].push_back(i);
    }
}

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

vector<SearchResult> IVFFlatSearch::search(const vector<double>& query, const vector<ImgVectorRecord>& images) const
{
    vector<SearchResult> results;

    if(centroids.empty() || nProbe <= 0)
    {
        return results;
    }

    Desc qPoint;
    qPoint.values = query;

    vector<double> centroidDist(centroids.size());

    for(int c=0; c<centroids.size(); c++)
    {
        centroidDist[c] = distance(qPoint, centroids[c]);
    }

    vector<bool> searched(centroids.size(), false);

    int clusterToSearch = nProbe;

    if(clusterToSearch > centroids.size())
    {
        clusterToSearch = centroids.size();
    }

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

        for(int j=0; j<invertedLists[closestCluster].size(); j++)
        {
            int imgIndex = invertedLists[closestCluster][j];

            double dist = vectorDistance(query, images[imgIndex].histogram);


            string imageId;

            if(images[imgIndex].dataset == "HPatches")
            {
                imageId = images[imgIndex].sequence + "/" + to_string(images[imgIndex].imgId);

            }
            else
            {
                imageId = images[imgIndex].sequence;
            }

            results.push_back({imageId, dist});
        }
    }

    // sort(results.begin(), results.end());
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


    if(results.size() > 10)
    {
        results.resize(10);
    }

    return results;

}