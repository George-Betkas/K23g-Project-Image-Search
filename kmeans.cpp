#include "kmeans.h"

#include <random>

using namespace std;

double distance(const Desc& a, const Desc& b)
{
    double sum = 0;

    for(size_t i=0; i< a.values.size(); i++)
    {
        double diff = a.values[i] - b.values[i];

        sum += diff * diff;
    }

    return sum;
}



vector<Desc> initialiazeKMeans(const vector<Desc>& Descs, int K, int seed)
{
    vector<Desc> centroids;

    mt19937 gen(seed);

    uniform_int_distribution<int> firstDist(0, Descs.size() -1);

    int firstIndex = firstDist(gen);

    centroids.push_back(Descs[firstIndex]);

    while(centroids.size() < K)
    {
        vector<double> distances(Descs.size());

        for(int i=0; i<Descs.size(); i++)

        {
            double minDist = distance(Descs[i],centroids[0]);

            for(int j=0; j<centroids.size(); j++)
            {
                double dist = distance(Descs[i], centroids[j]);

                if(dist<minDist)
                {
                    minDist = dist;
                }
            }
            distances[i] = minDist;
        
        }

        //For the next centroid we use the squared distance from the nearest existing centroid.
        //The higher the distance, provides highest probability of being chosen as the next centroid.
        double total = 0;

        for(int i=0; i<distances.size(); i++)
        {
            total += distances[i];
        }


        uniform_real_distribution<double> randomDist(0.0, total);
        double randomVal = randomDist(gen);
        double acc = 0;

        for(int i=0; i<Descs.size(); i++)
        {
            acc += distances[i];
            if(randomVal<= acc)
            {
                centroids.push_back(Descs[i]);
                break;
            }
        }

    }

    return centroids;
}


KResult runKMeans(const vector<Desc>& Descs, int K, int seed)
{
    vector<Desc> centroids = initialiazeKMeans(Descs, K, seed);

    vector<int> assignments(Descs.size(), -1);

    bool changed = true;
    int iter = 0;

    while(changed)
    {
        changed = false;
        iter++;
        
    
        for(int i=0; i<Descs.size(); i++)
        {
            int bestCluster = 0;
            double bestDist = distance(Descs[i], centroids[0]);

            for(int j=0; j< centroids.size(); j++)
            {
                double dist = distance(Descs[i], centroids[j]);

                if(dist < bestDist)
                {
                    bestDist = dist;
                    bestCluster = j;                  
                }
            }
            
            if(assignments[i] != bestCluster)
            {
                assignments[i] = bestCluster;
                changed = true;
            }

        }


        for(int k =0; k< centroids.size(); k++)
        {
            
            vector<double> sum(centroids[k].values.size(), 0.0);
            int count = 0;


            for(int i=0; i<Descs.size(); i++)
            {
                if(assignments[i] == k)
                {
                    
                    for(int c=0; c<Descs[i].values.size(); c++)
                    {
                        sum[c] += Descs[i].values[c];
                    }
                    
                    count++;
                }
            }


            if(count>0)
            {
                for(int j=0; j<sum.size(); j++)
                {
                    centroids[k].values[j] = sum[j] /count;
                
                }
            }
        }
    }

    return {centroids, assignments, iter};
}