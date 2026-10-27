#include "../include/kmeans.h"

#include <random>

using namespace std;

//Gets the squared Euclidean distance of two vectors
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


//Selects the first centroid randomly and chooses the next ones based on weighted probability
vector<Desc> initialiazeKMeans(const vector<Desc>& Descs, int K, int seed)
{
    vector<Desc> centroids;

    mt19937 gen(seed);

    //Selects the first centroid randomly
    uniform_int_distribution<int> firstDist(0, Descs.size() -1);
    int firstIndex = firstDist(gen);
    centroids.push_back(Descs[firstIndex]);

    //Adds the remaining centroids using weighted random choices
    while(centroids.size() < static_cast<size_t>(K))
    {
        vector<double> distances(Descs.size());

        //Find each desc distance to nearest centroid
        for(size_t i=0; i<Descs.size(); i++)
        {
            double minDist = distance(Descs[i],centroids[0]);

            for(size_t j=0; j<centroids.size(); j++)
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

        for(size_t i=0; i<distances.size(); i++)
        {
            total += distances[i];
        }


        uniform_real_distribution<double> randomDist(0.0, total);
        double randomVal = randomDist(gen);
        double acc = 0;

        for(size_t i=0; i<Descs.size(); i++)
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

    //Repeat assignment and centroid updates until assignments stop changing
    while(changed)
    {
        changed = false;
        iter++;
        
        //Assign each descriptor to nearest centoid
        for(size_t i=0; i<Descs.size(); i++)
        {
            int bestCluster = 0;
            double bestDist = distance(Descs[i], centroids[0]);

            for(size_t j=0; j< centroids.size(); j++)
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

        //Update each centroid to the mean of assigned descriptors
        for(size_t k =0; k< centroids.size(); k++)
        {
            
            vector<double> sum(centroids[k].values.size(), 0.0);
            int count = 0;


            for(size_t i=0; i<Descs.size(); i++)
            {
                if(assignments[i] == static_cast<int>(k))
                {
                    
                    for(size_t c=0; c<Descs[i].values.size(); c++)
                    {
                        sum[c] += Descs[i].values[c];
                    }
                    
                    count++;
                }
            }

            //Keep the centroid unchanged if its cluster is empty
            if(count>0)
            {
                for(size_t j=0; j<sum.size(); j++)
                {
                    centroids[k].values[j] = sum[j] /count;
                
                }
            }
        }
    }

    return {centroids, assignments, iter};
}