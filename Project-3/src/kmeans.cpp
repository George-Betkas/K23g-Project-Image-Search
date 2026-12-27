#include "../include/kmeans.h"

#include <random>
#include <algorithm>
#include <iostream>
#include <limits>
#include <fstream>

using namespace std;

//Gets the squared Euclidean distance of two vectors
//We chose to access the existing elements directly so there
//no vector copies. This reduces assignment time vastly
double distance(const vector<double>& a, const vector<double>& b)
{
    const double* aValues = a.data();
    const double* bValues = b.data();

    double sum = 0;

    for(size_t i=0; i< a.size(); i++)
    {
        double diff = aValues[i] - bValues[i];

        sum += diff * diff;
    }

    return sum;
}


//Selects the first centroid randomly and chooses the next ones based on weighted probability
vector<vector<double>> initialiazeKMeans(const vector<vector<double>>& Descs, int K, int seed)
{
    //Stores selected initial centers
    vector<vector<double>> centroids;

    mt19937 gen(seed);

    //Selects the first centroid randomly
    uniform_int_distribution<int> firstDist(0, Descs.size() -1);
    int firstIndex = firstDist(gen);
    centroids.push_back(Descs[firstIndex]);
    
    //Stores the nearest center's sqr distance. We start with max
    //value so the first distance replaces it
    vector<double> distances(Descs.size(), numeric_limits<double>::max());

    //Adds the remaining centroids using weighted random choices
    while(centroids.size() < static_cast<size_t>(K))
    {
        //Sum of the weights used to sample the next center
        double total = 0.0;

        //Find each desc distance to nearest centroid
        for(size_t i=0; i<Descs.size(); i++)
        {
            //back returns the most recent center
            double dist = distance(Descs[i], centroids.back());

            //Replaces the min if the new center is closer
            if(dist < distances[i])
            {
                distances[i] = dist;
            }
            
            //Sums the new weights during the same pass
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

KResult runKMeans(const vector<vector<double>>& Descs, int K, int seed)
{

    //All descriptors share the same number of coords
    const size_t dim = Descs[0].size();

    //Chooses the starting centers with k-means++
    vector<vector<double>> centroids = initialiazeKMeans(Descs, K, seed);

    vector<int> assignments(Descs.size(), -1);

    //We save one sum per coord and per cluster
    //We allocate this buffer once and reuse it in every iteration
    vector<vector<double>> sums(centroids.size(), vector<double>(Descs[0].size(), 0.0));
    
    //Stores how many descriptors are assigned to cluster X
    vector<size_t> counts(centroids.size(), 0);

    bool changed = true;
    int iter = 0;

    //Max iterations allowed to limit training time
    const int maxIter = 30;

    //Repeat assignment and centroid updates until assignments stop changing
    while(changed && iter < maxIter)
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

        //Resets the sum 
        for(size_t k=0; k < centroids.size(); k++)
        {
            //Removes sums from the previous iteration
            fill(sums[k].begin(), sums[k].end(), 0.0);
            counts[k] = 0;
        }


        //Update each centroid to the mean of assigned descriptors
        //We visit every descriptor once and add it to the cluster's sums
        //This way we avoid scanning all the descriptors again and again
        for(size_t i=0; i<Descs.size(); i++)
        {
            //Gets the cluster from the assignment step
            int cluster = assignments[i];
                
            for(size_t c=0; c<dim; c++)
            {
                //Adds each coord to the cluster sum
                sums[cluster][c] += Descs[i][c];
            }
            
            counts[cluster]++;
            
        }

        //Keep the centroid unchanged if its cluster is empty
        for(size_t k = 0; k < centroids.size(); k++)
        {
            //Empty clusters keep their previous center
            if(counts[k]>0)
            {
                for(size_t j=0; j<dim; j++)
                {
                    centroids[k][j] = sums[k][j] /counts[k];
                
                }
            }
        }
    }

    return {centroids, assignments, iter};
}

// Save centroids to file format
void SaveCentroids(const string& filename, const vector<vector<double>>& centroids)
{
    ofstream outFile(filename);
    if (!outFile.is_open()){
        return;
    } 
    outFile << centroids.size() << "\n";
    for (size_t i = 0; i < centroids.size(); i++)
    {
        const auto& vals = centroids[i];
        // for every centroid print size and values per line
        outFile << vals.size();
        for (size_t j = 0;j < vals.size();j++)
        {
            outFile << " " << vals[j];
        }
        outFile << "\n"; //change line
    }
}

// Read centroids from file
bool LoadCentroids(const string& filename, vector<vector<double>>& centroids)
{
    ifstream inFile(filename);
    if (!inFile.is_open()){
        return false;
    }
    size_t count = 0;
    // if you couldnt read count then return false
    if (!(inFile >> count)){ 
        return false;
    }
    // reserve space for centroids
    centroids.clear();
    centroids.reserve(count);

    // for every centroid resize it count times as per the descriptors size
    for (size_t i = 0; i < count; i++)
    {
        // check the size of each centroid and resize desc as per the descriptors size
        size_t dim = 0;
        if (!(inFile >> dim)){ 
            return false;
        }
        vector<double> desc;
        desc.resize(dim);
        // load into the file each descriptors values
        for (size_t j = 0; j < dim; j++)
        {
            inFile >> desc[j];
        }
        centroids.push_back(desc); // store the descriptor in our vector of centroids
    }
    return true;
}