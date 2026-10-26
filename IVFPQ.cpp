#include "IVFPQ.h"
#include "kmeans.h"
#include <algorithm>
#include <cmath>
#include <iostream>
#include <random>

using namespace std;

//Stores IVF and PQ parameters
IVFPQSearch::IVFPQSearch(int clusters, int probes, int rseed, int codebits, int MsubVectors)
{
    kClusters = clusters; //IVF clusters
    nProbe = probes; //Number of nearby clusters to search for every query
    seed = rseed; //Seed for the initialization of kmeans
    nbits = codebits; //Each PQ subspace has 2^nbits codewords
    M = MsubVectors; //Subvectors to encode each residual
}

//Builds the IVF lists and the PQ codebooks for the database
//As described in the slides, IVFPQ first assigns vectors to IVF centers and
//then encodes each residual using codebooks learned from its subvectors
void IVFPQSearch::buildIndex(const vector<Image>& images)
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

    //Gets the dimension of the image vectors and the number of PQ codewords
    size_t vDimension = imgVectors[0].values.size();
    int cbSize = 1 << nbits;
    
    //We must divide the vector dimension by M so all subvectors have equal length
    if(M <=0 || vDimension % M !=0)
    {
        cerr << "Invalid M for image vector dimension" << endl;
        return;
    }
    
    //Each subvector codebook needs enough vectors for its centers
    if(static_cast<size_t>(cbSize) > imgVectors.size())
    {
        cerr<< "CB centers are too many for the available images" << endl;
        return;
    }
    size_t subDimension = vDimension / M;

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
    //Stores the ivf assignment for every database image
    //We use it to calculate the image residuals
    vector<int> assignments(imgVectors.size());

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
        //We keep the image's cluster 
        assignments[i] = closestCluster;
        //Stores the database image index in the nearest centroid list
        invertedLists[closestCluster].push_back(i);
    }


    //Computes the residual of every image (ImageVector - IVF centroid)
    vector<Desc> residuals(imgVectors.size());

    for(size_t imageId =0; imageId < imgVectors.size(); imageId++)
    {
        int clusterId = assignments[imageId];

        const Desc& ImageVector = imgVectors[imageId];
        const Desc& centroid = centroids[clusterId];

        for(size_t i=0; i<ImageVector.values.size(); i++)
        {
            residuals[imageId].values.push_back(ImageVector.values[i] - centroid.values[i]);
        }

    }

    //Each subvector pos gets a PQ codebook
    pqCodebooks.resize(M);
    //For every image, we store one codeword index for each of its subvectors
    imgCodes.assign(residuals.size(), vector<int>(M));

    for(size_t i=0; i<static_cast<size_t>(M); i++)
    {
        //Contains the current subvector from every imag residual        
        vector<Desc> sVectors;
        //Finds the first dimension belongin to this subvector pos
        size_t firstDimension = i * subDimension;

        for(size_t imgId = 0; imgId<residuals.size(); imgId++)
        {
            Desc sVector;

            //We extract this subvector from every residual
            for(size_t d = firstDimension; d<firstDimension+subDimension; d++)
            {
                sVector.values.push_back(residuals[imgId].values[d]);
            }

            //Adds it to the training data for this codebook
            sVectors.push_back(sVector);
        }

        //As per the lecture materials, we move on by clustering the subvectors to form the codecbook
        KResult codebookRes = runKMeans(sVectors, cbSize, seed);
        //saves the centers of the codebook
        pqCodebooks[i] =codebookRes.centroids;

        //We also save the nearest image code Id for each image subvector
        for(size_t j = 0; j<residuals.size(); j++)
        {
            imgCodes[j][i] = codebookRes.assignments[j];
        }
    }


}


//Searches for the nearest IVF lists and ranks their images with the PQ distance
//The query residual is compared with the PQ codewords through a lookup table and then
//the stored codeword distances are summed
vector<SearchResult> IVFPQSearch::search(const vector<double>& query, const vector<Image>& images) const
{
    //This vector will hold the candidate image IDs and distances
    vector<SearchResult> results;

    //Returns no results if the index is not ready
    if(centroids.empty() || nProbe <= 0)
    {
        return results;
    }
    //The dimension must split evenly
    if(M<=0 || query.size() % M != 0)
    {
        return results;
    }

    int cbSize = 1 << nbits;
    size_t subDimension = query.size() / M;

    //We convert the query to Desc so it can be compared with the ivf centers
    Desc qPoint;
    qPoint.values = query;

    //Compute the image distance to every cluster center
    vector<double> centroidDist(centroids.size());

    for(size_t c=0; c<centroids.size(); c++)
    {
        centroidDist[c] = distance(qPoint, centroids[c]);
    }

    //Keep track of selected clusters
    vector<bool> searched(centroids.size(), false);

    size_t clusterToSearch = static_cast<size_t>(nProbe);

    if(clusterToSearch > centroids.size())
    {
        clusterToSearch = centroids.size();
    }

    //Select the nearest clusters to search
    for(size_t p=0; p<clusterToSearch; p++)
    {
        int closestCluster = -1;

        for(size_t c=0; c<centroids.size(); c++)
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

        //We express the query relative to the selected ivf center
        Desc residualQuery;

        //Query residual = query -center
        for(size_t i =0; i<query.size(); i++)
        {
            residualQuery.values.push_back(query[i] - centroids[closestCluster].values[i]);
        }


        //Stores the distances from every query subvector to every codeword
        //The rows are subvector pos and columns are codewords
        vector<vector<double>> lookupTable(M, vector<double>(cbSize, 0.0));

        //We fill the table for each M subvector pos
        for(size_t subIndex=0; subIndex < static_cast<size_t>(M); subIndex++)
        {
            //We find the first dimension
            size_t firstDimension = subIndex* subDimension;

            //We compare this subvector with all the codewords in the codebook
            for(int j =0; j<cbSize; j++)
            {
                double sum = 0.0;
                //Computes the euclidean distance within this subspace
                for(size_t offset = 0; offset< subDimension; offset++)
                {
                    double diff = residualQuery.values[firstDimension + offset] - pqCodebooks[subIndex][j].values[offset];

                    sum += diff*diff;
                }
                //We save the value so it can be reused for all candidates
                lookupTable[subIndex][j] = sum;
            }
        }

        for(size_t j = 0; j<invertedLists[closestCluster].size(); j++)
        {
            //We get the original database index from the inverted list
            int imgIndex = invertedLists[closestCluster][j];
            double sqrDist = 0.0;

            //Adds the table entry selected by each image PQ code
            for(size_t subIndex=0; subIndex < static_cast<size_t>(M); subIndex++)
            {
                //Finds the codeword used to encode this subvector
                int codewordId = imgCodes[imgIndex][subIndex];
                //Adds the distance 
                sqrDist += lookupTable[subIndex][codewordId];
            }   

            //Converts the squared distance to true Euclidean and saves it with the image id
            double dist = sqrt(sqrDist);
            results.push_back({images[imgIndex].getImageId(), dist});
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