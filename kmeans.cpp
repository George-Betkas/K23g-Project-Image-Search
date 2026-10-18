#include "kmeans.h"

#include <random>

using namespace std;

double distance(const Desc& a, const Desc& b)
{

    //na valw flag gia size
    double sum = 0;

    for(int i=0; i< a.values.size(); i++)
    {
        double diff = a.values[i] - b.values[i];

        sum += diff * diff;
    }

    return sum;
}



vector<Desc> initiliazeKMeans(const vector<Desc>& Descs, int K, int seed)
{
    vector<Desc> centroids;

    mt19937 gen(seed);

    uniform_int_distribution<int> firstDist(0, Descs.size() -1);

    //εναν random apo 1-127
    int firstIndex = firstDist(gen);

    //ftiaxnei to prwto centroid me ton random
    centroids.push_back(Descs[firstIndex]);

    //vriskoume ta alla centroids 
    while(centroids.size() < K)
    {
        //128 dists
        vector<double> distances(Descs.size());

        //gia kathe centroid vriskw poso makria einai apo to pio kontino geitona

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
            //mpainei h apostash toy ap ton kontinotero centroid
            distances[i] = minDist;
        
        }
        //ta perierga ..
        //kanei ena total me tis apostaseis
        double total = 0;

        for(int i=0; i<distances.size(); i++)
        {
            total += distances[i];
        }

        //kanei weight random choice 
        //An 

        uniform_real_distribution<double> randomDist(0.0, total);
        double randomVal = randomDist(gen);
        //διαλεγει εναν random float eως το total και παιρνει τα intervals αναμεσα
        //στα distances. αν ειναι πιο κοντα σε καποιο interval τοτε εκει πεφτει το centroid
        //Οτι να ναι ειναι αλλα ..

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
    //βρισκουμε τα k centers
    vector<Desc> centroids = initiliazeKMeans(Descs, K, seed);

    //βαζουμε σε ολα -1 cluster
    vector<int> assignments(Descs.size(), -1);

    //an parameinei to true τοτε σημαινει οτι ειμαστε οκ
    bool changed = true;
    int iter = 0;

    while(changed)
    {
        changed = false;
        iter++;
        
        //προσπελαση καθε ποιντ
        for(int i=0; i<Descs.size(); i++)
        {
            //αρχικ τον cluster
            int bestCluster = 0;
            //αποσταση απο τον πρωτο k center
            double bestDist = distance(Descs[i], centroids[0]);

            //Κοιταω το dist απο ολα τα k centers
            //βρισκει το μικροτερο και μπαινει σαν cluster
            for(int j=0; j< centroids.size(); j++)
            {
                double dist = distance(Descs[i], centroids[j]);

                if(dist < bestDist)
                {
                    bestDist = dist;
                    bestCluster = j;                  
                }
            }
            //κανει assign τον cluster και changed true, αρα συνεχιζουμε
            if(assignments[i] != bestCluster)
            {
                assignments[i] = bestCluster;
                changed = true;
            }

        }

        //Για καθε k center

        for(int k =0; k< centroids.size(); k++)
        {
            //sum twn values arxikop
            vector<double> sum(centroids[k].values.size(), 0.0);
            int count = 0;


            //gia kathe Desc tou k cluster kanw sum twn cords
            for(int i=0; i<Descs.size(); i++)
            {
                if(assignments[i] == k)
                {
                    //gia ta dimensions
                    for(int c=0; c<Descs[i].values.size(); c++)
                    {
                        sum[c] += Descs[i].values[c];
                    }
                    
                    count++;
                }
            }

            //briskw to kmeans

            if(count>0)
            {
                for(int j=0; j<sum.size(); j++)
                {
                    centroids[k].values[j] = sum[j] /count;
                
                }
            }
        }
    }

    return { centroids, assignments, iter};
}