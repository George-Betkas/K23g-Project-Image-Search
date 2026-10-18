#include "ImageVector.h"

vector<double> CreateImageVector(const vector<Desc>& imgDesc, const vector<Desc>& centroids)
{
    //ena histogram gia kathe cluster
    vector<double> histogram(centroids.size(), 0.0);


    if(imgDesc.empty() || centroids.empty())
    {
        return histogram;
    }

    //Παει σε ολα τα descriptors kai κοιταει τα υπολοιπα κεντρα για την αποσταση απο το κοντινοτερο
    for(int i = 0; i<imgDesc.size(); i++)
    {
        int closest = 0;
        const Desc descriptor = imgDesc[i];

        for(int c=1; c<centroids.size(); c++)
        {
            if(distance(descriptor,centroids[c])<distance(descriptor, centroids[closest]))
            {
                closest = c;

            }
        }

        histogram[closest]++;


    }

    double totalDesc = static_cast<double>(imgDesc.size());

    for(int i=0; i< histogram.size(); i++)
    {
        histogram[i] /= totalDesc;
    }

    return histogram;

    
}