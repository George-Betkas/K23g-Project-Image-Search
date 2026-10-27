#include <iostream>
#include "../include/ReadSplitData.h"
#include "../include/StoreSplitData.h"

#include <fstream>


#define ERROR -1

using namespace std;

//Stores the sequences loaded from the split file
static SplitStore MySplitData;

int ReadSplitData(string path)
{   
    //Open the split file
    ifstream file (path);
    if(file.is_open())
    {
        string seq,sub;

        //Read each sequence and its subset
        while(file >> seq >> sub)
        {
            MySplitData.Insert(seq,sub);
        }
    }
    else
    {
        cout << "Could not open file "<< path << endl;
        return ERROR;
    }
    cout << "Read all files successfully (Probably)\n";
    file.close();
    return 0;
}


int GetSplitSize(void)
{
    //Return the number of stored sequences
    return MySplitData.GetSize();
}

Sequence GetSplitSequence(int Pos)
{
    //Return the sequence at a given position
    return MySplitData.GetSequence(Pos);
}

void PrintSequences(string name)
{
    //Count sequences in a given subset
    int count=0;

    for (int i=0; i<MySplitData.GetSize(); i++)
    {
        Sequence seq = MySplitData.GetSequence(i);

        if(seq.GetSubset() == name)
        {
            
            count++;
        }

    }

    cout<< name << ": " << count << endl;
}

