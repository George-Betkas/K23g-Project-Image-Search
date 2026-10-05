#include <iostream>
#include "ReadSplitData.h"
#include "StoreSplitData.h"

#include <fstream>


#define ERROR -1

using namespace std;

static SplitStore MySplitData;


int ReadSplitData(string path)
{
    ifstream file (path);
    if(file.is_open())
    {
        string seq,sub;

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
    return MySplitData.GetSize();
}

Sequence GetSplitSequence(int Pos)
{
    return MySplitData.GetSequence(Pos);
}

void PrintSequences(string name)
{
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

