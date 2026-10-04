#include <iostream>
#include <fstream>
#include <string>
#include <filesystem>
#include "ReadSplitData.h"
#include "StoreSplitData.h"

#define ERROR -1

using namespace std;


int main(int argc, char* argv[])
{

    string hpFile, mirFile, splitFile;

    for (int i=1; i<argc; i++)
    {
        

        string arg = argv[i];

        if (arg == "-hp" && i+1 < argc)
        {
            hpFile = argv[i+1];
            i++;
        }
        else if  (arg == "-mir" && i+1 < argc)
        {
            mirFile = argv[i+1];
            i++;
        }
        else if(arg == "-split" && i+1 < argc)
        {
            splitFile = argv[i+1];
            i++;
        }
        else
        {
            cout << "Unexpected argument in command line\n";
            return -1;
        }
    }

    if(ReadSplitData(splitFile) == ERROR)
    {
        return ERROR;
    }


    SplitStore store;
    store.Insert("i1", "1t");
    store.Insert("i2", "t2");

    cout<<store.GetSize()<<endl;
    cout<<store.GetSequence(0).GetName();
    cout<<store.GetSequence(0).GetSubset();
    
    cout<<"Seqs: "<<GetSplitSize()<<endl;

    return 0;
}