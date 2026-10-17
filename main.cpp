#include <iostream>
#include <fstream>
#include <string>
#include <filesystem>
#include "ReadSplitData.h"
#include "StoreSplitData.h"
#include "ReadHPatchesData.h"
#include <cstring>

#define ERROR -1

using namespace std;


int main(int argc, char* argv[])
{
    string hpFile, mirFile, splitFile, given_set, outputFile;

    int vocab = 0, S = 500, D = 0, seed = 0;

    for (int i=1; i<argc; i++)
    {
        if (i + 1 > argc){
            cout << "Missing argument for " << argv[i] << endl;
            return -1;
        }

        string arg = argv[i];

        if (arg == "-hp"){
            hpFile = argv[++i];
        }
        else if  (arg == "-mir"){
            mirFile = argv[++i];
        }
        else if(arg == "-split"){
            splitFile = argv[++i];
        }
        else if(arg == "-vocab"){
            vocab = atoi(argv[++i]);
        }
        else if(arg == "-S"){
            S = atoi(argv[++i]);
        }
        else if(arg == "-D"){
            D = atoi(argv[++i]);
        }
        else if(arg == "-set"){
            given_set = argv[++i];
        }
        else if(arg == "-o"){
            outputFile = argv[++i];
        }
        else if(arg == "-seed"){
            seed = atoi(argv[++i]);
        }
        else {
            cout << "Unexpected argument in command line: " << arg << "\n";
            return ERROR;
        }
    }

    ofstream output(outputFile);
    if (!output.is_open()) {
        cerr << "Failed to open output file: " << outputFile << endl;
        return ERROR;
    }

    if (ReadSplitData(splitFile) == ERROR)
    {
        return ERROR;
    }
    GetHPImages(hpFile);
    //Test the sequences
    // cout<<"Seqs: "<<GetSplitSize()<<endl;
    // PrintSequences("train");
    // PrintSequences("validation");
    // PrintSequences("test");


    return 0;
}