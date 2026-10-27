#ifndef READ_SPLIT
#define READ_SPLIT

    #include <string>
    #include <iostream>
    #include "StoreSplitData.h"

    //Reads sequence names and subsets from split file
    int ReadSplitData(std::string path);

    //Returns the number of loaded sequences
    int GetSplitSize(void);

    //Returns the sequence at given pos
    Sequence GetSplitSequence(int Pos);

    //Prints the number of sequences in the said subset
    void PrintSequences(string name);
    

#endif
