#ifndef READ_SPLIT
#define READ_SPLIT

    #include <string>
    #include <iostream>
    #include "StoreSplitData.h"


    int ReadSplitData(std::string path);

    int GetSplitSize(void);
    Sequence GetSplitSequence(int Pos);

    void PrintSequences(string name);
    

#endif
