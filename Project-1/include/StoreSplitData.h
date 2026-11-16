#ifndef STORE_SPLIT
#define STORE_SPLIT
#include <string>
#include <vector>


//Represents a sequence and its subset
class Sequence{
    public:
        Sequence(std::string name, std::string subset);
        std::string GetName(void);
        std::string GetSubset(void);

    private:
        std::string Name; //Sequence dir name
        std::string Subset;  //Train, validation or test subset
};


//stores all sequences from the split file
class SplitStore{
    public:
        void Insert(std::string name, std::string subset);
        int GetSize(void);
        Sequence GetSequence(int Pos);
        
    private:
        std::vector<Sequence> AllSequences;
};

#endif