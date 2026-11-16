#include "../include/StoreSplitData.h"
#include <iostream>

using namespace std;

Sequence::Sequence(string name, string subset)
{
    //Save the sequence name and subset
    Name = name;
    Subset = subset;
}

string Sequence::GetName(void)
{
    //Return sequence name   
    return Name;
}

string Sequence::GetSubset(void)
{
    //Return sequence subset
    return Subset;
}



void SplitStore::Insert(string name, string subset)
{
    //Add a sequence
    Sequence NewSequence(name, subset);
    AllSequences.push_back(NewSequence);
}

int SplitStore::GetSize(void)
{
    //Return number of stored sequences
    return AllSequences.size();
}

Sequence SplitStore::GetSequence(int Pos)
{
    //Return sequence at a given position
    return AllSequences[Pos];
}