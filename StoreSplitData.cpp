#include "StoreSplitData.h"
#include <iostream>

using namespace std;

Sequence::Sequence(string name, string subset)
{
    Name = name;
    Subset = subset;
}

string Sequence::GetName(void)
{
    return Name;

}

string Sequence::GetSubset(void)
{
    return Subset;
}


//SplitStore
void SplitStore::Insert(string name, string subset)
{
    Sequence NewSequence(name, subset);
    AllSequences.push_back(NewSequence);
}

int SplitStore::GetSize(void)
{
    return AllSequences.size();
}

Sequence SplitStore::GetSequence(int Pos)
{
    return AllSequences[Pos];
}