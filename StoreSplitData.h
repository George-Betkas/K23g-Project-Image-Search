#ifndef STORE_SPLIT
    #define STORE_SPLIT
    #include <string>
    #include <vector>

    using namespace std;

    //Represents a sequence and its subset
    class Sequence{
        public:
            Sequence(string name, string subset);
            string GetName(void);
            string GetSubset(void);

        private:
            string Name; //Sequence dir name
            string Subset;  //Train, validation or test subset
    };


    //stores all sequences from the split file
    class SplitStore{
        public:
            void Insert(string name, string subset);
            int GetSize(void);
            Sequence GetSequence(int Pos);
        
        private:
            vector<Sequence> AllSequences;
    };

#endif