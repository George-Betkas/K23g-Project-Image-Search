#ifndef STORE_SPLIT
    #define STORE_SPLIT
    #include <string>
    #include <vector>

    using namespace std;

    class Sequence{
        public:
            Sequence(string name, string subset);
            string GetName(void);
            string GetSubset(void);

        private:
            string Name;
            string Subset;
    };

    class SplitStore{
        public:
            void Insert(string name, string subset);
            int GetSize(void);
            Sequence GetSequence(int Pos);
        
        private:
            vector<Sequence> AllSequences;
    };

#endif