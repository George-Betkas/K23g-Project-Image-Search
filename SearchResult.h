#ifndef SEARCH_RESULT
#define SEARCH_RESULT

    #include <string>

    struct SearchResult
    {
        string image_id;
        double distance;

        bool operators(const SearchResult& other) const
        {
            return distance < other.distance;
        }
    };

#endif