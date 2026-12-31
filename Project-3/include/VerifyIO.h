#pragma once

#include "ImageVector.h"
#include <cstdint>
#include <string>
#include <unordered_map>
#include <utility>
#include <vector>

// Each entry in images.tsv
struct CatalogEntry{
    std::string image_id;
    std::string path;
    int width = 0;
    int height = 0;
    uint64_t start = 0;
    uint64_t count = 0;
};

// Each image pair for verification
struct ImagePair{
    std::string query_id;
    std::string target_id;
    int rank = 0;
};

// each pair of images that matched
struct PairMatches {
    std::string query_id;
    std::string target_id;
    double ms = 0.0;
    std::vector<std::pair<int, int>> indices; // query and target indices of matches
};

// writing functions

bool WritePrepareCache(const std::string& cacheDir, const std::vector<Image>& images, const std::vector<std::vector<double>>& vocab);

bool WritePairsTsv(const std::string& path, const std::vector<ImagePair>& pairs);

bool WriteMatchesTsv(const std::string& path, const std::vector<PairMatches>& records);

// reading and loading functions

bool ReadImagesCatalog(const std::string& cacheDir, std::vector<CatalogEntry>& entries, std::string& err);

bool LoadLocalFeatures(const std::string& cacheDir, const CatalogEntry& entry, std::vector<SiftData>& out);

bool ReadFloatMatrix(const std::string& path, size_t expectedRows, size_t expectedCols,std::vector<std::vector<double>>& out, std::string& err);

// read classic.tsv or lg.tsv
bool ReadMatchesTsv(const std::string& path, const std::vector<ImagePair>& expectedPairs,const std::unordered_map<std::string,uint64_t>& kpCounts,
                    std::vector<PairMatches>& out,std::string& err);

// run python script
void RunPython(std::vector<std::string> args);