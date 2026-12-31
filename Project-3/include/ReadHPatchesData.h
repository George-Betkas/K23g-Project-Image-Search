#ifndef HPATCHES_DATA
#define HPATCHES_DATA

#include "../include/ImageVector.h"
#include <opencv2/opencv.hpp>
#include <filesystem>
#include <fstream>
#include <random>
#include <string>
#include <vector>

std::vector<std::vector<double>> GetHPatchesTrainingDescriptors(const std::string& root, int S, std::mt19937& gen, 
                                                                const std::string& siftCacheDir = "", bool forceRecompute = false);

// necessary functions for saving and loading cache BoVW .txt files
bool SaveBoVWCacheTxt(const std::string& cachePath, const std::vector<Image>& queries, const std::vector<Image>& database, const std::string& given_set);
bool LoadBoVWCacheTxt(const std::string& cachePath, std::vector<Image>& queries, std::vector<Image>& database);

// binary SIFT cache and unified image/SIFT loader
std::filesystem::path ResolveImagePath(const std::string& imageId, const std::string& hpFile, const std::string& mirFile);
bool SaveSiftCache(const std::string& cachePath, const Image& img);
bool LoadSiftCache(const std::string& cachePath, Image& img);
bool EnsureSiftLoaded(Image& img, const std::string& hpFile, const std::string& mirFile,const std::string& siftCacheDir = "",
                             bool forceRecompute = false, int maxFeatures = 500);

#endif