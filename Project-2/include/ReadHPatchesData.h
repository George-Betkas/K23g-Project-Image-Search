#ifndef HPATCHES_DATA
#define HPATCHES_DATA

#include "../include/ImageVector.h"
#include <opencv2/opencv.hpp>
#include <fstream>
#include <random>
#include <string>
#include <vector>

std::vector<std::vector<double>> GetHPatchesTrainingDescriptors(const std::string& root, int S, cv::Ptr<cv::SIFT>& sift, std::mt19937& gen, const std::vector<Image>& hPatches);

// BoVW-only cache (.txt)
bool SaveBoVWCacheTxt(const std::string& cachePath, const std::vector<Image>& queries, const std::vector<Image>& database, const std::string& given_set);
bool LoadBoVWCacheTxt(const std::string& cachePath, std::vector<Image>& queries, std::vector<Image>& database);

#endif