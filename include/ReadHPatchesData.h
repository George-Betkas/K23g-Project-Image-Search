#ifndef HPATCHES_DATA
#define HPATCHES_DATA

#include "../include/ImageVector.h"
#include <fstream>
#include <vector>
#include <string>
#include <opencv2/opencv.hpp>
#include <random>

std::vector<Desc> GetHPatchesTrainingDescriptors(const std::string& root, int S, cv::Ptr<cv::SIFT>& sift, std::mt19937& gen);
std::vector<Desc> GetImageDescriptors(const std::string& imgPath, cv::Ptr<cv::SIFT>& sift);

// necessary functions for saving and loading cache BoVW .txt files
bool SaveBoVWCacheTxt(const string& cachePath, const vector<Image>& queries, const vector<Image>& database, const string& given_set);
bool LoadBoVWCacheTxt(const string& cachePath, vector<Image>& queries, vector<Image>& database);

#endif