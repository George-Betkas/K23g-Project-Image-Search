#ifndef HPATCHES_DATA
#define HPATCHES_DATA

#include <vector>
#include <string>
#include "kmeans.h"
#include <opencv2/opencv.hpp>
#include <random>

std::vector<Desc> GetHPatchesTrainingDescriptors(const std::string& root, int S, cv::Ptr<cv::SIFT>& sift, std::mt19937& gen);
std::vector<Desc> GetImageDescriptors(const std::string& imgPath, cv::Ptr<cv::SIFT>& sift);

#endif