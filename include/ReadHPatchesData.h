#ifndef HPATCHES_DATA
#define HPATCHES_DATA

#include <vector>
#include <string>
#include "kmeans.h"
#include <opencv2/opencv.hpp>

std::vector<Desc> GetHPatchesTrainingDescriptors(const std::string& root, int S, int seed, cv::Ptr<cv::SIFT>& sift);
std::vector<Desc> GetImageDescriptors(const std::string& imgPath, cv::Ptr<cv::SIFT>& sift);

#endif