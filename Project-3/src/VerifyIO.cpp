#include "../include/VerifyIO.h"
#include <cerrno>
#include <cstdint>
#include <filesystem>
#include <fstream>
#include <iomanip>
#include <map>
#include <spawn.h>
#include <sstream>
#include <stdexcept>
#include <sys/wait.h>

using namespace std;
namespace fs = filesystem;
extern char** environ;

// Save images.tsv, local.f32, vocab.f32, and bovw.f32 for verify prepare`
bool WritePrepareCache(const string& cacheDir, const vector<Image>& images, const vector<vector<double>>& vocab)
{
    if (vocab.empty()){
        return false;
    }
    // create the cache directory if it doesn't exist
    fs::create_directories(cacheDir);
    fs::path dir(cacheDir);
    // Open output files
    ofstream imagesOut(dir / "images.tsv");
    ofstream localOut(dir / "local.f32", ios::binary);
    ofstream vocabOut(dir / "vocab.f32", ios::binary);
    ofstream bovwOut(dir / "bovw.f32", ios::binary);
    if (!imagesOut || !localOut || !vocabOut || !bovwOut){
        return false;
    }
    // Write vocab.f32 (V rows x 128 float)
    for(const auto& word : vocab) {
        if(word.size() != 128){
            return false;
        }
        float buf[128];
        for(int d = 0; d < 128; d++){
            buf[d] = static_cast<float>(word[d]);
        }
        vocabOut.write(reinterpret_cast<const char*>(buf), sizeof(buf));
    }

    // Write images.tsv, local.f32, and bovw.f32 in the same image order
    vector<float> bovwRow(vocab.size());
    uint64_t nextRow = 0;
    for (const auto& img : images) {
        const auto& pts = img.getImageData();
        const auto& vec = img.getImageVector();
        if (img.getImagePath().empty() || vec.size() != vocab.size()){
            return false;
        }
        // get absolute path of image and normalize it
        string absPath = fs::absolute(img.getImagePath()).string();
        // write image entry to images.tsv: id, path, width, height, start_row, num_rows
        imagesOut << img.getImageId() << "\t" << absPath << "\t" << img.getWidth() << "\t" << img.getHeight() << "\t" << nextRow << "\t" << pts.size() << "\n";
        /// write local.f32: each row is 132 floats: x, y, scale, angle, 128 descriptor values
        for(const auto& kp : pts) {
            if (kp.descriptors.size() != 128){
                return false;
            }
            float row[132];
            row[0] = static_cast<float>(kp.coords.x());
            row[1] = static_cast<float>(kp.coords.y());
            row[2] = static_cast<float>(kp.scale);
            row[3] = static_cast<float>(kp.angle);
            // save the 128 descriptor values
            for (int d = 0; d < 128; d++){
                row[4 + d] = static_cast<float>(kp.descriptors[d]);
            }
            // write data to local.f32
            localOut.write(reinterpret_cast<const char*>(row), sizeof(row));
            nextRow++;
        }
        // write bovw.f32: each row is V floats (BoVW vector)
        for(size_t d = 0; d < vocab.size(); d++){
            bovwRow[d] = static_cast<float>(vec[d]);
        }
        bovwOut.write(reinterpret_cast<const char*>(bovwRow.data()), bovwRow.size() * sizeof(float));
    }
    // check all output streams are good
    return imagesOut.good() && localOut.good() && vocabOut.good() && bovwOut.good();
}

// Write pairs.tsv (query_id, target_id, rank)
bool WritePairsTsv(const string& path, const vector<ImagePair>& pairs)
{
    ofstream out(path);
    if (!out){
        return false;
    }
    // write data
    for (const auto& p : pairs) {
        out << p.query_id << "\t" << p.target_id << "\t" << p.rank << "\n";
    }
    return out.good();
}

// Write classic.tsv / lg.tsv (query_id, target_id, K, ms, and 2K indices)
bool WriteMatchesTsv(const string& path, const vector<PairMatches>& records)
{
    ofstream out(path);
    if (!out){
        return false;
    }
    // write data
    for (const auto& r : records) {
        out << r.query_id << "\t" << r.target_id << "\t" << r.indices.size() << "\t" << r.ms;
        for (const auto& idx : r.indices){
            out << "\t" << idx.first << "\t" << idx.second;
        }
        out << "\n";
    }
    return out.good();
}