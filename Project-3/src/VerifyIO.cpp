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

// Read cache/images.tsv
bool ReadImagesCatalog(const string& cacheDir, vector<CatalogEntry>& entries, string& err)
{
    entries.clear();
    ifstream in(fs::path(cacheDir) / "images.tsv");
    if (!in){
        err = "Cannot open images.tsv";
        return false;
    }

    string line;
    while (getline(in, line)){
        if (line.empty()){
            continue;
        }
        istringstream iss(line);
        string id, path;
        int w, h;
        uint64_t start, count;
        // read and save if the line is valid, otherwise return false with error message
        if (!getline(iss, id, '\t') || !getline(iss, path, '\t') || !(iss >> w >> h >> start >> count)){
            err = "Bad line in images.tsv";
            return false;
        }
        entries.push_back({id, path, w, h, start, count});
    }
    return true;
}

// Jump to one image's part inside local.f32 and read its keypoints
bool LoadLocalFeatures(const string& cacheDir, const CatalogEntry& entry, vector<SiftData>& out)
{
    out.clear();
    if (entry.count == 0){
        return true;
    }
    ifstream in(fs::path(cacheDir) / "local.f32", ios::binary);
    if (!in){
        return false;
    }
    // start from the correct offset in local.f32 and read entry.count rows of 132 floats each
    in.seekg(static_cast<streamoff>(entry.start * 132 * sizeof(float)));
    out.resize(entry.count);
    float row[132];
    // read each row and fill the SiftData components
    for (uint64_t i = 0; i < entry.count; i++) {
        if (!in.read(reinterpret_cast<char*>(row), sizeof(row))){
            return false;
        }
        out[i].coords.x() = row[0];
        out[i].coords.y() = row[1];
        out[i].scale = row[2];
        out[i].angle = row[3];
        out[i].descriptors.assign(row + 4, row + 132);
    }
    return true;
}

// Read bovw.f32 or dino.f32
bool ReadFloatMatrix(const string& path, size_t expectedRows, size_t expectedCols, vector<vector<double>>& out, string& err)
{
    out.clear();
    if (!fs::exists(path)){
        err = "Cannot open " + path;
        return false;
    }
    size_t bytes = fs::file_size(path);
    if (expectedRows == 0){
        return bytes == 0;
    }

    size_t rowBytes = expectedRows * sizeof(float);
    size_t cols = bytes / rowBytes;
    if (bytes % rowBytes != 0 || cols == 0 || (expectedCols != 0 && cols != expectedCols)){
        err = "Unexpected size for " + path;
        return false;
    }

    ifstream in(path, ios::binary);
    out.assign(expectedRows, vector<double>(cols));
    vector<float> buf(cols);
    // read each row and convert to double
    for (size_t r = 0; r < expectedRows; r++){
        if (!in.read(reinterpret_cast<char*>(buf.data()), cols * sizeof(float))){
            err = "Failed reading " + path;
            return false;
        }
        out[r].assign(buf.begin(), buf.end());
    }
    return true;
}

// Read lg.tsv or classic.tsv
bool ReadMatchesTsv(const string& path, const vector<ImagePair>& expectedPairs, const unordered_map<string, uint64_t>& kpCounts, vector<PairMatches>& out, string& err)
{
    ifstream file(path);
    if (!file.is_open()){
        err = "Could not open " + path;
        return false;
    }

    // Map each expected pair to its position in the output vector
    unordered_map<string, size_t> pairIndex;
    for (size_t i = 0; i < expectedPairs.size(); i++){
        string key = expectedPairs[i].query_id + "\t" + expectedPairs[i].target_id;\
        // Check for duplicate expected pairs
        if (pairIndex.count(key)) {
            err = "Duplicate expected pair: " + expectedPairs[i].query_id + " " + expectedPairs[i].target_id;
            return false;
        }
        pairIndex[key] = i;
    }

    out.clear();
    out.resize(expectedPairs.size());
    vector<bool> seen(expectedPairs.size(), false);
    size_t loaded = 0;

    string line;
    while (getline(file, line)){
        if (line.empty()){
            continue;
        }

        istringstream iss(line);
        string qId, tId;
        int K = 0;
        double ms = 0.0;
        // take care of invalid lines, unknown image ids, unexpected pairs, duplicate pairs, and out-of-bounds indices
        if (!(iss >> qId >> tId >> K >> ms) || K < 0){
            err = "Invalid line format in " + path;
            return false;
        }

        auto qIt = kpCounts.find(qId);
        auto tIt = kpCounts.find(tId);
        if (qIt == kpCounts.end() || tIt == kpCounts.end()){
            err = "Unknown image id in " + path;
            return false;
        }

        auto pos = pairIndex.find(qId + "\t" + tId);
        if (pos == pairIndex.end()){
            err = "Unexpected pair in " + path + ": " + qId + " " + tId;
            return false;
        }

        size_t idx = pos->second;
        if (seen[idx]){
            err = "Duplicate pair in " + path + ": " + qId + " " + tId;
            return false;
        }

        uint64_t maxQ = qIt->second;
        uint64_t maxT = tIt->second;

        PairMatches& entry = out[idx];
        entry.query_id = qId;
        entry.target_id = tId;
        entry.ms = ms;
        // Read K pairs of indices
        for (int k = 0; k < K; k++){
            int q = -1, t = -1;
            // Read the next pair of indices and check for validity
            if (!(iss >> q >> t)){
                err = "Missing match indices in " + path;
                return false;
            }
            if (q < 0 || t < 0 || static_cast<uint64_t>(q) >= maxQ || static_cast<uint64_t>(t) >= maxT){
                err = "Keypoint index out of bounds in " + path;
                return false;
            }
            entry.indices.push_back({q, t});
        }

        string extra;
        if (iss >> extra){
            err = "Extra data at end of line in " + path;
            return false;
        }

        seen[idx] = true;
        loaded++;
    }
    // Check if all expected pairs were loaded
    if (loaded != expectedPairs.size()){
        err = "Missing pairs in " + path;
        return false;
    }
    return true;
}

// Launch python3 and wait for it to finish
void RunPython(vector<string> args)
{
    vector<char*> argv;
    for (auto& arg : args) argv.push_back(arg.data());
    argv.push_back(nullptr);

    pid_t pid;
    if (posix_spawnp(&pid, argv[0], nullptr, nullptr, argv.data(), environ) != 0)
        throw runtime_error("Cannot launch Python");

    int status;
    pid_t done;
    do { done = waitpid(pid, &status, 0); } while (done == -1 && errno == EINTR);
    if (done == -1 || !WIFEXITED(status) || WEXITSTATUS(status) != 0)
        throw runtime_error("Python did not complete successfully");
}