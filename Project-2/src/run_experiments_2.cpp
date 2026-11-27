#include <algorithm>
#include <array>
#include <cmath>
#include <cstdlib>
#include <filesystem>
#include <fstream>
#include <iomanip>
#include <iostream>
#include <map>
#include <sstream>
#include <stdexcept>
#include <string>
#include <vector>
#include <random>

using namespace std;
namespace fs = std::filesystem;

// Run from Project-2. Change these paths/parameters to match Project 1 if needed.
const string executable = "./verify";
const string commonArgs = " -hp data/hpatches/ -mir data/mirflickr/ -split data/split.txt -vocab 256 -S 2000 -seed 0 -p 0.99 -adaptive 1";
const vector<pair<string, string>> methods = {
    {"exact", "-exact"},
    {"lsh", "-lsh -k 4 -L 8 -w 0.25"},
    {"hypercube", "-hypercube -kproj 10 -M 1000 -probes 40 -w 0.25"},
    {"ivfflat", "-ivfflat -kclusters 16 -nprobe 4"},
    {"ivfpq", "-ivfpq -kclusters 16 -M 64 -nprobe 4 -nbits 8"}
};

struct Params {
    int id;
    double rho, tau;
    int T;
};

struct EvalRow {
    Params p;
    double map1000, map10000, avgMAP;
    double avgVerifyTime, avgTotalTime, avgValidH, avgAccH;
    double avgCorner;
    bool hasCorner;
};

struct Run {
    Params p;
    string set, method, args;
    int D, C;
};

struct Group {
    int n = 0;
    int under = 0;
    array<double, 6> sums{};
};

struct Metrics {
    // 0: Overall, 1: Illumination, 2: Viewpoint
    array<Group, 3> groups;
    array<map<string, string>, 3> sectionStats;
};

const array<string, 6> queryKeys = {
    "Before-Recall@5", "Before-Recall@10", "Before-AP@10",
    "After-Recall@5",  "After-Recall@10",  "After-AP@10"
};

const array<string, 6> overallKeys = {
    "AverageCandidateTimeMs", "AverageVerificationTimeMs", "AverageTotalTimeMs",
    "ValidHomographyRate", "AccurateHomographyRate5px", "MeanCornerErrorPx"
};

const string header =
    "ID,Method,Set,D,C,Rho,Tau,T,Group,Queries,UnderC,"
    "BeforeRecall5,BeforeRecall10,BeforeMAP10,"
    "AfterRecall5,AfterRecall10,AfterMAP10,"
    "AverageCandidateTimeMs,AverageVerificationTimeMs,AverageTotalTimeMs,"
    "ValidHomographyRate,AccurateHomographyRate5px,MeanCornerErrorPx,OutputFile\n";

vector<Params> generateConfigs() {
    vector<Params> v;
    for (double rho : {0.6, 0.7, 0.8, 0.9})
        for (double tau : {2.0, 3.0, 4.0, 5.0})
            for (int T : {500, 1000, 2000, 4000})
                if (!(rho == 0.8 && tau == 3.0 && T == 2000))
                    v.push_back({0, rho, tau, T});
    mt19937 gen(42);
    shuffle(v.begin(), v.end(), gen);
    v.resize(10); // 10 random combinations + baseline
    v.insert(v.begin(), {0, 0.8, 3.0, 2000});
    for (size_t i = 0; i < v.size(); ++i) v[i].id = static_cast<int>(i + 1);
    return v;
}

string pathFor(const Run& r) {
    return "results/" + r.set + "/" + r.method + "/id" + to_string(r.p.id) +
           "_D" + to_string(r.D) + "_C" + to_string(r.C) + ".txt";
}

string command(const Run& r, const string& path) {
    ostringstream s;
    s << executable << commonArgs
      << " -set " << r.set
      << " -D " << r.D
      << " -C " << r.C
      << " -rho " << r.p.rho
      << " -tau " << r.p.tau
      << " -T " << r.p.T
      << " " << r.args
      << " -o " << path;
    return s.str();
}

string trim(string s) {
    auto a = s.find_first_not_of(" \t\r\n");
    if (a == string::npos) return "";
    return s.substr(a, s.find_last_not_of(" \t\r\n") - a + 1);
}

Metrics parse(const Run& r, const string& path) {
    ifstream in(path);
    if (!in) throw runtime_error("Cannot read " + path);

    Metrics m;
    string line, id;
    int candidates = -1;
    array<double, 6> values{};
    array<bool, 6> seen{};
    map<string, bool> ids;

    auto finish = [&]() {
        if (id.empty()) return;
        if (candidates < 0 || candidates > r.C ||
            !all_of(seen.begin(), seen.end(), [](bool b) { return b; })) {
            throw runtime_error("Incomplete query: " + id + " in " + path);
        }
        if (ids[id]) throw runtime_error("Duplicate query: " + id);
        ids[id] = true;

        int g = (id.rfind("i_", 0) == 0) ? 1 : (id.rfind("v_", 0) == 0 ? 2 : 0);
        if (!g) throw runtime_error("Unknown query group: " + id);

        for (int k : {0, g}) {
            auto& x = m.groups[k];
            ++x.n;
            x.under += (candidates < r.C);
            for (int j = 0; j < 6; ++j) x.sums[j] += values[j];
        }
        id.clear();
        candidates = -1;
        seen.fill(false);
    };

    int section = -1; // -1: none, 0: Overall, 1: Illumination, 2: Viewpoint
    while (getline(in, line)) {
        line = trim(line);
        if (line == "Overall")      { finish(); section = 0; continue; }
        if (line == "Illumination") { finish(); section = 1; continue; }
        if (line == "Viewpoint")    { finish(); section = 2; continue; }

        auto pos = line.find(':');
        if (pos == string::npos) continue;

        string key = trim(line.substr(0, pos));
        string value = trim(line.substr(pos + 1));

        if (key == "Query") {
            finish();
            section = -1;
            id = value;
            continue;
        }

        if (!id.empty()) {
            if (key == "Candidates") candidates = stoi(value);
            for (int j = 0; j < 6; ++j) {
                if (key == queryKeys[j]) {
                    values[j] = stod(value);
                    if (!isfinite(values[j]) || values[j] < 0.0 || values[j] > 1.0) {
                        throw runtime_error("Invalid query metric " + key + " in " + path);
                    }
                    seen[j] = true;
                }
            }
        } else if (section >= 0) {
            m.sectionStats[section][key] = value;
        }
    }
    finish();

    // Spec guarantees 23 sequences per subset (validation/test), without hardcoding the i_/v_ split
    if (m.groups[0].n != 23 || m.groups[1].n + m.groups[2].n != 23) {
        throw runtime_error("Unexpected query counts in " + path +
                            " (total=" + to_string(m.groups[0].n) +
                            ", i=" + to_string(m.groups[1].n) +
                            ", v=" + to_string(m.groups[2].n) + ")");
    }

    // Overall section must contain all 6 required keys
    for (const auto& key : overallKeys) {
        if (!m.sectionStats[0].count(key)) {
            throw runtime_error("Missing " + key + " in Overall section of " + path);
        }
        if (key == "MeanCornerErrorPx" && m.sectionStats[0][key] == "NA") continue;
        double v = stod(m.sectionStats[0][key]);
        if (!isfinite(v) || v < 0.0) throw runtime_error("Invalid " + key + " in " + path);
    }

    // Validate Illumination/Viewpoint keys when present in main.cpp output
    for (int s : {1, 2}) {
        for (const auto& key : overallKeys) {
            if (!m.sectionStats[s].count(key)) continue;
            if (key == "MeanCornerErrorPx" && m.sectionStats[s][key] == "NA") continue;
            double v = stod(m.sectionStats[s][key]);
            if (!isfinite(v) || v < 0.0) {
                throw runtime_error("Invalid " + key + " in subset section of " + path);
            }
        }
    }

    return m;
}

void writeRows(ostream& out, const Run& r, const Metrics& m) {
    const array<string, 3> names = {"Overall", "Illumination", "Viewpoint"};
    out << setprecision(10);
    for (int i = 0; i < 3; ++i) {
        const auto& g = m.groups[i];
        if (g.n == 0) continue;

        out << r.p.id << ',' << r.method << ',' << r.set << ','
            << r.D << ',' << r.C << ','
            << r.p.rho << ',' << r.p.tau << ',' << r.p.T << ','
            << names[i] << ',' << g.n << ',' << g.under;

        for (double x : g.sums) out << ',' << (x / g.n);
        for (const auto& key : overallKeys) {
            out << ',';
            auto it = m.sectionStats[i].find(key);
            if (it != m.sectionStats[i].end()) out << it->second;
        }
        out << ',' << pathFor(r) << '\n';
    }
}

vector<Run> validationRuns(const vector<Params>& configs) {
    vector<Run> runs;
    // Random search at C=50 across D in {1000, 10000} (22 runs)
    for (const auto& p : configs) {
        for (int D : {1000, 10000}) {
            runs.push_back({p, "validation", "exact", "-exact", D, 50});
        }
    }
    return runs;
}

vector<Run> testRuns(Params p) {
    vector<Run> runs;
    // All 5 methods x 4 D values x 3 C values (60 runs)
    for (const auto& method : methods) {
        for (int D : {1000, 5000, 10000, 25000}) {
            for (int C : {20, 50, 100}) {
                runs.push_back({p, "test", method.first, method.second, D, C});
            }
        }
    }
    return runs;
}

Params selectBest(const vector<Params>& configs) {
    ofstream out("results/validation/comparison.csv");
    if (!out) throw runtime_error("Cannot write comparison");
    out << "ID,Rho,Tau,T,MAP_D1000,MAP_D10000,MeanAfterMAP,"
           "MeanVerifyTimeMs,MeanTotalTimeMs,"
           "MeanValidHRate,MeanAccurateHRate5px,MeanCornerErrorPx\n"
        << setprecision(10);

    vector<EvalRow> rows;
    double maxMAP = -1.0;

    for (const auto& p : configs) {
        array<double, 2> maps{};
        double verifyTimeSum = 0.0, totalTimeSum = 0.0;
        double validHSum = 0.0, accHSum = 0.0;
        double cornerSum = 0.0;
        int cornerCount = 0;

        int i = 0;
        for (int D : {1000, 10000}) {
            Run r{p, "validation", "exact", "-exact", D, 50};
            auto m = parse(r, pathFor(r));
            const auto& stats = m.sectionStats[0];

            maps[i] = m.groups[0].sums[5] / m.groups[0].n;
            verifyTimeSum += stod(stats.at("AverageVerificationTimeMs"));
            totalTimeSum  += stod(stats.at("AverageTotalTimeMs"));
            validHSum     += stod(stats.at("ValidHomographyRate"));
            accHSum       += stod(stats.at("AccurateHomographyRate5px"));

            if (stats.at("MeanCornerErrorPx") != "NA") {
                cornerSum += stod(stats.at("MeanCornerErrorPx"));
                cornerCount++;
            }
            ++i;
        }

        EvalRow row{
            p, maps[0], maps[1], (maps[0] + maps[1]) / 2.0,
            verifyTimeSum / 2.0, totalTimeSum / 2.0,
            validHSum / 2.0, accHSum / 2.0,
            cornerCount > 0 ? (cornerSum / cornerCount) : 0.0,
            cornerCount > 0
        };
        maxMAP = max(maxMAP, row.avgMAP);
        rows.push_back(row);

        out << row.p.id << ',' << row.p.rho << ',' << row.p.tau << ',' << row.p.T << ','
            << row.map1000 << ',' << row.map10000 << ',' << row.avgMAP << ','
            << row.avgVerifyTime << ',' << row.avgTotalTime << ','
            << row.avgValidH << ',' << row.avgAccH << ',';
        if (row.hasCorner) out << row.avgCorner;
        else out << "NA";
        out << '\n';
    }

    // Pick the fastest config within 0.005 of the highest observed MeanAfterMAP
    const EvalRow* best = nullptr;
    for (const auto& row : rows) {
        if (row.avgMAP >= maxMAP - 0.005) {
            if (!best || row.avgTotalTime < best->avgTotalTime - 1e-9 ||
                (abs(row.avgTotalTime - best->avgTotalTime) <= 1e-9 && row.avgMAP > best->avgMAP)) {
                best = &row;
            }
        }
    }

    ofstream b("results/best_params.txt");
    if (!b) throw runtime_error("Cannot save best params");
    b << best->p.id << ' ' << best->p.rho << ' ' << best->p.tau << ' ' << best->p.T << '\n';
    b << "# ID rho tau Tmax\n# MeanAfterMAP=" << setprecision(10) << best->avgMAP
      << " MeanTotalTimeMs=" << best->avgTotalTime << '\n';

    cout << "[BEST] ID " << best->p.id
         << " rho=" << best->p.rho << " tau=" << best->p.tau << " T=" << best->p.T
         << " mean After-mAP@10=" << best->avgMAP
         << " mean TotalTime(ms)=" << best->avgTotalTime << endl;
    return best->p;
}

Metrics execute(const Run& r, bool resume) {
    string path = pathFor(r);
    string temp = path + ".tmp";
    fs::create_directories(fs::path(path).parent_path());

    if (resume && fs::exists(path)) {
        try {
            auto m = parse(r, path);
            cout << "[REUSE] " << path << endl;
            return m;
        } catch (const exception& e) {
            cerr << "[RETRY] " << e.what() << endl;
        }
    }

    fs::remove(temp);
    string cmd = command(r, temp);
    cout << "[RUN] " << cmd << endl;
    if (system(cmd.c_str()) != 0) throw runtime_error("Experiment failed: " + cmd);

    auto m = parse(r, temp);
    fs::rename(temp, path);
    return m;
}

void saveConfigs(const vector<Params>& configs) {
    ofstream out("results/validation/configs.txt");
    if (!out) throw runtime_error("Cannot save configs");
    for (const auto& p : configs) {
        out << p.id << ' ' << p.rho << ' ' << p.tau << ' ' << p.T << '\n';
    }
}

vector<Params> loadConfigs() {
    ifstream in("results/validation/configs.txt");
    vector<Params> v;
    Params p;
    while (in >> p.id >> p.rho >> p.tau >> p.T) v.push_back(p);
    if (v.empty() || (!in.eof() && in.fail())) {
        throw runtime_error("Missing or invalid validation configs");
    }
    return v;
}

Params loadBest() {
    ifstream in("results/best_params.txt");
    Params p;
    if (!(in >> p.id >> p.rho >> p.tau >> p.T)) {
        throw runtime_error("Run validation first");
    }
    return p;
}

// Rebuild summaries instead of appending duplicate rows on resume.
void rebuild(const vector<Run>& val, const vector<Run>& test) {
    ofstream all("results/summary.csv");
    ofstream v("results/validation/summary.csv");
    ofstream t("results/test/summary.csv");
    if (!all || !v || !t) throw runtime_error("Cannot write summary");

    all << header;
    v << header;
    t << header;

    for (const auto* runs : {&val, &test}) {
        for (const auto& r : *runs) {
            if (fs::exists(pathFor(r))) {
                auto m = parse(r, pathFor(r));
                writeRows(all, r, m);
                writeRows(r.set == "validation" ? v : t, r, m);
            }
        }
    }
}

int main(int argc, char** argv) {
    try {
        string mode = argc > 1 ? argv[1] : "all";
        bool resume = (argc == 3 && string(argv[2]) == "--resume");
        if (argc > 3 || (argc == 3 && !resume) ||
            (mode != "all" && mode != "validation" && mode != "test" && mode != "report")) {
            cerr << "Usage: " << argv[0] << " [all|validation|test|report] [--resume]\n";
            return 1;
        }

        fs::create_directories("results/validation");
        fs::create_directories("results/test");

        vector<Params> configs;
        if (mode == "all" || mode == "validation") {
            if (resume && fs::exists("results/validation/configs.txt")) {
                configs = loadConfigs();
            } else {
                if (fs::exists("results/validation/configs.txt")) {
                    throw runtime_error("Existing experiments: use --resume or move results/ to a backup before a fresh run");
                }
                configs = generateConfigs();
                saveConfigs(configs);
            }
        } else {
            configs = loadConfigs();
        }

        auto val = validationRuns(configs);
        vector<Run> test;

        if (mode == "all" || mode == "validation") {
            fs::remove("results/best_params.txt");
            for (const auto& r : val) {
                execute(r, resume);
                rebuild(val, {});
            }
            auto p = selectBest(configs);
            test = testRuns(p);
        } else {
            test = testRuns(loadBest());
        }

        if (mode == "all" || mode == "test") {
            for (const auto& r : test) {
                execute(r, resume);
                rebuild(val, test);
            }
        }

        rebuild(val, test);
        cout << "[DONE] results/summary.csv, results/validation/comparison.csv and results/best_params.txt\n";
    } catch (const exception& e) {
        cerr << "[ERROR] " << e.what() << endl;
        return 1;
    }
    return 0;
}