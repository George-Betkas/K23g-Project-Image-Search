// Necessary libraries

#include <iostream>
#include <fstream>
#include <sstream>
#include <string>
#include <vector>
#include <cstdlib>
#include <filesystem>
#include <iomanip>
#include <algorithm>
#include <cmath>
#include <cctype>

using namespace std;
namespace fs = std::filesystem;

// Data Structures

struct SectionMetrics {
    string r5 = "N/A";
    string r10 = "N/A";
    string map10 = "N/A";
    string qtime = "N/A";
};

struct RunRecord {
    string method;
    int vocab = 0;
    int s = 0;
    string w = "";
    int kclusters = 0;
    string paramDesc;
    string extraArgs;
    double r5 = 0.0;
    double r10 = 0.0;
    double map10 = 0.0;
    double qtime = 1e9;
    int fewerThan10 = 0;
};

// ============================================================================
// Βοηθητικές Συναρτήσεις Parsing & Μετατροπών
// ============================================================================

string trim(const string& str) {
    size_t first = str.find_first_not_of(" \t\r\n");
    if (first == string::npos) return "";
    size_t last = str.find_last_not_of(" \t\r\n");
    return str.substr(first, (last - first + 1));
}

double safeStod(const string& str, double defaultVal = 0.0) {
    if (str.empty() || str == "N/A") return defaultVal;
    try {
        return stod(str);
    } catch (...) {
        return defaultVal;
    }
}

int safeStoi(const string& str, int defaultVal = 0) {
    if (str.empty() || str == "N/A") return defaultVal;
    try {
        return stoi(str);
    } catch (...) {
        return defaultVal;
    }
}

string extractValueAfterColon(const string& line) {
    size_t pos = line.find(':');
    if (pos == string::npos) return "N/A";
    string val = trim(line.substr(pos + 1));
    // Κρατάμε μόνο το αριθμητικό τμήμα αν ακολουθεί μονάδα μέτρησης (π.χ. "ms" ή "s")
    stringstream ss(val);
    string token;
    if (ss >> token) {
        return token;
    }
    return val;
}

// Εξαγωγή μετρικών ανά ενότητα (Overall, Illumination, Viewpoint)
SectionMetrics extractSectionMetrics(const string& filePath, const string& sectionHeader) {
    SectionMetrics metrics;
    ifstream infile(filePath);
    if (!infile.is_open()) {
        return metrics;
    }

    string line;
    bool inTargetSection = false;
    int metricsFound = 0;

    while (getline(infile, line)) {
        string tline = trim(line);
        if (tline.empty()) continue;

        // Έλεγχος αν συναντήσαμε επικεφαλίδα ενότητας
        if (tline.find("Overall") != string::npos) {
            if (sectionHeader == "Overall") {
                inTargetSection = true;
                continue;
            } else if (inTargetSection) {
                break;
            }
        } else if (tline.find("Illumination") != string::npos) {
            if (sectionHeader == "Illumination") {
                inTargetSection = true;
                continue;
            } else if (inTargetSection) {
                break;
            }
        } else if (tline.find("Viewpoint") != string::npos) {
            if (sectionHeader == "Viewpoint") {
                inTargetSection = true;
                continue;
            } else if (inTargetSection) {
                break;
            }
        }

        // Αν ζητάμε το "Overall" και το αρχείο εξόδου δεν τυπώνει ρητά τη λέξη "Overall"
        // πριν το πρώτο συγκεντρωτικό μπλοκ, ξεκινάμε μόλις βρούμε το πρώτο "Mean Recall@5:"
        if (!inTargetSection && sectionHeader == "Overall" && tline.find("Mean Recall@5:") != string::npos) {
            inTargetSection = true;
        }

        if (inTargetSection) {
            if (tline.find("Mean Recall@5:") != string::npos) {
                metrics.r5 = extractValueAfterColon(tline);
                metricsFound++;
            } else if (tline.find("Mean Recall@10:") != string::npos) {
                metrics.r10 = extractValueAfterColon(tline);
                metricsFound++;
            } else if (tline.find("mAP@10:") != string::npos) {
                metrics.map10 = extractValueAfterColon(tline);
                metricsFound++;
            } else if (tline.find("Average query time:") != string::npos) {
                metrics.qtime = extractValueAfterColon(tline);
                metricsFound++;
            }

            if (metricsFound == 4) {
                break;
            }
        }
    }

    return metrics;
}

// Καταμέτρηση των queries που επέστρεψαν λιγότερα από 10 αποτελέσματα (Rank-K)
int countQueriesWithFewerThan10Results(const string& filePath) {
    ifstream infile(filePath);
    if (!infile.is_open()) {
        return 0;
    }

    string line;
    bool inQuery = false;
    int currentRankCount = 0;
    int fewerThan10Count = 0;

    while (getline(infile, line)) {
        string tline = trim(line);
        if (tline.empty()) continue;

        // Αν φτάσαμε στις συγκεντρωτικές μετρικές στο τέλος του αρχείου, σταματάμε
        if (tline.find("Overall") == 0 ||
            tline.find("Illumination") == 0 ||
            tline.find("Viewpoint") == 0 ||
            tline.find("Mean Recall@5:") == 0) {
            if (inQuery) {
                if (currentRankCount < 10) {
                    fewerThan10Count++;
                }
                inQuery = false;
            }
            break;
        }

        if (tline.rfind("Query:", 0) == 0) {
            if (inQuery) {
                if (currentRankCount < 10) {
                    fewerThan10Count++;
                }
            }
            inQuery = true;
            currentRankCount = 0;
        } else if (inQuery && tline.rfind("Rank-", 0) == 0) {
            currentRankCount++;
        }
    }

    if (inQuery && currentRankCount < 10) {
        fewerThan10Count++;
    }

    return fewerThan10Count;
}

// ============================================================================
// Κριτήριο Σύγκρισης & Επιλογής Βέλτιστων Παραμέτρων
// ============================================================================

bool isBetterRun(const RunRecord& a, const RunRecord& b) {
    const double eps = 1e-6;

    // 1. Μεγαλύτερο Overall_mAP@10
    if (fabs(a.map10 - b.map10) > eps) {
        return a.map10 > b.map10;
    }
    // 2. Μεγαλύτερο Overall_R@10
    if (fabs(a.r10 - b.r10) > eps) {
        return a.r10 > b.r10;
    }
    // 3. Μικρότερο πλήθος queries με < 10 αποτελέσματα
    if (a.fewerThan10 != b.fewerThan10) {
        return a.fewerThan10 < b.fewerThan10;
    }
    // 4. Μικρότερος μέσος χρόνος αναζήτησης
    return a.qtime < b.qtime;
}

RunRecord selectAndPrintBest(vector<RunRecord>& runs,
                             const string& methodTitle,
                             ofstream& bestParamsLog) {
    if (runs.empty()) {
        cerr << "[WARN] Δεν βρέθηκαν αποτελέσματα για τη μέθοδο: " << methodTitle << "\n";
        return RunRecord{};
    }

    sort(runs.begin(), runs.end(), isBetterRun);

    ostringstream oss;
    oss << "\n========================================================================================\n";
    oss << " TOP 5 ΣΥΝΔΥΑΣΜΟΙ ΠΑΡΑΜΕΤΡΩΝ: " << methodTitle << "\n";
    oss << "========================================================================================\n";
    oss << left
        << setw(6)  << "Rank"
        << setw(8)  << "Vocab"
        << setw(7)  << "S"
        << setw(28) << "Parameters"
        << setw(12) << "mAP@10"
        << setw(12) << "R@10"
        << setw(10) << "R@5"
        << setw(10) << "Under10"
        << setw(12) << "QTime(ms)" << "\n";
    oss << "----------------------------------------------------------------------------------------\n";

    size_t limit = min<size_t>(5, runs.size());
    for (size_t i = 0; i < limit; ++i) {
        const auto& r = runs[i];
        string rankStr = "#" + to_string(i + 1) + (i == 0 ? " *" : "");
        oss << left
            << setw(6)  << rankStr
            << setw(8)  << r.vocab
            << setw(7)  << r.s
            << setw(28) << r.paramDesc
            << fixed << setprecision(4)
            << setw(12) << r.map10
            << setw(12) << r.r10
            << setw(10) << r.r5
            << setw(10) << r.fewerThan10
            << setprecision(3)
            << setw(12) << r.qtime << "\n";
    }
    oss << "----------------------------------------------------------------------------------------\n";
    oss << " -> ΒΕΛΤΙΣΤΗ ΕΠΙΛΟΓΗ (*): Vocab=" << runs[0].vocab
        << ", S=" << runs[0].s
        << ", Params=[" << runs[0].paramDesc << "]"
        << " | mAP@10=" << fixed << setprecision(4) << runs[0].map10
        << ", R@10=" << runs[0].r10
        << ", QTime=" << setprecision(3) << runs[0].qtime << " ms\n";
    oss << "========================================================================================\n";

    cout << oss.str();
    if (bestParamsLog.is_open()) {
        bestParamsLog << oss.str();
        bestParamsLog.flush();
    }

    return runs[0];
}

// ============================================================================
// Εκτέλεση Μεμονωμένου Πειράματος & Καταγραφή στο CSV
// ============================================================================

RunRecord runExperiment(
    const string& setType,
    const string& method,
    int vocab,
    int s,
    int d,
    const string& paramDesc,
    const string& extraArgs,
    const string& outFile,
    ofstream& csvFile,
    const string& wVal = "",
    int kclustersVal = 0
) {
    ostringstream cmd;
    cmd << "./search"
        << " -hp data/hpatches-sequences-release/"
        << " -mir data/mirflickr/"
        << " -split data/split.txt"
        << " -vocab " << vocab
        << " -S " << s
        << " -D " << d
        << " -set " << setType
        << " -seed 0"
        << " -o " << outFile
        << " " << extraArgs;

    cout << "[RUN] " << cmd.str() << endl;
    int ret = system(cmd.str().c_str());
    if (ret != 0) {
        cerr << "[WARN] Η εντολή επέστρεψε κωδικό εξόδου " << ret << " για το αρχείο: " << outFile << "\n";
    }

    SectionMetrics overall = extractSectionMetrics(outFile, "Overall");
    SectionMetrics illum   = extractSectionMetrics(outFile, "Illumination");
    SectionMetrics view    = extractSectionMetrics(outFile, "Viewpoint");
    int fewerThan10        = countQueriesWithFewerThan10Results(outFile);

    // Εγγραφή γραμμής στο CSV (18 στήλες)
    if (csvFile.is_open()) {
        csvFile << setType << ","
                << method << ","
                << vocab << ","
                << s << ","
                << d << ","
                << "\"" << paramDesc << "\","
                << overall.r5 << ","
                << overall.r10 << ","
                << overall.map10 << ","
                << overall.qtime << ","
                << illum.r5 << ","
                << illum.r10 << ","
                << illum.map10 << ","
                << view.r5 << ","
                << view.r10 << ","
                << view.map10 << ","
                << fewerThan10 << ","
                << outFile << "\n";
        csvFile.flush();
    }

    RunRecord rec;
    rec.method      = method;
    rec.vocab       = vocab;
    rec.s           = s;
    rec.w           = wVal;
    rec.kclusters   = kclustersVal;
    rec.paramDesc   = paramDesc;
    rec.extraArgs   = extraArgs;
    rec.r5          = safeStod(overall.r5, 0.0);
    rec.r10         = safeStod(overall.r10, 0.0);
    rec.map10       = safeStod(overall.map10, 0.0);
    rec.qtime       = safeStod(overall.qtime, 1e9);
    rec.fewerThan10 = fewerThan10;

    return rec;
}

// ============================================================================
// Ανάγνωση & Ανάλυση Υπάρχοντος CSV (για mode "report" ή ανεξάρτητα phases)
// ============================================================================

vector<string> parseCsvLine(const string& line) {
    vector<string> fields;
    string cur;
    bool inQuotes = false;

    for (char c : line) {
        if (c == '"') {
            inQuotes = !inQuotes;
        } else if (c == ',' && !inQuotes) {
            fields.push_back(trim(cur));
            cur.clear();
        } else {
            cur.push_back(c);
        }
    }
    fields.push_back(trim(cur));
    return fields;
}

// Εξάγει την τιμή μιας παραμέτρου από το paramDesc (π.χ. "k=4 L=8 w=0.25" -> key="w=" -> "0.25")
string extractParamValue(const string& paramDesc, const string& keyPrefix) {
    size_t pos = paramDesc.find(keyPrefix);
    if (pos == string::npos) return "";
    pos += keyPrefix.size();
    size_t endPos = paramDesc.find_first_of(" ,;", pos);
    if (endPos == string::npos) return paramDesc.substr(pos);
    return paramDesc.substr(pos, endPos - pos);
}

// Ανακατασκευάζει τα CLI extraArgs από τη μέθοδο και το paramDesc
string reconstructExtraArgs(const string& method, const string& paramDesc) {
    if (method == "exact") {
        return "-exact";
    } else if (method == "lsh") {
        string k = extractParamValue(paramDesc, "k=");
        string L = extractParamValue(paramDesc, "L=");
        string w = extractParamValue(paramDesc, "w=");
        return "-lsh -k " + (k.empty() ? "4" : k) + " -L " + L + " -w " + w;
    } else if (method == "hypercube") {
        string kproj  = extractParamValue(paramDesc, "kproj=");
        string M      = extractParamValue(paramDesc, "M=");
        string probes = extractParamValue(paramDesc, "probes=");
        string w      = extractParamValue(paramDesc, "w=");
        return "-hypercube -kproj " + (kproj.empty() ? "10" : kproj) +
               " -M " + M + " -probes " + probes + " -w " + w;
    } else if (method == "ivfflat") {
        string kc     = extractParamValue(paramDesc, "kclusters=");
        string nprobe = extractParamValue(paramDesc, "nprobe=");
        return "-ivfflat -kclusters " + kc + " -nprobe " + nprobe;
    } else if (method == "ivfpq") {
        string kc     = extractParamValue(paramDesc, "kclusters=");
        string M      = extractParamValue(paramDesc, "M=");
        string nprobe = extractParamValue(paramDesc, "nprobe=");
        string nbits  = extractParamValue(paramDesc, "nbits=");
        return "-ivfpq -kclusters " + kc + " -M " + M + " -nprobe " + nprobe +
               " -nbits " + (nbits.empty() ? "8" : nbits);
    }
    return "";
}

void analyzeExistingCsv(
    const string& csvPath,
    bool printReport,
    RunRecord* outBestExact = nullptr,
    RunRecord* outBestLsh = nullptr,
    RunRecord* outBestCube = nullptr,
    RunRecord* outBestIvfFlat = nullptr,
    RunRecord* outBestIvfPq = nullptr
) {
    ifstream infile(csvPath);
    if (!infile.is_open()) {
        if (printReport) {
            cerr << "[ERROR] Δεν ήταν δυνατή η ανάγνωση του αρχείου: " << csvPath << "\n";
        }
        return;
    }

    vector<RunRecord> exactRuns, lshRuns, cubeRuns, ivfFlatRuns, ivfPqRuns;
    string line;
    bool isHeader = true;

    while (getline(infile, line)) {
        if (trim(line).empty()) continue;
        if (isHeader) {
            isHeader = false;
            continue;
        }

        auto cols = parseCsvLine(line);
        if (cols.size() < 18) continue;

        string setType = cols[0];
        if (setType != "validation") continue; // Η επιλογή υπερπαραμέτρων γίνεται μόνο στο validation set

        RunRecord rec;
        rec.method      = cols[1];
        rec.vocab       = safeStoi(cols[2], 0);
        rec.s           = safeStoi(cols[3], 0);
        rec.paramDesc   = cols[5];
        rec.r5          = safeStod(cols[6], 0.0);
        rec.r10         = safeStod(cols[7], 0.0);
        rec.map10       = safeStod(cols[8], 0.0);
        rec.qtime       = safeStod(cols[9], 1e9);
        rec.fewerThan10 = safeStoi(cols[16], 0);
        rec.w           = extractParamValue(rec.paramDesc, "w=");
        rec.kclusters   = safeStoi(extractParamValue(rec.paramDesc, "kclusters="), 0);
        rec.extraArgs   = reconstructExtraArgs(rec.method, rec.paramDesc);

        if (rec.method == "exact")          exactRuns.push_back(rec);
        else if (rec.method == "lsh")       lshRuns.push_back(rec);
        else if (rec.method == "hypercube") cubeRuns.push_back(rec);
        else if (rec.method == "ivfflat")   ivfFlatRuns.push_back(rec);
        else if (rec.method == "ivfpq")     ivfPqRuns.push_back(rec);
    }

    ofstream bestParamsLog;
    if (printReport) {
        bestParamsLog.open("results/best_params.txt", ios::out | ios::trunc);
    }

    auto processGroup = [&](vector<RunRecord>& runs, const string& title, RunRecord* outPtr) {
        if (runs.empty()) return;
        if (printReport) {
            RunRecord best = selectAndPrintBest(runs, title, bestParamsLog);
            if (outPtr) *outPtr = best;
        } else {
            sort(runs.begin(), runs.end(), isBetterRun);
            if (outPtr) *outPtr = runs[0];
        }
    };

    processGroup(exactRuns,   "PHASE 1 - EXACT SEARCH (Vocab x S)", outBestExact);
    processGroup(lshRuns,     "PHASE 2A - LSH (L x w)", outBestLsh);
    processGroup(cubeRuns,    "PHASE 2B - HYPERCUBE (M x probes)", outBestCube);
    processGroup(ivfFlatRuns, "PHASE 2C - IVFFLAT (kclusters x nprobe)", outBestIvfFlat);
    processGroup(ivfPqRuns,   "PHASE 2D - IVFPQ (M x nprobe)", outBestIvfPq);
}

// ============================================================================
// Κύριο Πρόγραμμα (main)
// ============================================================================

int main(int argc, char* argv[]) {
    string mode = "all";
    if (argc > 1) {
        mode = argv[1];
    }

    if (mode != "all" && mode != "phase1" && mode != "phase2" && mode != "phase3" && mode != "report") {
        cerr << "Χρήση: " << argv[0] << " [all | phase1 | phase2 | phase3 | report]\n";
        return 1;
    }

    // Δημιουργία φακέλου results/
    fs::create_directories("results");
    fs::create_directories("results/validation");
    fs::create_directories("results/test");
    const string csvPath = "results/summary.csv";
    const string bestParamsPath = "results/best_params.txt";

    // Αν το mode είναι "report", αναλύουμε μόνο το υπάρχον CSV και τερματίζουμε
    if (mode == "report") {
        analyzeExistingCsv(csvPath, true);
        return 0;
    }

    // Προετοιμασία αρχείου CSV
    bool csvExists = fs::exists(csvPath) && fs::file_size(csvPath) > 0;
    bool overwriteCsv = (mode == "all" || mode == "phase1" || !csvExists);

    ofstream csvFile;
    if (overwriteCsv) {
        csvFile.open(csvPath, ios::out | ios::trunc);
        csvFile << "Set,Method,Vocab,S,D,Parameters,"
                << "Overall_R@5,Overall_R@10,Overall_mAP@10,Avg_Query_Time_ms,"
                << "Illum_R@5,Illum_R@10,Illum_mAP@10,"
                << "View_R@5,View_R@10,View_mAP@10,"
                << "Queries_Under_10_Results,Output_File\n";
        csvFile.flush();
    } else {
        csvFile.open(csvPath, ios::out | ios::app);
    }

    if (!csvFile.is_open()) {
        cerr << "[ERROR] Αδυναμία ανοίγματος του αρχείου " << csvPath << " για εγγραφή.\n";
        return 1;
    }

    // Προετοιμασία αρχείου best_params.txt
    ofstream bestParamsLog;
    if (mode == "all" || mode == "phase1") {
        bestParamsLog.open(bestParamsPath, ios::out | ios::trunc);
    } else {
        bestParamsLog.open(bestParamsPath, ios::out | ios::app);
    }

    // Προεπιλεγμένες (fallback) τιμές σε περίπτωση μεμονωμένης εκτέλεσης phase2/phase3 χωρίς προηγούμενο CSV
    int bestVocab = 256;
    int bestS = 500;
    string bestW = "0.1";
    int bestKClusters = 12;

    RunRecord bestExactRec, bestLshRec, bestCubeRec, bestIvfFlatRec, bestIvfPqRec;
    bestExactRec.extraArgs   = "-exact";
    bestExactRec.paramDesc   = "exact";
    bestLshRec.extraArgs     = "-lsh -k 4 -L 8 -w 0.1";
    bestLshRec.paramDesc     = "k=4 L=8 w=0.1";
    bestCubeRec.extraArgs    = "-hypercube -kproj 10 -M 250 -probes 10 -w 0.1";
    bestCubeRec.paramDesc    = "kproj=10 M=250 probes=10 w=0.1";
    bestIvfFlatRec.extraArgs = "-ivfflat -kclusters 12 -nprobe 4";
    bestIvfFlatRec.paramDesc = "kclusters=12 nprobe=4";
    bestIvfPqRec.extraArgs   = "-ivfpq -kclusters 12 -M 16 -nprobe 4 -nbits 8";
    bestIvfPqRec.paramDesc   = "kclusters=12 M=16 nprobe=4 nbits=8";

    // Αν τρέχουμε μεμονωμένα phase2 ή phase3, ανακτούμε αυτόματα τις βέλτιστες παραμέτρους από το υπάρχον CSV
    if (mode == "phase2" || mode == "phase3") {
        RunRecord csvExact, csvLsh, csvCube, csvIvfFlat, csvIvfPq;
        analyzeExistingCsv(csvPath, false, &csvExact, &csvLsh, &csvCube, &csvIvfFlat, &csvIvfPq);
        if (csvExact.vocab > 0 && csvExact.s > 0) {
            bestExactRec = csvExact;
            bestVocab = csvExact.vocab;
            bestS = csvExact.s;
        }
        if (!csvLsh.extraArgs.empty()) {
            bestLshRec = csvLsh;
            if (!csvLsh.w.empty()) bestW = csvLsh.w;
        }
        if (!csvCube.extraArgs.empty()) {
            bestCubeRec = csvCube;
        }
        if (!csvIvfFlat.extraArgs.empty()) {
            bestIvfFlatRec = csvIvfFlat;
            if (csvIvfFlat.kclusters > 0) bestKClusters = csvIvfFlat.kclusters;
        }
        if (!csvIvfPq.extraArgs.empty()) {
            bestIvfPqRec = csvIvfPq;
        }
    }

    const int valD = 1000;

    // ========================================================================
    // ΦΑΣΗ 1: Exact Search - 2D Grid Search (Vocab x S) στο validation set
    // ========================================================================
    if (mode == "all" || mode == "phase1") {
        cout << "\n>>> ΕΚΚΙΝΗΣΗ ΦΑΣΗΣ 1: Exact Search (Vocab x S) στο validation set (D=1000)...\n";
        vector<int> vocabs = {64, 128, 256, 512, 1024};
        vector<int> sValues = {100, 250, 500, 1000, 2000};
        vector<RunRecord> exactRuns;

        for (int v : vocabs) {
            for (int s : sValues) {
                string outFile = "results/validation/val_exact_v" + to_string(v) + "_s" + to_string(s) + ".txt";
                string paramDesc = "exact";
                string extraArgs = "-exact";

                RunRecord rec = runExperiment(
                    "validation", "exact", v, s, valD,
                    paramDesc, extraArgs, outFile, csvFile
                );
                exactRuns.push_back(rec);
            }
        }

        bestExactRec = selectAndPrintBest(exactRuns, "PHASE 1 - EXACT SEARCH (Vocab x S)", bestParamsLog);
        bestVocab = bestExactRec.vocab;
        bestS = bestExactRec.s;
    }

    // ========================================================================
    // ΦΑΣΗ 2: Προσεγγιστικές Μέθοδοι - 2D Grid Search στο validation set
    // ========================================================================
    if (mode == "all" || mode == "phase2") {
        cout << "\n>>> ΕΚΚΙΝΗΣΗ ΦΑΣΗΣ 2: Προσεγγιστικές Μέθοδοι με κλειδωμένα Vocab="
                  << bestVocab << ", S=" << bestS << " (validation, D=1000)...\n";

        // --------------------------------------------------------------------
        // 2A. LSH (L x w) με σταθερό k = 4
        // --------------------------------------------------------------------
        {
            const int k = 4;
            vector<int> lValues = {3, 5, 8, 12, 16};
            vector<string> wValues = {"0.02", "0.05", "0.1", "0.25", "0.5"};
            vector<RunRecord> lshRuns;

            for (int L : lValues) {
                for (const string& w : wValues) {
                    string outFile = "results/validation/val_lsh_v" + to_string(bestVocab) +
                                          "_s" + to_string(bestS) +
                                          "_k" + to_string(k) +
                                          "_L" + to_string(L) +
                                          "_w" + w + ".txt";
                    string paramDesc = "k=" + to_string(k) + " L=" + to_string(L) + " w=" + w;
                    string extraArgs = "-lsh -k " + to_string(k) + " -L " + to_string(L) + " -w " + w;

                    RunRecord rec = runExperiment(
                        "validation", "lsh", bestVocab, bestS, valD,
                        paramDesc, extraArgs, outFile, csvFile, w, 0
                    );
                    lshRuns.push_back(rec);
                }
            }

            bestLshRec = selectAndPrintBest(lshRuns, "PHASE 2A - LSH (L x w, k=4)", bestParamsLog);
            bestW = bestLshRec.w;
        }

        // --------------------------------------------------------------------
        // 2B. Hypercube (M x probes) με σταθερό kproj = 10 και w = bestW
        // --------------------------------------------------------------------
        {
            const int kproj = 10;
            vector<int> mValues = {50, 100, 250, 500, 1000};
            vector<int> probeValues = {2, 6, 10, 20, 40};
            vector<RunRecord> cubeRuns;

            for (int M : mValues) {
                for (int probes : probeValues) {
                    string outFile = "results/validation/val_hypercube_v" + to_string(bestVocab) +
                                          "_s" + to_string(bestS) +
                                          "_kproj" + to_string(kproj) +
                                          "_M" + to_string(M) +
                                          "_probes" + to_string(probes) +
                                          "_w" + bestW + ".txt";
                    string paramDesc = "kproj=" + to_string(kproj) +
                                            " M=" + to_string(M) +
                                            " probes=" + to_string(probes) +
                                            " w=" + bestW;
                    string extraArgs = "-hypercube -kproj " + to_string(kproj) +
                                            " -M " + to_string(M) +
                                            " -probes " + to_string(probes) +
                                            " -w " + bestW;

                    RunRecord rec = runExperiment(
                        "validation", "hypercube", bestVocab, bestS, valD,
                        paramDesc, extraArgs, outFile, csvFile, bestW, 0
                    );
                    cubeRuns.push_back(rec);
                }
            }

            bestCubeRec = selectAndPrintBest(cubeRuns, "PHASE 2B - HYPERCUBE (M x probes, kproj=10, w=" + bestW + ")", bestParamsLog);
        }

        // --------------------------------------------------------------------
        // 2C. IVFFlat (kclusters x nprobe)
        // --------------------------------------------------------------------
        {
            vector<int> kcValues = {5, 8, 12, 16, 24};
            vector<int> nprobeValues = {1, 2, 4, 8, 16};
            vector<RunRecord> ivfFlatRuns;

            for (int kc : kcValues) {
                for (int np : nprobeValues) {
                    string outFile = "results/validation/val_ivfflat_v" + to_string(bestVocab) +
                                          "_s" + to_string(bestS) +
                                          "_kc" + to_string(kc) +
                                          "_np" + to_string(np) + ".txt";
                    string paramDesc = "kclusters=" + to_string(kc) + " nprobe=" + to_string(np);
                    string extraArgs = "-ivfflat -kclusters " + to_string(kc) + " -nprobe " + to_string(np);

                    RunRecord rec = runExperiment(
                        "validation", "ivfflat", bestVocab, bestS, valD,
                        paramDesc, extraArgs, outFile, csvFile, "", kc
                    );
                    ivfFlatRuns.push_back(rec);
                }
            }

            bestIvfFlatRec = selectAndPrintBest(ivfFlatRuns, "PHASE 2C - IVFFLAT (kclusters x nprobe)", bestParamsLog);
            bestKClusters = bestIvfFlatRec.kclusters;
        }

        // --------------------------------------------------------------------
        // 2D. IVFPQ (M x nprobe) με kclusters = bestKClusters και nbits = 8
        // --------------------------------------------------------------------
        {
            const int nbits = 8;
            vector<int> mValues = {4, 8, 16, 32, 64};
            vector<int> nprobeValues = {1, 2, 4, 8, 16};
            vector<RunRecord> ivfPqRuns;

            for (int M : mValues) {
                if (bestVocab % M != 0) {
                    cout << "[SKIP] Παράλειψη IVFPQ με M=" << M
                              << " διότι το bestVocab (" << bestVocab << ") δεν διαιρείται ακριβώς με το M.\n";
                    continue;
                }
                for (int np : nprobeValues) {
                    string outFile = "results/validation/val_ivfpq_v" + to_string(bestVocab) +
                                          "_s" + to_string(bestS) +
                                          "_kc" + to_string(bestKClusters) +
                                          "_M" + to_string(M) +
                                          "_np" + to_string(np) +
                                          "_nb" + to_string(nbits) + ".txt";
                    string paramDesc = "kclusters=" + to_string(bestKClusters) +
                                            " M=" + to_string(M) +
                                            " nprobe=" + to_string(np) +
                                            " nbits=" + to_string(nbits);
                    string extraArgs = "-ivfpq -kclusters " + to_string(bestKClusters) +
                                            " -M " + to_string(M) +
                                            " -nprobe " + to_string(np) +
                                            " -nbits " + to_string(nbits);

                    RunRecord rec = runExperiment(
                        "validation", "ivfpq", bestVocab, bestS, valD,
                        paramDesc, extraArgs, outFile, csvFile, "", bestKClusters
                    );
                    ivfPqRuns.push_back(rec);
                }
            }

            bestIvfPqRec = selectAndPrintBest(
                ivfPqRuns,
                "PHASE 2D - IVFPQ (M x nprobe, kclusters=" + to_string(bestKClusters) + ", nbits=8)",
                bestParamsLog
            );
        }
    }

    // ========================================================================
    // ΦΑΣΗ 3: Τελική Αξιολόγηση στο test set για D in {1000, 5000, 10000, 25000}
    // ========================================================================
    if (mode == "all" || mode == "phase3") {
        cout << "\n>>> ΕΚΚΙΝΗΣΗ ΦΑΣΗΣ 3: Τελική Αξιολόγηση στο test set με Vocab="
                  << bestVocab << ", S=" << bestS << "...\n";

        vector<int> testDs = {1000, 5000, 10000, 25000};

        for (int D : testDs) {
            // 1. Exact
            runExperiment(
                "test", "exact", bestVocab, bestS, D,
                bestExactRec.paramDesc, bestExactRec.extraArgs,
                "results/test/test_exact_D" + to_string(D) + ".txt", csvFile
            );

            // 2. LSH
            runExperiment(
                "test", "lsh", bestVocab, bestS, D,
                bestLshRec.paramDesc, bestLshRec.extraArgs,
                "results/test/test_lsh_D" + to_string(D) + ".txt", csvFile
            );

            // 3. Hypercube
            runExperiment(
                "test", "hypercube", bestVocab, bestS, D,
                bestCubeRec.paramDesc, bestCubeRec.extraArgs,
                "results/test/test_hypercube_D" + to_string(D) + ".txt", csvFile
            );

            // 4. IVFFlat
            runExperiment(
                "test", "ivfflat", bestVocab, bestS, D,
                bestIvfFlatRec.paramDesc, bestIvfFlatRec.extraArgs,
                "results/test/test_ivfflat_D" + to_string(D) + ".txt", csvFile
            );

            // 5. IVFPQ
            runExperiment(
                "test", "ivfpq", bestVocab, bestS, D,
                bestIvfPqRec.paramDesc, bestIvfPqRec.extraArgs,
                "results/test/test_ivfpq_D" + to_string(D) + ".txt", csvFile
            );
        }
    }

    cout << "\n[DONE] Η εκτέλεση ολοκληρώθηκε επιτυχώς.\n"
              << " - Συγκεντρωτικό CSV: " << csvPath << "\n"
              << " - Βέλτιστες παράμετροι: " << bestParamsPath << "\n";

    return 0;
}