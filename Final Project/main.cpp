#include "common.h"
#include <omp.h>
#include <algorithm>
#include <charconv>
#include <cmath>
#include <cstdint>
#include <filesystem>
#include <fstream>
#include <iomanip>
#include <iostream>
#include <random>
#include <sstream>
#include <stdexcept>
#ifdef _WIN32
#ifndef NOMINMAX
#define NOMINMAX
#endif
#include <windows.h>
#else
#include <sched.h>
#endif

using namespace std;
constexpr auto matrix = Algorithm::Matrix, image = Algorithm::Convolution;
string hardware_key;
static string hardware;
static string reasons[2][scaling_id + 1];
static ofstream checks;

const string& exclusion(Algorithm a, Configuration c) {
    return reasons[static_cast<int>(a)][c.id];
}

static string check_team(int threads, ostream& info) {
    if (threads > min(omp_get_thread_limit(), omp_get_num_procs())) return "CPU allocation";
    int actual = 0;
    #pragma omp parallel num_threads(threads)
    {
        #pragma omp master
        actual = omp_get_num_threads();
    }
    info << "\nOpenMP requested " << threads << " actual " << actual;
    return actual == threads ? "" : "OpenMP team mismatch";
}

#define STR_IMPL(x) #x
#define STR(x) STR_IMPL(x)
static void initialize() {
    omp_set_dynamic(0);
    ostringstream info;
#ifdef _WIN32
    char model[256] = {};
    DWORD len = sizeof model;
    RegGetValueA(HKEY_LOCAL_MACHINE, "HARDWARE\\DESCRIPTION\\System\\CentralProcessor\\0",
        "ProcessorNameString", RRF_RT_REG_SZ, nullptr, model, &len);
    DWORD_PTR mask = 0, systemMask = 0;
    GetProcessAffinityMask(GetCurrentProcess(), &mask, &systemMask);
    info << model << " Windows affinity mask " << mask;
#else
    ifstream cpu("/proc/cpuinfo");
    string line;
    while (getline(cpu, line)) {
        if (line.find("model name") == 0) {
            info << line;
            break;
        }
    }
    cpu_set_t mask;
    if (sched_getaffinity(0, sizeof mask, &mask) == 0) {
        info << " CPUs";
        for (int i = 0; i < CPU_SETSIZE; i++) if (CPU_ISSET(i, &mask)) info << " " << i;
    }
#endif
    info << "\nGCC " << __VERSION__ << " -O3 -std=c++17 -fopenmp OpenMP " << _OPENMP << " steady_clock"
         << "\nlogical CPUs " << omp_get_num_procs() << " thread limit " << omp_get_thread_limit();
#ifdef USE_CUDA
    info << "\nCUDA -arch=" STR(ARCH_NAME) " " << gpu_info();
#else
    info << "\nCPU only";
#endif
    for (auto c : configs) {
        string reason;
        if (c.method == Method::OpenMP) reason = check_team(c.threads, info);
        for (auto a : problems) {
            if (c.block) {
#ifdef USE_CUDA
                reason = gpu_exclusion(a, c);
#else
                reason = "CPU build";
#endif
            }
            reasons[static_cast<int>(a)][c.id] = reason;
        }
    }
    hardware = info.str();
    // Stable FNV-1a identifier. Bump protocol version when changing measured code.
    uint64_t hash = 14695981039346656037ULL;
    for (unsigned char ch : "adaptive-v2 "+hardware) hash = (hash^ch)*1099511628211ULL;
    hardware_key = to_string(hash);
    cout << dir << " hardware/build " << hardware_key << endl;
}

static void log_hardware() {
    ofstream log, excluded;
    log.exceptions(ios::failbit|ios::badbit);
    excluded.exceptions(ios::failbit|ios::badbit);
    log.open(dir+"hardware.txt");
    log << hardware << "\nkey " << hardware_key << "\n";
    excluded.open(dir+"exclusions.txt");
    for (auto a : problems) for (auto c : configs)
        if (!exclusion(a, c).empty()) excluded << name(a) << " " << c.id << " " << exclusion(a, c) << "\n";
}

Problem prepare(Algorithm a, int n, bool ref) {
    // Bound working storage before allocation, including a potential reference.
    if (n <= 0 || n > 16384) throw invalid_argument("Side must be 1..16384 (host memory guard)");
    size_t count = size_t(n) * n;
    Problem p{a, n, vector<float>(count), {}, vector<float>(count), {}};
    if (a == matrix) p.b.resize(count);
    mt19937 rng(42);
    for (auto* data : {&p.a, &p.b})
        for (float& value : *data) value = float(rng() >> 8) / 16777216.f;

    if (ref) {
        p.reference.resize(count);
        auto compute = a == matrix ? matrix_cpu : convolution_cpu;
        compute(p.a.data(), p.b.data(), p.reference.data(), n, 0);
#ifdef USE_CUDA
        gpu_prepare(a, n);
#endif
    }
    return p;
}

Timing execute(Problem& p, Configuration c, int count) {
#ifdef USE_CUDA
    if (c.block) {
        Timing sum{};
        for (int i = 0; i < count; i++) {
            // Each operation includes both copies. Event queries stay outside host timing.
            auto t = gpu_execute(p, c);
            sum.ms += t.ms;
            sum.kernel_ms += t.kernel_ms;
        }
        return {sum.ms/count, sum.kernel_ms/count};
    }
#endif
    if (c.block) throw runtime_error("CUDA unavailable");
    auto compute = p.algorithm == matrix ? matrix_cpu : convolution_cpu;
    double begin = wall_seconds();
    for (int i = 0; i < count; i++) {
        int actual = compute(p.a.data(), p.b.data(), p.out.data(), p.n, c.id == 0 ? 0 : c.threads);
        if (actual != c.threads) throw runtime_error("Unexpected OpenMP team size");
        // Keep each result observable even when the next call overwrites it.
        volatile float sample = p.out[0];
        (void)sample;
    }
    return {1000*(wall_seconds()-begin)/count, -1};
}

void start_checks(const string& phase) {
    if (checks.is_open()) checks.close();
    string path = dir + (phase == "small" ? "correctness_small.csv" : "correctness.csv");
    string line;
    ifstream old(path);
    // Retain rows from phases that are not being replaced.
    vector<string> keep;
    getline(old, line);
    while (getline(old, line)) {
        bool test = line.find(",test,") != string::npos;
        bool eval = line.find(",evaluate,") != string::npos;
        if ((phase == "test" && !test) || (phase == "profile" && test) ||
           (phase == "evaluate" && !eval)) keep.push_back(line);
    }
    old.close();
    checks.exceptions(ios::failbit|ios::badbit);
    checks.open(path);
    checks << "problem,phase,n,id,valid,max_error,first_failure\n" << setprecision(17);
    for (auto& row : keep) checks << row << "\n";
}

void verify(const Problem& p, Configuration c, const string& phase) {
    double worst = 0;
    int first = -1;
    for (size_t i = 0; i < p.out.size(); i++) {
        double ref = p.reference[i], error = abs(double(p.out[i])-ref);
        if (!isfinite(error)) error = INFINITY;
        worst = max(worst, error);
        if (first < 0 && (!isfinite(error) || error > 1e-4+1e-4*abs(ref))) first = int(i);
    }
    checks << name(p.algorithm) << "," << phase << "," << p.n << "," << c.id << "," << (first < 0) << "," << worst << ",";
    if (first >= 0) checks << first;
    checks << endl;
    if (first >= 0) throw runtime_error("Wrong output at index "+to_string(first)+" for ID "+to_string(c.id));
}

static void pgm(string file, const vector<float>& data, int n) {
    ofstream out;
    out.exceptions(ios::failbit|ios::badbit);
    out.open(dir+file, ios::binary);
    out << "P5\n" << n << " " << n << "\n255\n";
    for (float value : data) out.put(static_cast<unsigned char>(round(255*value)));
}

static void test(bool small) {
    test_selector();
    cout << "PASS selector and break-even checks" << endl;
    for (auto a : problems) for (int n : {2, 3, 4, 5, 6, 8, 12, 16, 17, 31, 32, 33, 127, 1003}) {
        if (small && n > 33) continue;
        auto p = prepare(a, n, true);
        if (a == matrix && n == 2) {
            p.a = {1, 2, 3, 4}; p.b = {5, 6, 7, 8}; p.reference = {19, 22, 43, 50};
        } else if (a == matrix && n == 3) {
            p.b = {1, 0, 0, 0, 1, 0, 0, 0, 1}; p.reference = p.a;
        } else if (a == image && n == 3) {
            p.a.assign(9, 1); p.reference = {9, 12, 9, 12, 16, 12, 9, 12, 9};
            for (float& v : p.reference) v /= 16;
        } else if (a == image && n == 5) {
            p.a.assign(25, 0); p.a[12] = 1;
            p.reference = {0, 0, 0, 0, 0, 0, 1, 2, 1, 0, 0, 2, 4, 2, 0, 0, 1, 2, 1, 0, 0, 0, 0, 0, 0};
            for (float& v : p.reference) v /= 16;
        }
        int count = 0;
        for (auto c : configs) {
            if (!exclusion(a, c).empty()) continue;
            fill(p.out.begin(), p.out.end(), NAN);
#ifdef USE_CUDA
            if (c.block) gpu_poison(p.out.size());
#endif
            execute(p, c);
            verify(p, c, "test");
            ++count;
        }
        if (a == image && n == 127) {
            pgm("original.pgm", p.a, n);
            pgm("blurred.pgm", p.out, n);
        }
        cout << "PASS " << name(a) << " N=" << n << " configurations=" << count << endl;
    }
}

static void run(string problem, string side) {
    Algorithm a;
    if (problem == "matrix") a = matrix;
    else if (problem == "convolution") a = image;
    else throw invalid_argument("Unknown problem");
    int n = 0;
    auto parsed = from_chars(side.data(), side.data()+side.size(), n);
    if (parsed.ec != errc{} || parsed.ptr != side.data()+side.size() || n < 1 || n > 16384)
        throw invalid_argument("Expected integer side 1..16384");
    auto table = load_profiles(dir+"profiles.csv", hardware_key);
    for (auto entry : table) if (!exclusion(entry.algorithm, configs[entry.id]).empty())
        throw runtime_error("Unsupported profile configuration");
    auto choice = nearest(table, a, n);
    auto c = configs[choice.id];
    auto p = prepare(a, n, false);
#ifdef USE_CUDA
    if (c.block) gpu_prepare(a, n);
#endif
    auto timing = execute(p, c);
    double sum = 0;
    for (float v : p.out) sum += v;
    if (!isfinite(sum)) throw runtime_error("Nonfinite checksum");
    cout << problem << " N=" << n << " nearest=" << choice.n << " ID=" << c.id << " " << name(c.method)
         << (c.block ? " block side=" : " threads=") << (c.block ? c.block : c.threads)
         << " time=" << timing.ms << " ms checksum=" << setprecision(14) << sum << endl;
}

static void command(const vector<string>& args) {
    if (args.size() == 3 && args[0] == "run") return run(args[1], args[2]);
    if (args.size() != 1) throw invalid_argument("Use test, profile, run PROBLEM N, evaluate or all");
    const string& op = args[0];
    bool tests = op == "test" || op == "small" || op == "all";
    bool training = op == "profile" || op == "all";
    bool evaluation = op == "evaluate" || op == "all";
    if (!tests && !training && !evaluation) throw invalid_argument("Unknown command");
    if (tests) {
        start_checks(op == "small" ? "small" : "test");
        test(op == "small");
    }
    if (training) {
        log_hardware();
        start_checks("profile");
        profile();
    }
    if (evaluation) evaluate();
}

int main(int argc, char** argv) {
    try {
        filesystem::create_directories(dir);
        initialize();
        if (argc > 1) command(vector<string>(argv+1, argv+argc));
        else {
            string line;
            while (cout << "test | profile | run matrix N | run convolution N | evaluate | all | quit\n> "
                  && getline(cin, line) && line != "quit") {
                istringstream input(line);
                vector<string> args;
                while (input >> line) args.push_back(line);
                try { command(args); }
                catch (const invalid_argument& e) { cerr << e.what() << endl; }
            }
        }
#ifdef USE_CUDA
        gpu_release();
#endif
    } catch (const exception& e) {
        cerr << "Error: " << e.what() << endl;
        return 1;
    }
}
