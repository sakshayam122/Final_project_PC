#include "common.h"
#include <algorithm>
#include <cmath>
#include <fstream>
#include <iomanip>
#include <iostream>
#include <map>
#include <random>
#include <sstream>
#include <stdexcept>

using namespace std;

namespace {
struct BenchmarkResult { int id; double ms; };
#ifdef USE_CUDA
constexpr const char* transfer_header = "problem,phase,n,trial,operations,copy_ms";
#endif
constexpr const char* overhead_header = "problem,profile_ms,lookup_ms,load_ms,fixed_id,cuda_id";
constexpr const char* trials_header = "problem,phase,n,id,method,threads,block,trial,operations,ms,kernel_ms,valid";
constexpr const char* summary_header =
    "problem,phase,n,id,method,threads,block,ms,min_ms,max_ms,kernel_ms,speedup,efficiency_pct,valid";
constexpr const char* evaluation_header =
    "problem,n,nearest,selected_id,best_id,selected_ms,best_ms,hit,ratio,loss_pct,distance,extrapolated";
constexpr const char* costs_header = "problem,n,baseline,id,fixed_ms,savings_ms,recover,strict";

// When evaluating again, keep the original training rows only.
ofstream output(const string& file, const string& header, bool keep_training = false) {
    string rows;
    if (keep_training) {
        ifstream in(dir + file);
        string line;
        if (!getline(in, line) || line != header) throw runtime_error("Bad or missing " + file);
        while (getline(in, line))
            if (line.find(",profile,") != string::npos) rows += line + '\n';
        if (!in.eof() || rows.empty()) throw runtime_error("Missing profile data in " + file);
    }
    ofstream out(dir + file);
    out.exceptions(ios::badbit | ios::failbit);
    out << setprecision(17) << header << '\n' << rows;
    return out;
}

string profile_bytes() {
    ifstream in(dir + "profiles.csv", ios::binary);
    if (!in) throw runtime_error("Missing profiles.csv. Run profile first.");
    ostringstream text;
    text << in.rdbuf();
    return text.str();
}

void prefix(ostream& out, Algorithm a, const string& phase, int n, Configuration c) {
    out << name(a) << ',' << phase << ',' << n << ',' << c.id << ',' << name(c.method) << ',';
    if (c.threads) out << c.threads;
    out << ',';
    if (c.block) out << c.block;
    out << ',';
}

struct Samples {
    vector<double> host, kernel;
};

using Medians = map<int, double>;

BenchmarkResult winner(const Medians& times) {
    BenchmarkResult best{-1, INFINITY};
    // The ordered map visits IDs from low to high, so the first exact tie wins.
    for (auto [id, ms] : times)
        if (id != scaling_id && ms < best.ms) best = {id, ms};
    return best;
}

Medians sweep(Algorithm a, int n, const string& phase, mt19937& rng,
              ofstream& trials, ofstream& summary) {
    Problem p = prepare(a, n, true);
    vector<Configuration> order;
    for (auto c : configs)
        if (exclusion(a, c).empty()) order.push_back(c);
    shuffle(order.begin(), order.end(), rng);

    Samples samples[scaling_id + 1];
    Medians median;
    int count = batch_size(n);
    for (auto c : order) {
        auto& batch = samples[c.id];
        fill(p.out.begin(),p.out.end(),NAN);
        for (int i = 0; i < warmups; ++i) execute(p, c, count);
        for (int i = 0; i < repeats; ++i) {
            auto t = execute(p, c, count);
            if (!isfinite(t.ms) || t.ms <= 0 ||
                (c.block && (!isfinite(t.kernel_ms) || t.kernel_ms <= 0)))
                throw runtime_error("Invalid timing. Check timer resolution.");
            batch.host.push_back(t.ms);
            if (c.block) batch.kernel.push_back(t.kernel_ms);
        }
        verify(p, c, phase);
        for (int i = 0; i < repeats; ++i) {
            prefix(trials, a, phase, n, c);
            trials << i+1 << ',' << count << ',' << batch.host[i] << ',';
            if (c.block) trials << batch.kernel[i];
            trials << ",1\n";
        }
        sort(batch.host.begin(), batch.host.end());
        sort(batch.kernel.begin(), batch.kernel.end());
        median[c.id] = batch.host[repeats/2];
    }
    for (auto c : order) {
        auto& batch = samples[c.id];
        double speedup = median.at(0) / median.at(c.id);
        prefix(summary, a, phase, n, c);
        summary << median.at(c.id) << ',' << batch.host.front() << ',' << batch.host.back() << ',';
        if (c.block) summary << batch.kernel[repeats/2];
        summary << ',' << speedup << ',';
        if (c.method == Method::OpenMP) summary << 100 * speedup / c.threads;
        summary << ",1\n";
    }
#ifdef USE_CUDA
    // Run after ranking measurements so the diagnostic cannot change the winners.
    ofstream copies(dir + "transfers.csv", ios::app);
    copies.exceptions(ios::failbit | ios::badbit);
    for (int i = 0; i < warmups; ++i) gpu_copy_ms(p, count);
    for (int i = 1; i <= repeats; ++i) {
        double ms = gpu_copy_ms(p, count);
        if (p.out != p.a || !isfinite(ms) || ms <= 0) throw runtime_error("Invalid CUDA copy");
        copies << name(a) << ',' << phase << ',' << n << ',' << i << ',' << count
               << ',' << setprecision(17) << ms << '\n';
    }
#endif
    trials.flush();
    summary.flush();
    return median;
}

void check_split() {
    for (auto a : problems) {
        auto train = sizes(a, true);
        for (int n : sizes(a, false))
            if (find(train.begin(), train.end(), n) != train.end())
                throw logic_error("Training and evaluation sizes overlap");
    }
}

double lookup_cost(const vector<ProfileEntry>& table, Algorithm a) {
    auto queries = sizes(a, false);
    constexpr int passes = 100000;
    unsigned checksum = 0;
    double start = wall_seconds();
    for (int i = 0; i < passes; ++i)
        for (int n : queries) checksum += nearest(table, a, n).id;
    double elapsed = wall_seconds() - start;
    cout << name(a) << " lookup checksum " << checksum << '\n';
    return elapsed * 1000 / (passes * queries.size());
}

struct Overhead { double profile_ms, lookup_ms, load_ms; int fixed_id, cuda_id; };

map<Algorithm, Overhead> load_costs() {
    ifstream in(dir + "overhead.csv");
    string line;
    if (!getline(in, line) || line != overhead_header)
        throw runtime_error("Bad overhead header. Run profile first.");
    map<Algorithm, Overhead> data;
    for (auto a : problems) {
        if (!getline(in, line)) throw runtime_error("Missing overhead row");
        istringstream row(line);
        string problem;
        auto& d = data[a];
        if (!getline(row, problem, ',') || problem != name(a) ||
            !(row >> d.profile_ms) || row.get() != ',' ||
            !(row >> d.lookup_ms) || row.get() != ',' ||
            !(row >> d.load_ms) || row.get() != ',' ||
            !(row >> d.fixed_id) || row.get() != ',' ||
            !(row >> d.cuda_id) || !row.eof())
            throw runtime_error("Malformed overhead row for " + problem);
        if (d.profile_ms <= 0 || d.lookup_ms <= 0 || d.load_ms <= 0)
            throw runtime_error("Invalid overhead timing");
        if (d.fixed_id < 0 || d.fixed_id >= scaling_id || !exclusion(a, configs[d.fixed_id]).empty())
            throw runtime_error("Unavailable fixed method");
        if (d.cuda_id != -1 && (d.cuda_id < 4 || d.cuda_id > 9 || !exclusion(a, configs[d.cuda_id]).empty()))
            throw runtime_error("Unavailable CUDA baseline");
    }
    return data;
}
} // namespace

void profile() {
    check_split();
    mt19937 rng(42);
    auto profiles = output("profiles.csv", profile_header);
#ifdef USE_CUDA
    output("transfers.csv", transfer_header);
#endif
    auto trials = output("trials.csv", trials_header);
    auto summary = output("benchmarks.csv", summary_header);
    auto overhead = output("overhead.csv", overhead_header);
    output("evaluation.csv", evaluation_header);
    output("costs.csv", costs_header);
    map<Algorithm, Overhead> data;
    for (auto a : problems) {
        double start = wall_seconds();
        Medians regret, cuda_regret;
        for (int n : sizes(a, true)) {
            auto times = sweep(a, n, "profile", rng, trials, summary);
            auto best = winner(times);
            // Minimizing the sum also minimizes the mean over these same sizes.
            for (auto [id, ms] : times) regret[id] += ms / best.ms;
            Medians gpu;
            for (auto [id, ms] : times) if (configs[id].block) gpu[id] = ms;
            auto fastest_gpu = winner(gpu);
            for (auto [id, ms] : gpu) cuda_regret[id] += ms / fastest_gpu.ms;
            profiles << name(a) << ',' << n << ',' << best.id << ',' << best.ms << ',' << hardware_key << endl;
            cout << "profile " << name(a) << " n=" << n << " best ID " << best.id
                 << " at " << best.ms << " ms" << endl;
        }
        data[a].fixed_id = winner(regret).id;
        data[a].cuda_id = winner(cuda_regret).id; // -1 when CUDA is unavailable
        data[a].profile_ms = 1000 * (wall_seconds() - start);
    }
    profiles.close();
    double start = wall_seconds();
    auto table = load_profiles(dir + "profiles.csv", hardware_key);
    double load_ms = 1000 * (wall_seconds() - start);
    for (auto a : problems) {
        auto d = data.at(a);
        overhead << name(a) << ',' << d.profile_ms << ',' << lookup_cost(table, a)
                 << ',' << load_ms << ',' << d.fixed_id << ',' << d.cuda_id << endl;
    }
}

void evaluate() {
    check_split();
    mt19937 rng(43);
    const string before = profile_bytes();
    const auto table = load_profiles(dir + "profiles.csv", hardware_key);
    for (auto row : table)
        if (!exclusion(row.algorithm, configs[row.id]).empty())
            throw runtime_error("Unavailable profile configuration. Run profile again.");
    const auto data = load_costs();
    start_checks("evaluate");
#ifdef USE_CUDA
    output("transfers.csv", transfer_header, true);
#endif
    auto trials = output("trials.csv", trials_header, true);
    auto summary = output("benchmarks.csv", summary_header, true);
    auto eval = output("evaluation.csv", evaluation_header);
    auto costs = output("costs.csv", costs_header);
    for (auto a : problems) {
        auto train = sizes(a, true);
        auto d = data.at(a);
        for (int n : sizes(a, false)) {
            auto choice = nearest(table, a, n);
            cout << "evaluate " << name(a) << " n=" << n << " nearest=" << choice.n
                 << " selected ID " << choice.id << endl;
            auto times = sweep(a, n, "evaluate", rng, trials, summary);
            auto best = winner(times);
            double selected = times.at(choice.id);
            double ratio = selected / best.ms;
            bool outside = n < train.front() || n > train.back();
            eval << name(a) << ',' << n << ',' << choice.n << ',' << choice.id << ','
                 << best.id << ',' << selected << ',' << best.ms << ',' << (choice.id == best.id)
                 << ',' << ratio << ',' << 100*(ratio-1) << ',' << double(abs(n-choice.n))/n
                 << ',' << outside << endl;
            cout << "  best ID " << best.id << ", loss " << 100*(ratio-1) << "%\n";
            const pair<const char*, int> baselines[] = {
                {"serial", 0}, {"omp2", 1}, {"cuda", d.cuda_id},
                {"omp4", 2}, {"global16", 5}, {"trained", d.fixed_id}
            };
            for (auto [label, id] : baselines) {
                if (!times.count(id)) continue;
                double fixed = times.at(id);
                auto p = payback(d.profile_ms, fixed, selected, d.lookup_ms);
                costs << name(a) << ',' << n << ',' << label << ',' << id << ',' << fixed << ',' << p.savings << ',';
                if (p.savings > 0) costs << p.recover << ',' << p.strict;
                else costs << ',';
                costs << '\n';
            }
        }
    }
    costs.close();
    if (before != profile_bytes()) throw runtime_error("Profile changed during evaluation");
    cout << "Evaluation complete. Profile unchanged.\n";
}
