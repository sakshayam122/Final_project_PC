#include "common.h"
#include <algorithm>
#include <cmath>
#include <fstream>
#include <sstream>
#include <stdexcept>

using namespace std;

ProfileEntry nearest(const vector<ProfileEntry>& table, Algorithm a, int n) {
    if (n <= 0) throw invalid_argument("Expected a positive side length");
    // Search only this workload. At a midpoint the smaller side wins.
    const ProfileEntry* best = nullptr;
    for (const auto& row : table) {
        if (row.algorithm != a) continue;
        int distance = abs(n - row.n);
        if (!best || distance < abs(n - best->n) ||
            (distance == abs(n - best->n) && row.n < best->n))
            best = &row;
    }
    if (!best) throw runtime_error("No profile for " + string(name(a)));
    return *best;
}

vector<ProfileEntry> load_profiles(const string& path, const string& key) {
    ifstream in(path);
    if (!in) throw runtime_error("Cannot open " + path + ". Run profile first.");
    string line;
    if (!getline(in, line) || line != profile_header)
        throw runtime_error("Bad profile header in " + path);

    // Each training size must occur exactly once. Reject extra and held-out rows.
    vector<ProfileEntry> table;
    auto matrix = sizes(Algorithm::Matrix, true);
    auto image = sizes(Algorithm::Convolution, true);
    while (getline(in, line)) {
        istringstream row(line);
        string problem, saved_key;
        ProfileEntry p{};
        row >> noskipws;
        if (!getline(row, problem, ',') ||
            !(row >> p.n) || row.get() != ',' ||
            !(row >> p.id) || row.get() != ',' ||
            !(row >> p.ms) || row.get() != ',' ||
            !getline(row, saved_key) || p.id < 0 || p.id >= scaling_id ||
            !(p.ms > 0) || !isfinite(p.ms))
            throw runtime_error("Malformed profile row in " + path);
        if (key.empty() || saved_key != key)
            throw runtime_error("Profile hardware or build mismatch. Run profile again.");
        if (problem == "matrix") p.algorithm = Algorithm::Matrix;
        else if (problem == "convolution") p.algorithm = Algorithm::Convolution;
        else throw runtime_error("Unknown profile problem in " + path);

        auto& pending = p.algorithm == Algorithm::Matrix ? matrix : image;
        auto found = find(pending.begin(), pending.end(), p.n);
        if (found == pending.end()) throw runtime_error("Unexpected or duplicate profile size");
        pending.erase(found);
        table.push_back(p);
    }
    if (!in.eof() || !matrix.empty() || !image.empty())
        throw runtime_error("Incomplete profile in " + path);
    return table;
}

Payback payback(double cost, double fixed_ms, double selected_ms, double lookup_ms) {
    double savings = fixed_ms - selected_ms - lookup_ms;
    if (savings <= 0) return {savings, 0, 0};
    double calls = cost / savings;
    return {savings, ceil(calls), floor(calls) + 1};
}

void test_selector() {
    const auto matrix = Algorithm::Matrix, blur = Algorithm::Convolution;
    vector<ProfileEntry> rows = {{matrix, 8, 1, 1}, {blur, 6, 2, 1}, {matrix, 4, 0, 1}};
    if (nearest(rows, matrix, 8).id != 1 || nearest(rows, matrix, 6).n != 4 ||
        nearest(rows, matrix, 1).n != 4 || nearest(rows, matrix, 9).n != 8 ||
        nearest(rows, blur, 6).id != 2)
        throw logic_error("Nearest-size test failed");

    auto exact = payback(10, 5, 2, 1);
    if (exact.recover != 5 || exact.strict != 6 || payback(11, 5, 2, 1).recover != 6 ||
        payback(10, 3, 2, 1).recover != 0 || payback(10, 1, 2, 1).strict != 0)
        throw logic_error("Break-even test failed");
}
