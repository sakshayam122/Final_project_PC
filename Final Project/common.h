#pragma once
#include <chrono>
#include <cstddef>
#include <string>
#include <vector>

enum class Algorithm { Matrix, Convolution };
enum class Method { Serial, OpenMP, Global, Shared };
inline constexpr Algorithm problems[] = {Algorithm::Matrix, Algorithm::Convolution};

struct Configuration {
    int id;
    Method method;
    int threads, block;
};

// IDs are also array indices. The last entry is only for scaling comparisons.
inline constexpr Configuration configs[] = {
    {0, Method::Serial, 1, 0},
    {1, Method::OpenMP, 2, 0}, {2, Method::OpenMP, 4, 0}, {3, Method::OpenMP, 8, 0},
    {4, Method::Global, 0, 8}, {5, Method::Global, 0, 16}, {6, Method::Global, 0, 32},
    {7, Method::Shared, 0, 8}, {8, Method::Shared, 0, 16}, {9, Method::Shared, 0, 32},
    {10, Method::OpenMP, 1, 0}
};
inline constexpr int scaling_id = 10, warmups = 2, repeats = 5;

inline const char* name(Algorithm a) {
    return a == Algorithm::Matrix ? "matrix" : "convolution";
}
inline const char* name(Method m) {
    const char* methods[] = {"serial", "openmp", "global", "shared"};
    return methods[static_cast<int>(m)];
}

inline std::vector<int> sizes(Algorithm a, bool training) {
    if (a == Algorithm::Matrix) {
        if (training) return {4, 8, 16, 32, 64, 96, 128, 256, 512, 1024};
        return {6, 12, 24, 40, 48, 56, 72, 80, 112, 160, 192, 320, 384, 640, 768, 896, 1000, 1152, 1280};
    }
    if (training) return {4, 8, 16, 32, 64, 96, 128, 256, 512, 1024, 2048, 4096};
    return {6, 12, 24, 40, 48, 56, 72, 80, 112, 320, 384, 640, 768, 1280, 1536, 2560, 3072, 3584, 4608};
}

// Batch short calls so a clock tick has less effect on the average.
inline int batch_size(int n) {
    if (n <= 16) return 256;
    if (n <= 48) return 64;
    if (n <= 128) return 16;
    return 1;
}
inline double wall_seconds() {
    using namespace std::chrono;
    return duration<double>(steady_clock::now().time_since_epoch()).count();
}

struct Problem {
    Algorithm algorithm;
    int n;
    std::vector<float> a, b, out, reference;
};
struct Timing { double ms, kernel_ms; };
struct ProfileEntry { Algorithm algorithm; int n, id; double ms; };
struct Payback { double savings, recover, strict; };

extern std::string hardware_key;
const std::string& exclusion(Algorithm, Configuration);
Problem prepare(Algorithm, int n, bool reference);
Timing execute(Problem&, Configuration, int count = 1);
void verify(const Problem&, Configuration, const std::string& phase);
void profile();
void evaluate();
void start_checks(const std::string& phase);

inline constexpr const char* profile_header = "problem,n,id,ms,key";
std::vector<ProfileEntry> load_profiles(const std::string& path, const std::string& key);
ProfileEntry nearest(const std::vector<ProfileEntry>& table, Algorithm, int n);
Payback payback(double cost, double fixed_ms, double selected_ms, double lookup_ms);
void test_selector();

// Zero threads requests serial execution. The blur ignores the second input.
int matrix_cpu(const float* a, const float* b, float* out, int n, int threads);
int convolution_cpu(const float* a, const float* b, float* out, int n, int threads);

#ifdef USE_CUDA
inline const std::string dir = "results/gpu/";
std::string gpu_info();
std::string gpu_exclusion(Algorithm, Configuration);
void gpu_prepare(Algorithm, int);
Timing gpu_execute(Problem&, Configuration);
void gpu_release();
void gpu_poison(size_t count);
double gpu_copy_ms(Problem&, int);
void matrix_launch(const float*, const float*, float*, int n, int block, bool shared);
void convolution_launch(const float*, const float*, float*, int n, int block, bool shared);
int matrix_limit(bool shared);
int convolution_limit(bool shared);
#else
inline const std::string dir = "results/cpu/";
#endif
