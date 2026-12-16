#include "common.h"
#include <cuda_runtime.h>
#include <sstream>
#include <stdexcept>

#define CHECK(call) check(call,#call)
static void check(cudaError_t e, const char* what) {
    if (e != cudaSuccess) throw std::runtime_error(std::string(what)+" - "+cudaGetErrorString(e));
}
static cudaDeviceProp device;
static float *a = nullptr, *b = nullptr, *out = nullptr;
static size_t capacity = 0;
static cudaEvent_t startEvent, stopEvent;

std::string gpu_info() {
    int index, driver, runtime;
    CHECK(cudaGetDevice(&index));
    CHECK(cudaGetDeviceProperties(&device, index));
    CHECK(cudaDriverGetVersion(&driver));
    CHECK(cudaRuntimeGetVersion(&runtime));
    CHECK(cudaEventCreate(&startEvent));
    CHECK(cudaEventCreate(&stopEvent));
    std::ostringstream info;
    info << device.name << " compute " << device.major << "." << device.minor
         << " driver API " << driver << " runtime " << runtime << " device " << index
         << " toolkit " << CUDART_VERSION << " bytes " << device.totalGlobalMem;
    return info.str();
}

std::string gpu_exclusion(Algorithm alg, Configuration c) {
    int t = c.block;
    bool shared = c.method == Method::Shared;
    int limit = alg == Algorithm::Matrix ? matrix_limit(shared) : convolution_limit(shared);
    if (t*t > limit || t*t > device.maxThreadsPerBlock || t > device.maxThreadsDim[0] ||
       t > device.maxThreadsDim[1]) return "device or kernel thread limit";
    size_t bytes = (alg == Algorithm::Matrix ? 2*t*t : (t+2)*(t+2))*sizeof(float);
    if (shared && bytes > device.sharedMemPerBlock) return "shared memory limit";
    return "";
}

static void free_buffers() {
    if (a) CHECK(cudaFree(a));
    if (b) CHECK(cudaFree(b));
    if (out) CHECK(cudaFree(out));
    a = b = out = nullptr;
    capacity = 0;
}

void gpu_release() {
    free_buffers();
    CHECK(cudaEventDestroy(startEvent));
    CHECK(cudaEventDestroy(stopEvent));
}

void gpu_prepare(Algorithm alg, int n) {
    if ((n+7)/8 > device.maxGridSize[0] || (n+7)/8 > device.maxGridSize[1])
        throw std::runtime_error("CUDA grid limit");
    size_t bytes = size_t(n)*n*sizeof(float);
    if (bytes > capacity) {
        free_buffers();
        CHECK(cudaMalloc(&a, bytes));
        CHECK(cudaMalloc(&out, bytes));
        capacity = bytes;
    }
    if (alg == Algorithm::Matrix && !b) CHECK(cudaMalloc(&b, capacity));
}

void gpu_poison(size_t count) {
    CHECK(cudaMemset(out, 0xff, count*sizeof(float)));
}

static void copy_inputs(const Problem& p, size_t bytes) {
    CHECK(cudaMemcpy(a, p.a.data(), bytes, cudaMemcpyHostToDevice));
    if (!p.b.empty()) CHECK(cudaMemcpy(b, p.b.data(), bytes, cudaMemcpyHostToDevice));
}

// Time copies alone because host time also includes launch and synchronization.
double gpu_copy_ms(Problem& p, int count) {
    size_t bytes = p.a.size()*sizeof(float);
    double begin = wall_seconds();
    for (int i = 0; i < count; i++) {
        copy_inputs(p, bytes);
        CHECK(cudaMemcpy(p.out.data(), a, bytes, cudaMemcpyDeviceToHost));
    }
    return 1000*(wall_seconds()-begin)/count;
}

Timing gpu_execute(Problem& p, Configuration c) {
    size_t bytes = p.a.size()*sizeof(float);
    bool shared = c.method == Method::Shared;
    double begin = wall_seconds();
    copy_inputs(p, bytes);
    CHECK(cudaEventRecord(startEvent));
    if (p.algorithm == Algorithm::Matrix) matrix_launch(a, b, out, p.n, c.block, shared);
    else convolution_launch(a, b, out, p.n, c.block, shared);
    CHECK(cudaGetLastError());
    CHECK(cudaEventRecord(stopEvent));
    // Blocking copy completes the default stream, including the stop event.
    CHECK(cudaMemcpy(p.out.data(), out, bytes, cudaMemcpyDeviceToHost));
    double ms = (wall_seconds()-begin)*1000;
    float kernel;
    CHECK(cudaEventElapsedTime(&kernel, startEvent, stopEvent));
    return {ms, kernel};
}
