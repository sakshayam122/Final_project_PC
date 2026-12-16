#include "common.h"
#include <cuda_runtime.h>
#include <stdexcept>

static __device__ float padded(const float* in, int n, int x, int y) {
    if (x < 0 || y < 0 || x >= n || y >= n) return 0.0f;
    return in[size_t(y) * n + x];
}

static __device__ int weight(int dx, int dy) {
    return (dy == 0 ? 2 : 1) * (dx == 0 ? 2 : 1);
}

static __global__ void blur_global(const float* in, float* out, int n) {
    int x = blockIdx.x * blockDim.x + threadIdx.x;
    int y = blockIdx.y * blockDim.y + threadIdx.y;
    if (x >= n || y >= n) return;

    float sum = 0;
    for (int dy = -1; dy <= 1; ++dy)
        for (int dx = -1; dx <= 1; ++dx)
            sum += weight(dx, dy) * padded(in, n, x + dx, y + dy);
    out[size_t(y) * n + x] = sum / 16.0f;
}

static __global__ void blur_shared(const float* in, float* out, int n) {
    extern __shared__ float tile[];
    int side = blockDim.x + 2;
    int x0 = blockIdx.x * blockDim.x;
    int y0 = blockIdx.y * blockDim.y;
    int tx = threadIdx.x, ty = threadIdx.y;

    // Striding across both dimensions covers the full halo, including corners.
    for (int j = ty; j < side; j += blockDim.y)
        for (int i = tx; i < side; i += blockDim.x)
            tile[j * side + i] = padded(in, n, x0 + i - 1, y0 + j - 1);
    __syncthreads();  // Even partial blocks need every loader.

    int x = x0 + tx, y = y0 + ty;
    if (x >= n || y >= n) return;
    int center = (ty + 1) * side + tx + 1;
    float sum = 0;
    for (int dy = -1; dy <= 1; ++dy)
        for (int dx = -1; dx <= 1; ++dx)
            sum += weight(dx, dy) * tile[center + dy * side + dx];
    out[size_t(y) * n + x] = sum / 16.0f;
}

void convolution_launch(const float* a, const float*, float* out, int n,
                        int block, bool shared) {
    int count = (n - 1) / block + 1;
    dim3 grid(count, count), threads(block, block);
    if (shared) {
        size_t bytes = (block + 2) * (block + 2) * sizeof(float);
        blur_shared<<<grid, threads, bytes>>>(a, out, n);
    } else {
        blur_global<<<grid, threads>>>(a, out, n);
    }
}

int convolution_limit(bool shared) {
    cudaFuncAttributes attributes{};
    cudaError_t status = shared ? cudaFuncGetAttributes(&attributes, blur_shared)
                                : cudaFuncGetAttributes(&attributes, blur_global);
    if (status != cudaSuccess) throw std::runtime_error(cudaGetErrorString(status));
    return attributes.maxThreadsPerBlock;
}
