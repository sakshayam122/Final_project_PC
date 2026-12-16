#include "common.h"
#include <cuda_runtime.h>
#include <stdexcept>
#include <string>

__global__ void matrix_global(const float* a, const float* b, float* out, int n) {
    const int row = blockIdx.y * blockDim.y + threadIdx.y;
    const int col = blockIdx.x * blockDim.x + threadIdx.x;
    if (row >= n || col >= n) return;

    float sum = 0.0f;
    for (int k = 0; k < n; ++k)
        sum += a[size_t(row) * n + k] * b[size_t(k) * n + col];
    out[size_t(row) * n + col] = sum;
}

__global__ void matrix_shared(const float* a, const float* b, float* out, int n) {
    const int side = blockDim.x;
    const int x = threadIdx.x, y = threadIdx.y;
    const int row = blockIdx.y * side + y;
    const int col = blockIdx.x * side + x;
    // Threads reuse the same two tiles for several dot products.
    extern __shared__ float tile[];
    float* left = tile;
    float* right = tile + side * side;
    const int index = y * side + x;
    float sum = 0.0f;

    // Even threads outside the output must load tiles and reach both barriers.
    for (int start = 0; start < n; start += side) {
        left[index] = row < n && start + x < n ? a[size_t(row) * n + start + x] : 0.0f;
        right[index] = col < n && start + y < n ? b[size_t(start + y) * n + col] : 0.0f;
        __syncthreads(); // All tile entries are ready.
        for (int k = 0; k < side; ++k)
            sum += left[y * side + k] * right[k * side + x];
        __syncthreads(); // Every warp has finished reading before the next load.
    }
    if (row < n && col < n) out[size_t(row) * n + col] = sum;
}

void matrix_launch(const float* a, const float* b, float* out, int n, int block, bool shared) {
    const int count = 1 + (n - 1) / block;
    const dim3 grid(count, count), threads(block, block);
    if (shared)
        matrix_shared<<<grid, threads, 2 * block * block * sizeof(float)>>>(a, b, out, n);
    else
        matrix_global<<<grid, threads>>>(a, b, out, n);
}

int matrix_limit(bool shared) {
    cudaFuncAttributes attr{};
    cudaError_t error = shared ? cudaFuncGetAttributes(&attr, matrix_shared)
                               : cudaFuncGetAttributes(&attr, matrix_global);
    if (error != cudaSuccess)
        throw std::runtime_error(std::string("matrix kernel attributes: ") + cudaGetErrorString(error));
    return attr.maxThreadsPerBlock;
}
