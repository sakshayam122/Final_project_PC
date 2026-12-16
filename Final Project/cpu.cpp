#include "common.h"
#include <algorithm>
#include <cstddef>
#include <omp.h>

static void multiply_row(const float* a, const float* b, float* out, int n, int i) {
    const std::size_t row = std::size_t(i) * n;
    float* c = out + row;
    std::fill_n(c, n, 0.0f);
    // Walk B and C contiguously while reusing one value from A.
    for (int k = 0; k < n; ++k) {
        const float value = a[row + k];
        const float* right = b + std::size_t(k) * n;
        for (int j = 0; j < n; ++j)
            c[j] += value * right[j];
    }
}

int matrix_cpu(const float* a, const float* b, float* out, int n, int threads) {
    if (threads == 0) {
        for (int i = 0; i < n; ++i)
            multiply_row(a, b, out, n, i);
        return 1;
    }

    // Assign whole rows so each output has exactly one writer.
    int actual = 0;
    #pragma omp parallel num_threads(threads)
    {
        #pragma omp master
        actual = omp_get_num_threads();
        #pragma omp for schedule(static)
        for (int i = 0; i < n; ++i)
            multiply_row(a, b, out, n, i);
    }
    return actual;
}

static void blur_row(const float* in, float* out, int n, int y) {
    for (int x = 0; x < n; ++x) {
        float sum = 0;
        // Skipping out-of-image samples implements zero padding.
        for (int dy = -1; dy <= 1; ++dy) {
            if (y + dy < 0 || y + dy >= n) continue;
            const float* row = in + std::size_t(y + dy) * n;
            for (int dx = -1; dx <= 1; ++dx) {
                if (x + dx < 0 || x + dx >= n) continue;
                int weight = (dy == 0 ? 2 : 1) * (dx == 0 ? 2 : 1);
                sum += weight * row[x + dx];
            }
        }
        out[std::size_t(y) * n + x] = sum / 16.0f;
    }
}

int convolution_cpu(const float* a, const float*, float* out, int n, int threads) {
    if (threads == 0) {
        for (int y = 0; y < n; ++y) blur_row(a, out, n, y);
        return 1;
    }

    int actual = 0;
    #pragma omp parallel num_threads(threads)
    {
        #pragma omp master
        actual = omp_get_num_threads();
        #pragma omp for schedule(static)
        for (int y = 0; y < n; ++y) blur_row(a, out, n, y);
    }
    return actual;
}
