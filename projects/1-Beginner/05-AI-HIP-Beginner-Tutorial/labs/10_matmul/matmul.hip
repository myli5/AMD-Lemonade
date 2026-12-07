// Module 10 - Matrix multiplication C = A x B (N x N, row-major)
// Build: build.bat   Run: bin\10_matmul.exe
//
// One thread per output cell. A 2-D grid of 16x16 blocks covers the matrix.
// Thread (row, col) walks row `row` of A and column `col` of B.
#include "hip_check.h"
#include <cmath>
#include <vector>

__global__ void matmul_naive(const float* A, const float* B, float* C, int N) {
    int row = blockIdx.y * blockDim.y + threadIdx.y;
    int col = blockIdx.x * blockDim.x + threadIdx.x;
    if (row < N && col < N) {
        float sum = 0.0f;
        for (int k = 0; k < N; ++k) sum += A[row * N + k] * B[k * N + col];
        C[row * N + col] = sum;
    }
}

static void matmul_cpu(const std::vector<float>& A, const std::vector<float>& B,
                       std::vector<float>& C, int N) {
    for (int r = 0; r < N; ++r)
        for (int c = 0; c < N; ++c) {
            float s = 0.0f;
            for (int k = 0; k < N; ++k) s += A[r * N + k] * B[k * N + c];
            C[r * N + c] = s;
        }
}

int main() {
    const int N = 512;
    const size_t bytes = size_t(N) * N * sizeof(float);
    std::vector<float> A(N * N), B(N * N), C(N * N), ref(N * N);
    for (int i = 0; i < N * N; ++i) { A[i] = (i % 7) * 0.25f; B[i] = (i % 5) * 0.5f; }

    float *dA, *dB, *dC;
    HIP_CHECK(hipMalloc(&dA, bytes));
    HIP_CHECK(hipMalloc(&dB, bytes));
    HIP_CHECK(hipMalloc(&dC, bytes));
    HIP_CHECK(hipMemcpy(dA, A.data(), bytes, hipMemcpyHostToDevice));
    HIP_CHECK(hipMemcpy(dB, B.data(), bytes, hipMemcpyHostToDevice));

    dim3 block(16, 16);                                   // 256 threads
    dim3 grid((N + block.x - 1) / block.x, (N + block.y - 1) / block.y);  // 32 x 32 blocks
    matmul_naive<<<grid, block>>>(dA, dB, dC, N);
    HIP_CHECK_LAUNCH();
    HIP_CHECK(hipMemcpy(C.data(), dC, bytes, hipMemcpyDeviceToHost));

    matmul_cpu(A, B, ref, N);
    double maxErr = 0;
    for (int i = 0; i < N * N; ++i) maxErr = std::fmax(maxErr, std::fabs(C[i] - ref[i]));

    std::printf("C = A x B with N = %d  (%d x %d grid of 16x16 blocks)\n", N, grid.x, grid.y);
    std::printf("C[0][0] = %.2f   C[%d][%d] = %.2f\n", C[0], N - 1, N - 1, C[N * N - 1]);
    std::printf("max |GPU - CPU| = %.3e -> %s\n", maxErr, maxErr < 1e-2 ? "PASSED" : "FAILED");

    HIP_CHECK(hipFree(dA));
    HIP_CHECK(hipFree(dB));
    HIP_CHECK(hipFree(dC));
    return 0;
}
