// Module 11 - GPU performance: CPU vs GPU benchmark
// Build: build.bat   Run: bin\11_benchmark.exe
//
// Times the same 1024 x 1024 matrix multiply three ways:
//   CPU (1 thread)  |  GPU naive (Module 10)  |  GPU tiled with shared memory
// GPU kernels are timed with hipEvents, after a warm-up launch.
#include "hip_check.h"
#include <cmath>
#include <vector>

constexpr int TILE = 16;

__global__ void matmul_naive(const float* A, const float* B, float* C, int N) {
    int row = blockIdx.y * blockDim.y + threadIdx.y;
    int col = blockIdx.x * blockDim.x + threadIdx.x;
    if (row < N && col < N) {
        float sum = 0.0f;
        for (int k = 0; k < N; ++k) sum += A[row * N + k] * B[k * N + col];
        C[row * N + col] = sum;
    }
}

// Each block loads a 16x16 tile of A and of B into fast on-chip shared memory
// (LDS), so each value is read from main memory once per tile, not 16 times.
__global__ void matmul_tiled(const float* A, const float* B, float* C, int N) {
    __shared__ float As[TILE][TILE];
    __shared__ float Bs[TILE][TILE];
    int row = blockIdx.y * TILE + threadIdx.y;
    int col = blockIdx.x * TILE + threadIdx.x;
    float sum = 0.0f;
    for (int t = 0; t < (N + TILE - 1) / TILE; ++t) {
        int ak = t * TILE + threadIdx.x, bk = t * TILE + threadIdx.y;
        As[threadIdx.y][threadIdx.x] = (row < N && ak < N) ? A[row * N + ak] : 0.0f;
        Bs[threadIdx.y][threadIdx.x] = (bk < N && col < N) ? B[bk * N + col] : 0.0f;
        __syncthreads();  // whole tile loaded before anyone uses it
        for (int k = 0; k < TILE; ++k) sum += As[threadIdx.y][k] * Bs[k][threadIdx.x];
        __syncthreads();  // everyone done before the tile is overwritten
    }
    if (row < N && col < N) C[row * N + col] = sum;
}

template <typename Kernel>
static float time_kernel(Kernel k, dim3 g, dim3 b, const float* A, const float* B, float* C, int N) {
    hipEvent_t start, stop;
    HIP_CHECK(hipEventCreate(&start));
    HIP_CHECK(hipEventCreate(&stop));
    k<<<g, b>>>(A, B, C, N);  // warm-up
    HIP_CHECK_LAUNCH();
    HIP_CHECK(hipDeviceSynchronize());
    const int reps = 10;
    HIP_CHECK(hipEventRecord(start));
    for (int r = 0; r < reps; ++r) k<<<g, b>>>(A, B, C, N);
    HIP_CHECK(hipEventRecord(stop));
    HIP_CHECK(hipEventSynchronize(stop));
    float ms = 0;
    HIP_CHECK(hipEventElapsedTime(&ms, start, stop));
    HIP_CHECK(hipEventDestroy(start));
    HIP_CHECK(hipEventDestroy(stop));
    return ms / reps;
}

int main() {
    const int N = 1024;
    const size_t bytes = size_t(N) * N * sizeof(float);
    const double flops = 2.0 * N * N * N;
    std::vector<float> A(N * N), B(N * N), C(N * N), ref(N * N);
    for (int i = 0; i < N * N; ++i) { A[i] = (i % 13) * 0.1f; B[i] = (i % 11) * 0.1f; }

    hipDeviceProp_t p{};
    HIP_CHECK(hipGetDeviceProperties(&p, 0));
    std::printf("Benchmark: %d x %d SGEMM on %s (%d WGPs)\n\n", N, N, p.name, p.multiProcessorCount);

    CpuTimer ct;
    for (int r = 0; r < N; ++r)
        for (int c = 0; c < N; ++c) {
            float s = 0.0f;
            for (int k = 0; k < N; ++k) s += A[r * N + k] * B[k * N + c];
            ref[r * N + c] = s;
        }
    double cpu_ms = ct.ms();

    float *dA, *dB, *dC;
    HIP_CHECK(hipMalloc(&dA, bytes));
    HIP_CHECK(hipMalloc(&dB, bytes));
    HIP_CHECK(hipMalloc(&dC, bytes));
    CpuTimer copyT;
    HIP_CHECK(hipMemcpy(dA, A.data(), bytes, hipMemcpyHostToDevice));
    HIP_CHECK(hipMemcpy(dB, B.data(), bytes, hipMemcpyHostToDevice));
    double copy_ms = copyT.ms();

    dim3 block(TILE, TILE), grid((N + TILE - 1) / TILE, (N + TILE - 1) / TILE);
    float naive_ms = time_kernel(matmul_naive, grid, block, dA, dB, dC, N);
    float tiled_ms = time_kernel(matmul_tiled, grid, block, dA, dB, dC, N);

    HIP_CHECK(hipMemcpy(C.data(), dC, bytes, hipMemcpyDeviceToHost));
    double maxErr = 0;
    for (int i = 0; i < N * N; ++i) maxErr = std::fmax(maxErr, std::fabs(C[i] - ref[i]) / (std::fabs(ref[i]) + 1.0));

    auto row = [&](const char* name, double ms) {
        std::printf("  %-22s %10.2f ms  %8.1f GFLOP/s  %7.1fx\n", name, ms, flops / (ms * 1e6), cpu_ms / ms);
    };
    std::printf("  %-22s %13s  %16s  %8s\n", "", "time", "throughput", "speedup");
    row("CPU, 1 thread", cpu_ms);
    row("GPU naive", naive_ms);
    row("GPU tiled (LDS)", tiled_ms);
    std::printf("\n  Host->Device copy of A and B: %.2f ms (not in GPU times)\n", copy_ms);
    std::printf("  Result check: %s (max rel. error %.1e)\n", maxErr < 1e-3 ? "PASSED" : "FAILED", maxErr);

    HIP_CHECK(hipFree(dA));
    HIP_CHECK(hipFree(dB));
    HIP_CHECK(hipFree(dC));
    return 0;
}
