// Module 7 - First real GPU kernel: vector addition C = A + B
// Build: build.bat   Run: bin\07_vector_add.exe
#include "hip_check.h"
#include <cmath>
#include <vector>

// One thread computes exactly one element.
__global__ void vector_add(const float* A, const float* B, float* C, int n) {
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i < n) C[i] = A[i] + B[i];
}

int main() {
    const int n = 1 << 24;  // 16,777,216 elements
    const size_t bytes = n * sizeof(float);

    std::vector<float> A(n), B(n), C(n);
    for (int i = 0; i < n; ++i) { A[i] = std::sin(i) * std::sin(i); B[i] = std::cos(i) * std::cos(i); }

    float *dA, *dB, *dC;
    HIP_CHECK(hipMalloc(&dA, bytes));
    HIP_CHECK(hipMalloc(&dB, bytes));
    HIP_CHECK(hipMalloc(&dC, bytes));
    HIP_CHECK(hipMemcpy(dA, A.data(), bytes, hipMemcpyHostToDevice));
    HIP_CHECK(hipMemcpy(dB, B.data(), bytes, hipMemcpyHostToDevice));

    const int threads = 256;                        // 8 wavefronts of 32
    const int blocks = (n + threads - 1) / threads; // 65,536 blocks
    vector_add<<<blocks, threads>>>(dA, dB, dC, n);
    HIP_CHECK_LAUNCH();
    HIP_CHECK(hipMemcpy(C.data(), dC, bytes, hipMemcpyDeviceToHost));

    // sin^2 + cos^2 = 1, so every element should be 1.0
    double maxErr = 0;
    for (int i = 0; i < n; ++i) maxErr = std::fmax(maxErr, std::fabs(C[i] - 1.0f));
    std::printf("Launched %d blocks x %d threads = %d threads\n", blocks, threads, blocks * threads);
    std::printf("C[0]=%.6f  C[n-1]=%.6f  max error=%.2e  -> %s\n", C[0], C[n - 1], maxErr,
                maxErr < 1e-5 ? "PASSED" : "FAILED");

    HIP_CHECK(hipFree(dA));
    HIP_CHECK(hipFree(dB));
    HIP_CHECK(hipFree(dC));
    return 0;
}
