// Module 6 - GPU memory fundamentals: hipMalloc, hipMemcpy, hipFree
// Build: build.bat   Run: bin\06_memory_basics.exe
//
// The 4-step rhythm of almost every HIP program:
//   1. hipMalloc   - reserve memory the GPU can use
//   2. hipMemcpy   - copy inputs Host -> Device
//   3. launch      - the kernel works on device memory
//   4. hipMemcpy   - copy results Device -> Host, then hipFree
//
// The Radeon 8060S is an integrated GPU: CPU and GPU share the same LPDDR5X.
// You still use these explicit calls - the code stays portable to discrete GPUs.
#include "hip_check.h"
#include <vector>

__global__ void times_two(float* data, int n) {
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i < n) data[i] *= 2.0f;
}

int main() {
    const int n = 8;
    const size_t bytes = n * sizeof(float);
    std::vector<float> host = {1, 2, 3, 4, 5, 6, 7, 8};

    size_t freeB = 0, totalB = 0;
    HIP_CHECK(hipMemGetInfo(&freeB, &totalB));
    std::printf("GPU memory: %.1f GB free of %.1f GB\n\n", freeB / 1073741824.0,
                totalB / 1073741824.0);

    float* device = nullptr;
    HIP_CHECK(hipMalloc(&device, bytes));                                        // 1
    std::printf("1. hipMalloc  reserved %zu bytes at device address %p\n", bytes, (void*)device);

    HIP_CHECK(hipMemcpy(device, host.data(), bytes, hipMemcpyHostToDevice));     // 2
    std::printf("2. hipMemcpy  Host -> Device\n");

    times_two<<<1, 32>>>(device, n);                                             // 3
    HIP_CHECK_LAUNCH();
    std::printf("3. kernel     times_two<<<1, 32>>> (24 threads idle: i >= n)\n");

    HIP_CHECK(hipMemcpy(host.data(), device, bytes, hipMemcpyDeviceToHost));     // 4
    HIP_CHECK(hipFree(device));
    std::printf("4. hipMemcpy  Device -> Host, hipFree\n\nResult:");
    for (float v : host) std::printf(" %.0f", v);
    std::printf("\n\nNever dereference 'device' on the CPU - it is a GPU address.\n");
    return 0;
}
