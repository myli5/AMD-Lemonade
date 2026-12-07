// Module 8 - Synchronization: hipDeviceSynchronize
// Build: build.bat   Run: bin\08_sync_demo.exe
//
// A kernel launch only *queues* work. The CPU gets control back after
// microseconds while the GPU may keep working for a long time.
#include "hip_check.h"

// Deliberately slow kernel: a long dependent arithmetic chain per thread.
__global__ void slow_kernel(float* out, int iterations) {
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    float x = static_cast<float>(i);
    for (int k = 0; k < iterations; ++k) x = x * 0.9999999f + 0.5f;
    out[i] = x;
}

int main() {
    const int threads = 256, blocks = 1024;
    float* d = nullptr;
    HIP_CHECK(hipMalloc(&d, threads * blocks * sizeof(float)));
    hipEvent_t done;
    HIP_CHECK(hipEventCreate(&done));

    slow_kernel<<<blocks, threads>>>(d, 1000);  // warm-up: loads the GPU code
    HIP_CHECK(hipDeviceSynchronize());

    CpuTimer t;
    slow_kernel<<<blocks, threads>>>(d, 2000000);
    HIP_CHECK_LAUNCH();
    HIP_CHECK(hipEventRecord(done));
    double launch_ms = t.ms();

    hipError_t q = hipEventQuery(done);
    std::printf("Launch returned after   : %8.3f ms\n", launch_ms);
    std::printf("GPU finished yet?       : %s\n",
                q == hipErrorNotReady ? "no (hipErrorNotReady) - still running" : "yes");
    std::printf("CPU is free to do other work here...\n");

    HIP_CHECK(hipDeviceSynchronize());  // block the CPU until ALL GPU work is done
    double total_ms = t.ms();
    std::printf("After hipDeviceSynchronize: %8.3f ms\n", total_ms);
    std::printf("GPU finished yet?       : %s\n",
                hipEventQuery(done) == hipSuccess ? "yes" : "no");

    std::printf("\nRule: synchronize (or use a blocking hipMemcpy) before the CPU\n"
                "reads results or measures time.\n");
    HIP_CHECK(hipEventDestroy(done));
    HIP_CHECK(hipFree(d));
    return 0;
}
