// Module 3 - HIP development environment
// Build: build.bat   Run: bin\03_check_env.exe
//
// Verifies the three things every HIP program needs:
//   1. the HIP runtime is installed and its version is readable
//   2. at least one AMD GPU is visible
//   3. a kernel can actually run on it
#include "hip_check.h"

__global__ void ping(int* flag) { *flag = 42; }

int main() {
    int runtime = 0, driver = 0;
    HIP_CHECK(hipRuntimeGetVersion(&runtime));
    HIP_CHECK(hipDriverGetVersion(&driver));
    // HIP encodes versions as major*10,000,000 + minor*100,000 + patch
    std::printf("[1] HIP runtime version : %d.%d (%d)\n", runtime / 10000000,
                (runtime / 100000) % 100, runtime);
    std::printf("    Driver version      : %d\n", driver);

    int count = 0;
    HIP_CHECK(hipGetDeviceCount(&count));
    std::printf("[2] GPUs found          : %d\n", count);
    if (count == 0) {
        std::printf("No HIP device. Update the AMD Adrenalin driver and HIP SDK.\n");
        return 1;
    }

    for (int dev = 0; dev < count; ++dev) {
        hipDeviceProp_t p{};
        HIP_CHECK(hipGetDeviceProperties(&p, dev));
        std::printf("\n    Device %d: %s\n", dev, p.name);
        std::printf("      Architecture        : %s\n", p.gcnArchName);
        // On RDNA GPUs HIP counts work-group processors (WGPs), each pairing
        // two compute units: the Radeon 8060S reports 20 WGPs = 40 CUs.
        std::printf("      Multiprocessors     : %d  (RDNA WGPs, 2 CUs each)\n", p.multiProcessorCount);
        std::printf("      Wavefront (warp)    : %d threads\n", p.warpSize);
        std::printf("      Max threads / block : %d\n", p.maxThreadsPerBlock);
        std::printf("      Shared mem / block  : %zu KB\n", p.sharedMemPerBlock / 1024);
        std::printf("      Global memory       : %.1f GB\n", p.totalGlobalMem / 1073741824.0);
        std::printf("      Integrated (APU)    : %s\n", p.integrated ? "yes - shares system RAM" : "no");
    }

    int* d_flag = nullptr;
    int h_flag = 0;
    HIP_CHECK(hipMalloc(&d_flag, sizeof(int)));
    ping<<<1, 1>>>(d_flag);
    HIP_CHECK_LAUNCH();
    HIP_CHECK(hipMemcpy(&h_flag, d_flag, sizeof(int), hipMemcpyDeviceToHost));
    HIP_CHECK(hipFree(d_flag));
    std::printf("\n[3] Test kernel returned %d -> %s\n", h_flag,
                h_flag == 42 ? "environment OK, ready for Module 4" : "FAILED");
    return h_flag == 42 ? 0 : 1;
}
