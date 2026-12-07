// Module 2 - Understand HIP architecture
// Build: build.bat   Run: bin\02_arch_peek.exe
//
// One .hip file holds TWO programs:
//   * host code   -> compiled for your x86-64 CPU (runs on Windows)
//   * device code -> compiled for the GPU ISA (gfx1151 on Radeon 8060S)
// hipcc (a clang driver) splits them, compiles each, and bundles the GPU
// code inside the .exe. The HIP runtime loads it onto the GPU at launch.
//
// Try:  hipcc --offload-arch=gfx1151 -save-temps arch_peek.hip -o peek.exe
// and open the *.s file that contains "gfx1151": that is real GPU assembly.
#include <hip/hip_runtime.h>
#include <cstdio>

// __global__ : runs on the GPU, called from the CPU.
__global__ void where_am_i(int* out) {
#if defined(__HIP_DEVICE_COMPILE__)
    out[0] = 1;  // this branch exists only in the GPU compilation pass
#else
    out[0] = -1;
#endif
}

// __device__ : runs on the GPU, called only from GPU code.
__device__ int square(int v) { return v * v; }

__global__ void use_helper(int* out) { out[1] = square(7); }

int main() {
#if defined(__HIP_PLATFORM_AMD__)
    std::printf("Host pass: compiling for the AMD platform (ROCm/HIP runtime)\n");
#endif
    int* d = nullptr;
    int h[2] = {0, 0};
    if (hipMalloc(&d, sizeof(h)) != hipSuccess) { std::printf("hipMalloc failed\n"); return 1; }
    where_am_i<<<1, 1>>>(d);
    use_helper<<<1, 1>>>(d);
    (void)hipMemcpy(h, d, sizeof(h), hipMemcpyDeviceToHost);
    (void)hipFree(d);

    std::printf("Kernel ran on the GPU pass? %s\n", h[0] == 1 ? "yes" : "no");
    std::printf("__device__ helper square(7) = %d\n", h[1]);
    std::printf("\nHost code -> x86-64 | device code -> AMDGPU ISA | bundled in one .exe\n");
    return 0;
}
