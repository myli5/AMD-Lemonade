// Module 5 - HIP execution model: threads, blocks, grids
// Build: build.bat   Run: bin\05_thread_ids.exe
//
// Grid  = all blocks of one launch
// Block = up to 1024 threads that can share memory and synchronize
// Thread= one worker; the GPU runs them in wavefronts of 32 (RDNA 3.5)
//
// The single most important line in GPU programming:
//     int i = blockIdx.x * blockDim.x + threadIdx.x;
#include "hip_check.h"

__global__ void who_am_i(int* block, int* thread, int* global, int n) {
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i < n) {  // the last block may have spare threads: guard them out
        block[i] = blockIdx.x;
        thread[i] = threadIdx.x;
        global[i] = i;
    }
}

int main() {
    const int n = 10;
    const int threadsPerBlock = 4;
    const int blocks = (n + threadsPerBlock - 1) / threadsPerBlock;  // ceil -> 3

    int *d_b, *d_t, *d_g;
    HIP_CHECK(hipMalloc(&d_b, n * sizeof(int)));
    HIP_CHECK(hipMalloc(&d_t, n * sizeof(int)));
    HIP_CHECK(hipMalloc(&d_g, n * sizeof(int)));

    who_am_i<<<blocks, threadsPerBlock>>>(d_b, d_t, d_g, n);
    HIP_CHECK_LAUNCH();

    int b[n], t[n], g[n];
    HIP_CHECK(hipMemcpy(b, d_b, sizeof(b), hipMemcpyDeviceToHost));
    HIP_CHECK(hipMemcpy(t, d_t, sizeof(t), hipMemcpyDeviceToHost));
    HIP_CHECK(hipMemcpy(g, d_g, sizeof(g), hipMemcpyDeviceToHost));

    std::printf("grid = %d blocks, block = %d threads, %d threads launched for n = %d\n\n",
                blocks, threadsPerBlock, blocks * threadsPerBlock, n);
    std::printf(" element | blockIdx.x | threadIdx.x | global i = %d*b + t\n", threadsPerBlock);
    std::printf("---------+------------+-------------+--------------------\n");
    for (int i = 0; i < n; ++i)
        std::printf("   %2d    |     %d      |      %d      |        %2d\n", i, b[i], t[i], g[i]);
    std::printf("\n2 threads of block 2 had i >= n and did nothing (the if-guard).\n");

    HIP_CHECK(hipFree(d_b));
    HIP_CHECK(hipFree(d_t));
    HIP_CHECK(hipFree(d_g));
    return 0;
}
