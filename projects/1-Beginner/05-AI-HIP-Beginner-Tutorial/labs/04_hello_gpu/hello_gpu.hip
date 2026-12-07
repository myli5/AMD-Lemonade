// Module 4 - Your first HIP program
// Build: build.bat   Run: bin\04_hello_gpu.exe
#include <hip/hip_runtime.h>
#include <cstdio>

// A kernel: marked __global__, returns void, launched from the CPU.
__global__ void hello_gpu() {
    // Every thread runs this same code. threadIdx/blockIdx tell it who it is.
    printf("Hello GPU from block %d, thread %d\n", blockIdx.x, threadIdx.x);
}

int main() {
    std::printf("Hello CPU - launching 2 blocks x 4 threads...\n");

    // <<<blocks, threadsPerBlock>>> : the launch configuration.
    hello_gpu<<<2, 4>>>();

    // The launch returns immediately. Wait for the GPU so its printf output
    // is flushed before main() exits.
    hipError_t err = hipDeviceSynchronize();
    if (err != hipSuccess) {
        std::printf("Kernel failed: %s\n", hipGetErrorString(err));
        return 1;
    }
    std::printf("Done. Run it again: is the order of lines always the same?\n");
    return 0;
}
