// Module 9 - Error handling: hipGetLastError and friends
// Build: build.bat   Run: bin\09_errors.exe
//
// Three mistakes on purpose, caught three ways.
#include "hip_check.h"

__global__ void fill(float* p, int n) {
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i < n) p[i] = 1.0f;
}

static void report(const char* what, hipError_t e) {
    std::printf("%-44s -> %-28s %s\n", what, hipGetErrorName(e),
                e == hipSuccess ? "" : hipGetErrorString(e));
}

int main() {
    float* d = nullptr;
    HIP_CHECK(hipMalloc(&d, 1024 * sizeof(float)));

    // Mistake 1: too many threads per block (limit is 1024).
    fill<<<1, 2048>>>(d, 1024);
    report("1. launch <<<1, 2048>>>  hipGetLastError()", hipGetLastError());
    // hipGetLastError() also CLEARS the error, so asking again says success:
    report("   ...asking hipGetLastError() again", hipGetLastError());

    // Mistake 2: allocating far more memory than exists (1 TB).
    float* huge = nullptr;
    report("2. hipMalloc(1 TB)", hipMalloc(&huge, size_t(1) << 40));
    (void)hipGetLastError();  // clear it

    // Mistake 3: copying from a null pointer.
    report("3. hipMemcpy from nullptr", hipMemcpy(d, nullptr, 64, hipMemcpyHostToDevice));
    (void)hipGetLastError();

    // Correct launch: check the launch, then check execution.
    fill<<<4, 256>>>(d, 1024);
    report("4. launch <<<4, 256>>>   hipGetLastError()", hipGetLastError());
    report("   hipDeviceSynchronize()", hipDeviceSynchronize());

    std::printf("\nIn real code, wrap every call: HIP_CHECK(hipMalloc(...));\n");
    std::printf("Uncomment the next line to see HIP_CHECK stop the program with file:line.\n");
    // HIP_CHECK(hipMalloc(&huge, size_t(1) << 40));

    HIP_CHECK(hipFree(d));
    return 0;
}
