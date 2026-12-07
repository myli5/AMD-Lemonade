// hip_check.h - tiny helpers shared by every lab.
//
// Every HIP API call returns a hipError_t. Beginners often ignore it and then
// wonder why results are garbage. Wrap calls in HIP_CHECK(...) and the program
// stops at the exact file:line where something went wrong.
#pragma once

#include <hip/hip_runtime.h>
#include <chrono>
#include <cstdio>
#include <cstdlib>

#define HIP_CHECK(call)                                                        \
    do {                                                                       \
        hipError_t err_ = (call);                                              \
        if (err_ != hipSuccess) {                                              \
            std::fprintf(stderr, "HIP error %d (%s) at %s:%d\n  -> %s\n",      \
                         static_cast<int>(err_), hipGetErrorName(err_),        \
                         __FILE__, __LINE__, hipGetErrorString(err_));         \
            std::exit(EXIT_FAILURE);                                           \
        }                                                                      \
    } while (0)

// Kernel launches return nothing. Ask the runtime afterwards whether the
// launch itself was accepted (bad grid/block sizes show up here).
#define HIP_CHECK_LAUNCH() HIP_CHECK(hipGetLastError())

// Wall-clock timer for CPU code.
struct CpuTimer {
    std::chrono::high_resolution_clock::time_point t0 =
        std::chrono::high_resolution_clock::now();
    double ms() const {
        auto t1 = std::chrono::high_resolution_clock::now();
        return std::chrono::duration<double, std::milli>(t1 - t0).count();
    }
};
