// Module 1 - CPU vs GPU
// Build: build.bat   Run: bin\01_cpu_baseline.exe
//
// Before touching the GPU, measure what the CPU does with a "GPU-shaped"
// problem: the same small operation applied to millions of elements.
// One CPU core walks the array element by element. All 16 Zen 5 cores
// (32 hardware threads) of the Ryzen AI Max+ 395 split it into big chunks.
// A GPU splits it into thousands of tiny pieces - that is Module 7.
#include <algorithm>
#include <chrono>
#include <cstdio>
#include <thread>
#include <vector>

static void saxpy_range(float a, const float* x, float* y, size_t begin, size_t end) {
    for (size_t i = begin; i < end; ++i) y[i] = a * x[i] + y[i];
}

int main() {
    const size_t N = 1u << 26;  // 67,108,864 floats = 256 MB per array
    std::vector<float> x(N, 1.0f), y(N, 2.0f);

    using clk = std::chrono::high_resolution_clock;

    // 1) One core, one element at a time.
    auto t0 = clk::now();
    saxpy_range(3.0f, x.data(), y.data(), 0, N);
    double one_core_ms = std::chrono::duration<double, std::milli>(clk::now() - t0).count();

    // 2) Every hardware thread gets one big contiguous chunk.
    unsigned workers = std::max(1u, std::thread::hardware_concurrency());
    std::vector<std::thread> pool;
    t0 = clk::now();
    size_t chunk = (N + workers - 1) / workers;
    for (unsigned w = 0; w < workers; ++w) {
        size_t b = w * chunk, e = std::min(N, b + chunk);
        pool.emplace_back(saxpy_range, 3.0f, x.data(), y.data(), b, e);
    }
    for (auto& t : pool) t.join();
    double all_cores_ms = std::chrono::duration<double, std::milli>(clk::now() - t0).count();

    std::printf("Problem: y = a*x + y over %zu floats\n", N);
    std::printf("  1 CPU thread     : %8.2f ms\n", one_core_ms);
    std::printf("  %2u CPU threads   : %8.2f ms  (%.1fx)\n", workers, all_cores_ms,
                one_core_ms / all_cores_ms);
    std::printf("  check y[0] = %.1f (expected 8.0)\n", y[0]);
    std::printf("\nThe CPU has a few strong workers. Note the numbers - in Module 11\n"
                "you will race them against 40 GPU compute units.\n");
    return 0;
}
