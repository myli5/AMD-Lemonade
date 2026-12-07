# Learn HIP Programming from Scratch

A beginner course in AMD HIP GPU programming for **Windows 11** on the
**AMD Ryzen AI Max+ 395 / Radeon 8060S** (RDNA 3.5, `gfx1151`), with an
**AI instructor (Qwen3 on Lemonade Server)**, animated explanations and
hands-on C++/HIP labs.

| | |
|---|---|
| Platform | Windows 11 |
| Hardware | AMD Ryzen AI Max+ 395 / Radeon 8060S |
| AI instructor | Lemonade Server + Qwen3 |
| Programming | C++ and HIP |
| Level | Beginner |
| Approach | AI explanations + hands-on coding + GPU demonstrations |

## Quick start

```bat
:: 1. open the interactive course (needs Python) - http://localhost:8080
serve.bat

:: 2. build every lab (needs a HIP SDK + VS 2022 C++ Build Tools, see below)
build.bat            :: targets gfx1151; e.g. build.bat gfx1100 for other GPUs

:: 3. run them all
run_all.bat
```

### Toolchain (tested on this machine)

* **ROCm 7.13 SDK for gfx1151** from AMD's pip index, installed in the project with no admin rights:
  ```bat
  python -m venv .rocm-venv
  .rocm-venv\Scripts\pip install --index-url https://repo.amd.com/rocm/whl/gfx1151/ "rocm[libraries,devel]"
  .rocm-venv\Scripts\rocm-sdk init
  ```
  `build.bat` and `run_all.bat` find `hipcc.exe` and `amdhip64_7.dll` in `.rocm-venv` on their own.
  The classic AMD HIP SDK installer (which sets `HIP_PATH`) also works if its release supports gfx1151.
* **Visual Studio 2022 Build Tools** with the C++ workload and Windows 11 SDK:
  `winget install Microsoft.VisualStudio.2022.BuildTools --override "--quiet --wait --add Microsoft.VisualStudio.Workload.VCTools --includeRecommended"`.
  `build.bat` loads the MSVC environment itself.

All 11 labs build and pass on the Radeon 8060S. HIP reports `multiProcessorCount = 20`
because RDNA pairs two of its 40 compute units into each work-group processor.
Native benchmark result (N = 1024): tiled GPU 1.59 ms (1,352 GFLOP/s), naive GPU 8.21 ms,
one CPU thread 7.0 s.

For the AI instructor, start **Lemonade Server** and download the model once:

```bat
lemonade pull Qwen3-4B-Instruct-2507-GGUF
```

The page talks to `http://127.0.0.1:13305/api/v1`. You can change the address and
model under *Connection settings* in the instructor panel. Lemonade only accepts
requests from pages served on `localhost`, so open the course with `serve.bat`.
Opening `index.html` straight from disk won't let the instructor connect.

## Visual Studio Code

Open the project folder in VS Code (`code .`). The `.vscode` folder provides:

| How | What it does |
|---|---|
| **Ctrl+Shift+B** | `HIP: Build all labs` (runs `build.bat`) |
| **Tasks: Run Test Task** (with a lab open) | `HIP: Build & run current lab`: compiles just that file into `bin\<name>.exe` and runs it |
| **F5** (with a lab open) | Debug the lab's host code with the Visual Studio debugger (`-O0 -g`, needs the *C/C++* extension) |
| **Tasks: Run Task** | Also `HIP: Run all labs` and `Course: open the interactive page` |

`.hip` files open as C++, IntelliSense points at the ROCm headers, and the integrated terminal
has the HIP runtime on its PATH. VS Code suggests the C/C++ extension (`ms-vscode.cpptools`)
when you open the folder. Breakpoints work in CPU code, not inside `__global__` kernels.

The same tasks work from any terminal: `tools\run-lab.bat labs\07_vector_add\vector_add.hip`.

## Curriculum

| # | Topic | Practical exercise | Lab |
|---|---|---|---|
| 1 | Introduction to GPU programming | CPU vs GPU | `labs/01_cpu_vs_gpu/cpu_baseline.cpp` |
| 2 | Introduction to HIP | Understand HIP architecture | `labs/02_hip_architecture/arch_peek.hip` |
| 3 | HIP development environment | Verify compiler and GPU | `labs/03_environment/check_env.hip` |
| 4 | Your first HIP program | Hello GPU | `labs/04_hello_gpu/hello_gpu.hip` |
| 5 | HIP execution model | Threads, blocks, grids | `labs/05_execution_model/thread_ids.hip` |
| 6 | GPU memory fundamentals | hipMalloc, hipMemcpy | `labs/06_memory/memory_basics.hip` |
| 7 | First GPU kernel | Vector addition | `labs/07_vector_add/vector_add.hip` |
| 8 | Synchronization | hipDeviceSynchronize | `labs/08_synchronization/sync_demo.hip` |
| 9 | Error handling | hipGetLastError | `labs/09_error_handling/errors.hip` |
| 10 | Matrix multiplication | Basic GPU matrix computation | `labs/10_matmul/matmul.hip` |
| 11 | GPU performance | CPU vs GPU benchmark | `labs/11_benchmark/benchmark.hip` |

Every lab includes `labs/common/hip_check.h` (the `HIP_CHECK` error macro and a CPU timer).

## What's in the page

* An animated die diagram of the APU: 16 Zen 5 cores beside 40 compute units on shared LPDDR5X.
* One live animation per module: a CPU/GPU race, the hipcc compile pipeline, a terminal session,
  printf from threads, an interactive thread/block/grid map, the memory round trip, vector add,
  a sync timeline, an error register and 2-D matrix multiply.
* Module 11 runs a **real benchmark in the browser**: naive and tiled matrix multiply in WebGPU
  on your GPU against JavaScript on one CPU thread, and checks the results agree.
* "Ask Qwen3" buttons under every lab stream answers from your local model, with the current module as context.
* **Play the guided demo** runs the whole tour automatically (or open `http://localhost:8080/?tour`).

## Demo videos

* [`video/Beginner-ai-hip-course-demo.mp4`](video/Beginner-ai-hip-course-demo.mp4): the guided tour of the interactive course ([YouTube](https://youtu.be/67TY1zmR3JA))
* [`video/Beginner-ai-hip-vscode-demo.mp4`](video/Beginner-ai-hip-vscode-demo.mp4): building and running the labs in VS Code ([YouTube](https://youtu.be/XQwvf43yMdA))

## Recording the demo

```bat
serve.bat                          :: keep it running
cd record && npm install && cd ..
node record\record.mjs demo\hip-course-demo.mp4
```

The recorder drives the guided tour in headless Microsoft Edge (1920×1080), captures frames
through the DevTools screencast and encodes H.264 with ffmpeg.

**VS Code demo.** `node record\record-vscode.mjs` drives VS Code (with a throwaway profile)
through building and running the labs and saves `demo\hip-vscode-demo.mp4`. Its voice clips come
from `record\narration-vscode.json`:
`set NARR_SCRIPT=record\narration-vscode.json& set NARR_OUT=record\vscode-audio& node record\narrate.mjs`.
A VS Code window appears on screen while it records; leave it alone until it closes.

**Voice-over.** The narration script lives in `record/narration.json`. Generate the clips with
Lemonade Server's local text-to-speech (`kokoro-v1`):

```bat
node record\narrate.mjs            :: optional voice argument, default af_heart
```

This writes `site/audio/<id>.mp3` and `site/audio/narration.json`. The guided demo in the page
speaks each line and waits for it to finish before moving on. The recorder logs when each caption
appears and mixes the matching clip into the MP4 at that moment.

## Project layout

```
labs/        C++/HIP sources, one folder per module
site/        the interactive course (index.html, css/, js/)
tools/       gen-labs.mjs - re-embeds labs into site/js/labs.js after you edit a lab
record/      record.mjs (demo video), check.mjs (smoke test + screenshots)
demo/        hip-course-demo-preview.gif; the recorders write new videos here
video/       the demo videos (interactive course and VS Code walkthrough)
build.bat    run_all.bat    serve.bat
```

After editing any lab, run `node tools/gen-labs.mjs` so the page shows the new code.
