"""Verify PyTorch sees the AMD GPU through ROCm and run a quick matmul benchmark."""
import time

import torch

print(f"torch {torch.__version__} | HIP {getattr(torch.version, 'hip', None)}")
if not torch.cuda.is_available():
    raise SystemExit("No ROCm GPU visible to PyTorch - the worker would fall back to CPU.")

props = torch.cuda.get_device_properties(0)
print(f"GPU: {props.name} | arch: {getattr(props, 'gcnArchName', '?')} | memory: {props.total_memory / 1024**3:.1f} GB")

for dtype in (torch.float32, torch.float16):
    a = torch.randn(4096, 4096, device="cuda", dtype=dtype)
    b = torch.randn(4096, 4096, device="cuda", dtype=dtype)
    torch.matmul(a, b)
    torch.cuda.synchronize()
    t0, n = time.perf_counter(), 20
    for _ in range(n):
        torch.matmul(a, b)
    torch.cuda.synchronize()
    dt = (time.perf_counter() - t0) / n
    print(f"{str(dtype):>14}: {2 * 4096**3 / dt / 1e12:.1f} TFLOPS")
