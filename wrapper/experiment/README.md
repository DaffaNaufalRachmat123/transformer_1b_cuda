# Unmodified CUDA grad_check on a CPU

Run from the repository root with a Docker engine supporting linux/amd64:

```sh
sh wrapper/experiment/run.sh
```

The first run needs the compiler image (`gcc:13-bookworm`); the test container itself has no network, writable host mount, or model files. The launcher checks the RTX-built executable's SHA-256 before loading the experimental `libcudart.so.12`. Only the shared library is compiled. Nothing is installed in the guest's system library directory. An unknown kernel launch stops the process, even if the caller would ignore a CUDA error.

The guest runs synchronous CPU math (not PTX emulation or MLX). It implements seven specific registered kernels for this fixture: RMSNorm forward/backward and dgamma conversion, SwiGLU forward/backward, RoPE forward/backward. Buffers use 16-bit floats at the original store boundaries, and arithmetic/reductions use `float`; libm and CPU execution are not a bit-exact substitute for NVIDIA fast math. The final negative control intentionally applies forward RoPE twice, and requires the unmodified harness to report precisely one failing check and exit 1.

This is not a runtime for training. It does not implement arbitrary launch geometry, multiple streams, cuBLAS, attention, loss, or optimizer updates. The original harness compares to analytical/finite-difference references; its RTX summary in `../artifacts/63050345/grad_check.txt` is rounded and is not a tensor dump.

## Apple GPU via MLX

On Apple Silicon with Metal, Python 3.9+ with `mlx` and `numpy` installed, and the same Docker engine/image:

```sh
python3 wrapper/experiment/run_mlx.py
```

The guest shim dispatches the seven fixture kernels over Docker stdin/stdout to a native macOS MLX worker. Only buffers for the current launch cross the pipe; the worker uses GPU operations with explicit FP32 math and FP16 stores (FP32 for dgamma scratch). The launcher rejects missing Metal and checks dispatch counts. No socket listener, host mount, or checkpoint is needed. This per-launch copying is for correctness experiments, not a training throughput benchmark. On the M3 Pro the positive run passed all four groups (14 launches); reversing the wrong way in the GPU worker failed only RoPE, as expected.

## cuBLAS GEMM fixture via MLX

Run `python3 wrapper/experiment/gemm/run.py` with the same prerequisites. `grad_check` does not call cuBLAS. This separate Linux probe links to `cublasGemmEx@libcublas.so.12` and issues the dense FP16 calls constructed by `cuda_ops.cu::matmul`: reversed operands, column-major dimensions, FP32 fast-16F compute request, alpha 1, beta 0. It is a fixture, not a run of either trainer. The shim only handles these calls with host-accessible fixture buffers; it does not implement cuBLAS handle or stream management.

On M3 Pro, all 415,786 output values matched the scalar FP64 row-major oracle rounded to FP16 (signed zeros compared equal). Cases: three rectangular transpose layouts, cancellation (`2048 + 1 - 2048`), KV forward and weight gradient, FFN input gradient with short synthetic token batches and default feature widths. The inputs are exactly representable binary fractions chosen to isolate layout and casting errors. Reading column-major inputs as row-major correctly triggered a mismatch at `[0,0]` on the first case. This is not a comparison to NVIDIA cuBLAS outputs on real training data.

## Causal grouped-query attention via MLX

Run `python3 -B wrapper/experiment/attention/run.py`. A synthetic Linux caller registers the pretrain PTX's two GQA symbols and dispatches forward and backward through the fixture CUDA shim. Backward consumes the saved forward LSE from the guest. The test reads all five result buffers back from the guest, including dK/dV accumulated into nonzero initial scratch. Shape: two batches, seven positions, 20 query heads sharing five KV heads, 64 components per head. No trainer, model files, or rental required.

The MLX worker uses FP32 lane-tree dot products, online causal softmax, FP16 output and FP32 LSE/gradients. A separate dense NumPy FP64 implementation checks every element using `abs(error) <= atol + rtol * abs(reference)`; `(atol, rtol)` is `(3e-7, 5e-4)` for O and `(2e-6, 3e-6)` for the FP32 buffers. These are fixture thresholds, not CUDA parity bounds. Changing the suffix must leave prefix O/LSE exactly unchanged, and prefix-only upstream gradients must leave future dK/dV scratch unchanged and future dQ zero. Negative controls remove the mask, interleave KV groups, and discard three heads' gradient contributions. The last fault fails only dK/dV. Apple uses a grouped sum rather than NVIDIA's atomic addition order; this experiment does not establish RTX bit parity, long-context behavior, or training readiness.
