# What is bit-identical?

Run `python3 -B wrapper/experiment/parity/rms_evidence.py` on the MLX Mac with Docker. This verifies the hashes of the RTX log and original grad_check, enumerates the 65,536 half encodings, and compares the uniquely identified historical scalar to the two little-endian bytes returned by each MLX forward launch. For all seven all-ones widths the result was `00 3c`. Only rsqrt[0] was printed per width (`cuda/grad_check.cu:125–131`). No inference about the rest of the tensor or model follows.

`m3pro-ce-embed.npz` records synthetic MLX backend outputs, not a checkpoint. The CE input has 513 vocabulary columns to exercise the reduction tail, and includes both masked and fractionally weighted rows. The embedding seed stands in for the rounded output-projection gradient; scatter uses repeated IDs. These particular bounded dyadic seed and scatter values sum exactly in FP32 in any order. The FP32 accumulator and FP16 tied gradient matched the independent NumPy result byte-for-byte. The loss and logit gradient passed an FP64 numerical check, **not** an RTX exact check. This fixture tests the backend operations, not trainer invocation, GEMM producing the seed, or AdamW.

To obtain actual RTX evidence for these tensors, from the same repository layout:

```sh
# On a Linux RTX 4090 with CUDA 12 toolkit (cuobjdump), driver, NumPy, cupy-cuda12x:
python3 wrapper/experiment/parity/ce_embed.py cuda rtx.npz
# With that file transferred back to the Mac:
python3 wrapper/experiment/parity/ce_embed.py compare rtx.npz wrapper/experiment/parity/m3pro-ce-embed.npz
```

CUDA mode is prepared but not run on the Mac. It extracts the native kernel image from the SHA-pinned training ELF, not a newly compiled implementation. No trainer run, credentials or model files needed. `mlx` mode can regenerate the Mac capture at a new path. Comparison checks tensor schema and input fingerprint, then compares the integer views (including signed zero), prints hashes and the first mismatching element, and exits nonzero on any difference. A pass is evidence for these exact inputs and outputs only. For training-state parity a separate RTX capture from the original training step, including master weights and both AdamW moments, is still necessary.
