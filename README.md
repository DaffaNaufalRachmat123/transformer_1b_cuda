# transformer_1b_cuda

Standalone CUDA C++ implementation of a **~1.0B parameter (1,006.14M)** trilingual Transformer (**EN / JA / ID**) with **GQA, RoPE, SwiGLU, Weight Tying, and QK-Norm**.

Lihat [`PLAN.md`](PLAN.md) untuk rencana lengkap tokenizer 65k trilingual, byte-token balancing, dan pipeline data **Pretraining → SFT → DPO → RL**.

## Architecture (`config_1b.json`)

| Parameter | Value |
|---|---|
| `d_model` | 1792 |
| `n_layers` | 26 |
| `n_q_heads` | 28 (GQA) |
| `n_kv_heads` | 7 (4:1 ratio) |
| `d_head` | 64 (Tensor-Core FlashAttention-2 fast path) |
| `ffn_dim` | 4864 (SwiGLU) |
| `vocab_size` | 65,536 (Trilingual BPE: EN / JA / ID / code / math) |
| `max_seq_len` | 2048 |
| `rope_theta` | 500,000 |
| `qk_norm` | `true` (per-head RMSNorm on Q & K before RoPE) |
| `weight_tying` | `true` |
| **Parameters** | **1,006,141,440 (1006.14M)** |

## Build

```bash
# CUDA trainers + grad_check (on Linux/CUDA GPU host)
cmake -S . -B build -DCMAKE_BUILD_TYPE=Release -DCMAKE_CUDA_ARCHITECTURES=89
cmake --build build -j
cmake --build build --target grad_check && ./build/grad_check

# CPU inference binary (macOS / Linux)
cmake -S infer_cpp -B build_infer -DCMAKE_BUILD_TYPE=Release
cmake --build build_infer -j
```

## Quick Start

```bash
# 1. Pretrain
./build/train_pretrain_cuda \
  --arch_config config_1b.json \
  --data_dir data/corpus_pretrain_1b \
  --vocab_dir vocab_10 \
  --checkpoint_dir checkpoints \
  --batch_size 2 --seq 2048 --max_tokens 20000000000

# 2. SFT (Stage 2)
./build/train_sft_cuda --stage 2 \
  --arch_config config_1b.json \
  --base_model checkpoints/ckpt_pretrain_final.safetensors \
  --sft_dir sft_data/sft_trilingual \
  --vocab_dir vocab_10 \
  --batch_size 2 --max_seq 2048 --epochs 2 --lr 1.5e-5

# 3. DPO (Stage 3)
./build/train_sft_cuda --stage 3 \
  --arch_config config_1b.json \
  --base_model checkpoints/ckpt_sft_final.safetensors \
  --dpo_dir sft_data/dpo_trilingual \
  --vocab_dir vocab_10 \
  --batch_size 1 --max_seq 2048 --epochs 1 --lr 5e-6

# 4. RL / GRPO-lite (Stage 5)
./build/train_sft_cuda --stage 5 \
  --arch_config config_1b.json \
  --base_model checkpoints/ckpt_dpo_final.safetensors \
  --ref_model checkpoints/ckpt_dpo_final.safetensors \
  --rl_dir rl_data \
  --vocab_dir vocab_10 \
  --verifier_cmd "python3 scripts/rl_verifier.py" \
  --batch_size 1 --n_samples 6 --rl_max_new 512 --rl_beta 0.1 --lr 5e-6
```

## Project Structure

```
transformer_1b_cuda/
├── PLAN.md                  # Full 1B trilingual data & training plan
├── config_1b.json           # 1006.14M architecture config (QK-Norm enabled)
├── config_pretrain.json     # Default pretrain architecture config (1B)
├── CMakeLists.txt           # CUDA + C++ build
├── cuda/                    # CUDA backend, fused kernels, FlashAttn-2, grad_check
├── bpe/                     # Pure C++ BPE tokenizer
├── transformer/             # ModelConfig, train_step.cuh (QK-Norm), trainers, CPU inference
├── infer_cpp/               # Standalone CPU inference CMake project
├── tools/                   # CLI tools (infer, dataset_check, etc.)
└── scripts/                 # Data prep, eval, RL verifier, and pipeline scripts
```
