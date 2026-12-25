# KAGGLE — 11.5B continuation → merged SFT → DPO → verifiable RL

Set `ACTIVE_SAVE`, `POST_DATA`, and `CORPUS_V8` in the notebook environment to the mounted active save, merged release root, and physical v8 corpus. Use source from this version of the project. For the inventory and Docker requirements see [CODE11_RELEASE.md](CODE11_RELEASE.md).

## Cell 1: Copy Source Code

```python
%%bash
SRC=/kaggle/input/datasets/naufalrachmat/transformerarchitecture17
DST=/kaggle/working/transformer_500m_cuda
mkdir -p $DST
cp -r $SRC/bpe         $DST/
cp -r $SRC/cuda        $DST/
cp -r $SRC/scripts     $DST/
cp -r $SRC/tools       $DST/
cp -r $SRC/transformer $DST/
cp -r $SRC/vocab_9     $DST/
cp -r $SRC/infer_cpp   $DST/
cp -r $SRC/rl_data     $DST/ 2>/dev/null || true
cp $SRC/gdrive_token.json $DST/ 2>/dev/null || true
cp $SRC/bpe_v9.bin     $DST/
cp $SRC/config_*.json  $DST/
cp $SRC/CMakeLists.txt $DST/
cp $SRC/config.ini     $DST/

# Set POST_DATA to the mounted directory containing all three merged release folders.
set -eu
for stage in sft dpo rl; do
  src="${POST_DATA:?Set POST_DATA to the merged release}/${stage}_train_data"
  test -s "$src/train.jsonl"
  ln -sfnT "$src" "$DST/${stage}_train_data"
done
mkdir -p /kaggle/working/checkpoints
if [ ! -s /kaggle/working/checkpoints/train_state.txt ]; then
  : "${ACTIVE_SAVE:?Set ACTIVE_SAVE to the mounted active pretrain save}"
  cp "$ACTIVE_SAVE"/{ckpt_pretrain.safetensors,ckpt_optim.safetensors,train_state.txt} /kaggle/working/checkpoints/
fi

echo "Copied to $DST"
ls $DST
echo "---"
echo "Checkpoints:"
ls -lh /kaggle/working/checkpoints/
echo "---"
echo "SFT data:"
ls -lh $DST/sft_train_data/
```

## Cell 2: Build All Binaries

```python
%%bash
cd /kaggle/working/transformer_500m_cuda
mkdir -p build && cd build
cmake .. -DCMAKE_BUILD_TYPE=Release -DCMAKE_CUDA_ARCHITECTURES=75 -DUSE_DDP=ON 2>&1 | tail -15
cmake --build . -j$(nproc) 2>&1 | tail -30

echo ""
echo "Built binaries:"
ls -lh train_pretrain_cuda train_sft_cuda

# grad_check — kernel correctness (WAJIB sebelum training)
echo ""
echo "Running grad_check..."
cmake --build . --target grad_check -j$(nproc) 2>&1 | tail -5
./grad_check
```

## Cell 3: Build Infer Binary

```python
import subprocess, shutil, os

infer_build = '/kaggle/working/transformer_500m_cuda/build_infer'
if os.path.exists(infer_build):
    shutil.rmtree(infer_build)
os.makedirs(infer_build, exist_ok=True)

subprocess.run(
    ['cmake', '/kaggle/working/transformer_500m_cuda/infer_cpp',
     '-DCMAKE_BUILD_TYPE=Release', '-DCMAKE_CUDA_ARCHITECTURES=75'],
    cwd=infer_build, check=True
)
subprocess.run(['make', f'-j{os.cpu_count()}'], cwd=infer_build, check=True)
print("✓ Infer binary built")
```

## Cell 4: Run Full Pipeline (Pretrain → SFT)

Gunakan direktori checkpoint khusus untuk run ini. Pipeline menjalankan SFT setelah pretrain selesai, lalu DPO; checkpoint final dari run lain dapat membuat stage keliru dilewati.

```python
import subprocess, os

env = os.environ.copy()
env.pop('CUDA_VISIBLE_DEVICES', None)
env['NCCL_P2P_DISABLE'] = '1'
env.update(TW_W_EN='0.26', TW_W_JA='0.30', TW_W_CODE='0.19', TW_W_MATH='0.14', TW_W_MIXED='0.11')
os.makedirs('/kaggle/working/checkpoints', exist_ok=True)

proc = subprocess.Popen(
    ['python3', 'scripts/train_pipeline.py',
     '--auto_continue',
     '--stages',            'pretrain,sft,dpo',
     '--checkpoint_dir',    '/kaggle/working/checkpoints',
     '--data_dir',          os.environ['CORPUS_V8'],  # physical merged corpus mount
     '--vocab_dir',         'vocab_9',
     '--bpe',               'bpe_v9.bin',
     '--arch_config',       'config_500m.json',
     # Pretrain (Tesla T4 14.6 GB x2: batch=7, seq=512 -> RoPE table tetap 2048)
     '--batch_size',        '7',
     '--seq',               '512',
     '--max_tokens',        '11500000000',  # updated corpus + latest complete active checkpoint
     '--lr',                '1.0e-4',
     '--grad_clip',         '0.5',
     '--loss_scale',        '4096',
     '--safety',            'light',
     '--save_every',        '200',
     '--log_every',         '5',
     '--upload_every',      '400',
     '--eval_every_tokens', '200000000',
     '--eval_infer_bin',    './build_infer/infer',
     # SFT v4 Ultra-Max (631.7K rows, max_seq=1024, dynamic batch S; T4 safe batch=4)
     '--sft_dir',           'sft_train_data',
     '--sft_lr',            '2e-5',
     '--sft_epochs',        '2',
     '--sft_batch_size',    '4',
     '--sft_max_seq',       '1024',
     '--sft_warmup',        '200',
     '--sft_save_every',    '300',
     '--sft_upload_every',  '600',
     # DPO Ceiling (23K pairs, per-sample kernel + matched-length; T4 safe batch=2)
     '--dpo_dir',           'dpo_train_data',
     '--dpo_lr',            '5e-6',
     '--dpo_epochs',        '1',
     '--dpo_batch_size',    '2',
     '--dpo_max_seq',       '1024',
     '--dpo_beta',          '0.1',
     '--dpo_max_margin',    '4.0',
     # Infra
     '--ddp', '--num_gpus', '2',
     '--resume'],
    cwd='/kaggle/working/transformer_500m_cuda',
    env=env, stdout=subprocess.PIPE, stderr=subprocess.STDOUT,
    encoding='utf-8', errors='replace', bufsize=1,
)
for line in proc.stdout:
    print(line, end='', flush=True)
proc.wait()
print(f"\n[EXIT CODE: {proc.returncode}]")
if proc.returncode == 2:
    print("[!] Training stopped due to CUDA OOM.")
```

## Cell 5: Stage 5 — Verifiable RL / GRPO-lite (Coding + Math EN/JA)

```bash
cd /kaggle/working/transformer_500m_cuda
RL_BASE_MODEL=/kaggle/working/checkpoints/ckpt_dpo_final.safetensors bash scripts/run_rl.sh --ddp --checkpoint_dir /kaggle/working/checkpoints
```
For the **11.5B extension**, mount the new physical corpus (including `code11_metadata`), the three merged post-training folders, and use the updated source/binaries. Set the old bucket weights in the cell to the values used on the active checkpoint. Historical ceiling pool sizes in this document do not describe the merged releases.
