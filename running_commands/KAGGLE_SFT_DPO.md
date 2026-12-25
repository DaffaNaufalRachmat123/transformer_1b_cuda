# KAGGLE — SFT → DPO (Auto-Continue, skip pretrain)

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

# Copy SFT/DPO data
for stage in sft dpo; do ln -sfnT "${POST_DATA:?Mount the merged release}/${stage}_train_data" "$DST/${stage}_train_data"; done

# Copy checkpoints (pretrain final + SFT resume)
mkdir -p /kaggle/working/checkpoints
cp "${PRETRAIN_FINAL_DIR:?Use the completed 11.5B save}/ckpt_pretrain_final.safetensors" /kaggle/working/checkpoints/

echo "Copied to $DST"
ls $DST
echo "---"
echo "Checkpoints:"
ls -lh /kaggle/working/checkpoints/
echo "---"
echo "SFT data:"
ls -lh $DST/{sft,dpo}_train_data/
```

## Cell 2: Build

```python
%%bash
cd /kaggle/working/transformer_500m_cuda
mkdir -p build && cd build
cmake .. -DCMAKE_BUILD_TYPE=Release -DCMAKE_CUDA_ARCHITECTURES=75 -DUSE_DDP=ON 2>&1 | tail -15
cmake --build . -j$(nproc) 2>&1 | tail -30
ls -lh train_sft_cuda
cmake --build . --target grad_check -j$(nproc) 2>&1 | tail -5
./grad_check
```

## Cell 3: Run SFT → DPO (Auto-Continue)

> Requires `ckpt_pretrain_final.safetensors` in checkpoint_dir.

```python
import subprocess, os

env = os.environ.copy()
env.pop('CUDA_VISIBLE_DEVICES', None)
env['NCCL_P2P_DISABLE'] = '1'

proc = subprocess.Popen(
    ['python3', 'scripts/train_pipeline.py',
     '--auto_continue',
     '--stages',            'sft,dpo',
     '--checkpoint_dir',    '/kaggle/working/checkpoints',
     '--vocab_dir',         'vocab_9',
     '--bpe',               'bpe_v9.bin',
     '--arch_config',       'config_500m.json',
     '--log_every',         '5',
     # SFT v4 Ultra-Max (631.7K rows, max_seq=1024; Tesla T4 14.6 GB safe batch=4)
     '--sft_dir',           'sft_train_data',
     '--sft_lr',            '2e-5',
     '--sft_epochs',        '2',
     '--sft_batch_size',    '4',
     '--sft_max_seq',       '1024',
     '--sft_warmup',        '200',
     '--sft_save_every',    '300',
     '--sft_upload_every',  '600',
     # DPO Ceiling (23K matched-length pairs, max_seq=1024; Tesla T4 14.6 GB safe batch=2)
     '--dpo_dir',           'dpo_train_data',
     '--dpo_lr',            '5e-6',
     '--dpo_epochs',        '1',
     '--dpo_beta',          '0.1',
     '--dpo_max_margin',    '4.0',
     '--dpo_batch_size',    '2',
     '--dpo_max_seq',       '1024',
     '--dpo_warmup',        '50',
     '--dpo_save_every',    '200',
     '--dpo_upload_every',  '200',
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
```

## Cell 4: Stage 5 — Verifiable RL / GRPO-lite (Coding + Math EN/JA)

```bash
cd /kaggle/working/transformer_500m_cuda
bash scripts/run_rl.sh --ddp
```
