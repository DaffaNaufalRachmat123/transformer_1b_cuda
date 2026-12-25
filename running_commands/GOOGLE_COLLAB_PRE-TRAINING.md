# Google Colab — Resume Pretrain sampai 11,5B (1× T4)

Gunakan **Runtime → Change runtime type → T4 GPU**. Ini melanjutkan checkpoint aktif, bukan memulai dari nol. Target akhir **11,5B token kumulatif**. Sebelum 9B gunakan `seq=512`, batch 8. Begitu counter mencapai atau melewati 9B, **step berikutnya** otomatis memakai `seq=2048`, batch 1, tanpa restart.

## Siapkan Google Drive

```text
MyDrive/
├── transformer_500m_cuda.zip                    # source terbaru dan tokenizer v9
├── transformer_checkpoints/
│   └── checkpoint_latest.zip                     # hasil upload Kaggle yang mau dilanjutkan
└── corpus_pretrain_v8/                           # isi yang sama dengan corpus-pretrain-update-2
```

`checkpoint_latest.zip` harus berisi `ckpt_pretrain.safetensors`, `ckpt_optim.safetensors`, dan `train_state.txt` dari **satu save yang sama**. Output Colab tetap ditulis ke `MyDrive/transformer_checkpoints/colab_seq512_9b/` (nama lama dipertahankan agar progress Colab tidak tertinggal); ZIP asli tidak diubah. Tidak perlu mengunggah `.env` atau kredensial Drive.

Jika perlu membuat ulang ZIP source, jalankan dari root repo di Mac:

```bash
OUT="$HOME/Downloads/transformer_500m_cuda.zip"
test ! -e "$OUT" && {
  git ls-files -- CMakeLists.txt config_500m.json bpe cuda transformer tools \
    infer_cpp vocab_9 bpe_v9.bin scripts/preflight_pretrain.py \
    scripts/bpe_reference.py scripts/code11/resume.py | zip "$OUT" -@
}
```

Jika ZIP dengan nama itu sudah ada, pindahkan arsip lama sebelum membuat yang baru. Korpus tidak ikut masuk ZIP.

## Cell 1 — Mount Drive dan cek GPU

```python
from google.colab import drive
from pathlib import Path
import subprocess

drive.mount('/content/drive')
ROOT = Path('/content/drive/MyDrive')
WORK_DIR = Path('/content/transformer_500m_cuda')
SOURCE_ZIP = ROOT / 'transformer_500m_cuda.zip'
SEED_ZIP = ROOT / 'transformer_checkpoints/checkpoint_latest.zip'
CKPT_DIR = SEED_ZIP.parent / 'colab_seq512_9b'
CORPUS = ROOT / 'corpus_pretrain_v8'
SWITCH_AT = 9_000_000_000
TARGET = 11_500_000_000

gpus = subprocess.check_output(
    ['nvidia-smi', '--query-gpu=name', '--format=csv,noheader'], text=True,
).splitlines()
assert len(gpus) == 1 and 'T4' in gpus[0], gpus
print(gpus[0])
```

## Cell 2 — Extract source dan load checkpoint

```python
import shutil
import tempfile
from zipfile import ZipFile

WORK_DIR.mkdir(exist_ok=True)
with ZipFile(SOURCE_ZIP) as z:
    if 'CMakeLists.txt' in z.namelist():
        z.extractall(WORK_DIR)
    else:
        assert 'transformer_500m_cuda/CMakeLists.txt' in z.namelist(), 'Layout ZIP source tidak dikenal'
        z.extractall(WORK_DIR.parent)

FILES = ('ckpt_pretrain.safetensors', 'ckpt_optim.safetensors', 'train_state.txt')
if not CKPT_DIR.exists():
    with tempfile.TemporaryDirectory(prefix='.colab-seed-', dir=SEED_ZIP.parent) as tmp:
        stage = Path(tmp) / 'checkpoint'
        stage.mkdir()
        with ZipFile(SEED_ZIP) as z:
            for name in FILES:
                with z.open(name) as src, (stage / name).open('wb') as dst:
                    shutil.copyfileobj(src, dst, length=8 * 1024 * 1024)
        stage.rename(CKPT_DIR)

assert all((CKPT_DIR / name).is_file() for name in FILES), 'Checkpoint tidak lengkap'
assert CORPUS.is_dir(), CORPUS
assert (WORK_DIR / 'bpe_v9.bin').is_file(), 'bpe_v9.bin tidak ada di ZIP source'
print(CKPT_DIR)
```

Jika runtime restart, cell ini **tidak menimpa checkpoint kerja** dengan ZIP Kaggle.

## Cell 3 — Build trainer dan infer

```python
def run(*cmd):
    subprocess.run(cmd, cwd=WORK_DIR, check=True)

run('cmake', '-S', '.', '-B', 'build', '-DCMAKE_BUILD_TYPE=Release',
    '-DCMAKE_CUDA_ARCHITECTURES=75', '-DUSE_DDP=OFF')
run('cmake', '--build', 'build', '--target', 'train_pretrain_cuda', 'grad_check', '-j2')
run('./build/grad_check')
run('cmake', '-S', 'infer_cpp', '-B', 'build_infer', '-DCMAKE_BUILD_TYPE=Release')
run('cmake', '--build', 'build_infer', '-j2')
```

Jangan lanjut jika build atau `grad_check` gagal.

## Cell 4 — Preflight corpus, tokenizer, dan checkpoint

```python
import sys

sys.path.insert(0, str(WORK_DIR / 'scripts'))
from code11.resume import tensor_header

def read_state():
    return dict(line.split('=', 1) for line in (CKPT_DIR / 'train_state.txt').read_text().splitlines()
                if '=' in line)

finals = [CKPT_DIR / f'ckpt_{kind}_final.safetensors' for kind in ('pretrain', 'optim')]
state = read_state()
done = int(state['tokens_processed'])
assert 5_000_000_000 <= done < TARGET, f'Save bukan run yang aktif, atau sudah mencapai 11,5B: {done:,}'
assert int(state['tok_fingerprint']) != 0, 'Checkpoint tidak punya fingerprint tokenizer'
assert not any(p.exists() for p in finals), 'Ada checkpoint final; baca catatan resume di bawah'
tensor_header(CKPT_DIR / FILES[0], 'F16')
tensor_header(CKPT_DIR / FILES[1], 'F32')
run(sys.executable, 'scripts/preflight_pretrain.py', '--vocab_dir', 'vocab_9',
    '--bpe', 'bpe_v9.bin', '--data_dir', str(CORPUS), '--max_seq', '512')
next_seq = 512 if done < SWITCH_AT else 2048
print(f"Step {state['step']} | {done:,} token | seq berikutnya: {next_seq} | sisa menuju 11,5B: {TARGET - done:,}")
```

## Cell 5 — Train dan simpan langsung ke Drive

```python
import os
import signal

BATCH = 8  # Hanya untuk seq=512. Jika OOM di fase ini, coba 7 setelah cek checkpoint.
assert int(read_state()['tokens_processed']) < TARGET, 'Target 11,5B sudah tercapai'
assert not any(p.exists() for p in finals), 'Ada checkpoint final; baca catatan resume di bawah'

env = os.environ.copy()
env.pop('CUDA_VISIBLE_DEVICES', None)
env.pop('TW_TRAIN_STOP_FILE', None)
env.pop('TW_EXTEND_10B', None)
env.update(
    TW_W_JA='0.300', TW_W_EN='0.260', TW_W_CODE='0.145',
    TW_W_MATH='0.140', TW_W_MIXED='0.155',  # total 1.000
    TW_W_TS='0', TW_W_GO='0', TW_W_PY='0',
    TW_SEQ_SWITCH_TOKENS=str(SWITCH_AT), TW_SEQ_SWITCH_LEN='2048',
    TW_SEQ_SWITCH_BATCH='1', TW_UPLOAD_INTERVAL_SEC='0',
)

cmd = [
    'stdbuf', '-oL', '-eL', './build/train_pretrain_cuda',
    '--checkpoint_dir', str(CKPT_DIR), '--data_dir', str(CORPUS),
    '--vocab_dir', 'vocab_9', '--bpe', 'bpe_v9.bin', '--arch_config', 'config_500m.json',
    '--batch_size', str(BATCH), '--seq', '512', '--max_tokens', str(TARGET),
    '--lr', '1e-4', '--grad_clip', '0.5', '--loss_scale', '4096', '--safety', 'light',
    '--save_every', '2800', '--log_every', '10',
    '--upload_every', '0', '--upload_script', '/bin/true',
    '--eval_every_tokens', '200000000', '--eval_infer_bin', './build_infer/infer',
    '--resume',
]

with subprocess.Popen(cmd, cwd=WORK_DIR, env=env, stdout=subprocess.PIPE,
                      stderr=subprocess.STDOUT, text=True, bufsize=1,
                      start_new_session=True) as proc:
    try:
        for line in proc.stdout:
            print(line, end='', flush=True)
    except KeyboardInterrupt:
        if proc.poll() is None:
            proc.send_signal(signal.SIGINT)
        for line in proc.stdout:
            print(line, end='', flush=True)
    rc = proc.wait()

print(f'EXIT CODE: {rc}')
if rc != 0:
    raise RuntimeError('Trainer gagal. Jika OOM sebelum 9B, coba batch 7; setelah switch batch sudah 1.')
assert all(p.is_file() for p in finals), 'Checkpoint final belum lengkap'
state = read_state()
done = int(state['tokens_processed'])
print(f"{'Target tercapai' if done >= TARGET else 'Stop manual'}: {done:,} token, step {state['step']}")
```

- **Awal run dan transisi:** cek `GPU: Single x1` dan `[RESUME] Restored`. Di ambang 9B, cari `[PHASE] Switching to seq_len=2048 batch=1`. Kalau resume dari checkpoint yang sudah 9B atau lebih, trainer juga menerapkan transisi sebelum step pertama, meskipun banner awal masih menampilkan `Seq: 512`. Trainer dipanggil langsung karena `train_pipeline.py` menurunkan batch 8 ke 7 di T4.
- **Bobot dan LR:** lima bobot Stage A tetap dipakai pada kedua fase; tidak ada perubahan bobot otomatis. Target scheduler kembali 11,5B, peak LR tetap `1e-4`, dan trainer memakai `extension_anchor` jika tersimpan di checkpoint.
- **Save tanpa upload:** save periodik setiap 2.800 step dan save final sama-sama masuk ke Drive. `/bin/true` menggantikan uploader bawaan, termasuk panggilan final dan eval. Pesan `[UPLOAD] Final upload...` masih bisa tercetak, tetapi tidak ada upload API, ZIP baru, atau watchdog Kaggle.
- **Resume setelah stop manual yang sukses atau setelah run lama berhenti di 9B:** pasangkan `ckpt_pretrain_final.safetensors` dan `ckpt_optim_final.safetensors` dengan `train_state.txt` dari folder output yang sama. Jika masih di bawah 11,5B, pindahkan kedua file `_final` ke nama aktif tanpa `_final` setelah validasi dengan `tensor_header` (F16 untuk model, F32 untuk optimizer). Jika runtime mati di tengah save dan pasangan file tidak jelas, gunakan backup yang diketahui lengkap; jangan mencampur save periodik dan final.
