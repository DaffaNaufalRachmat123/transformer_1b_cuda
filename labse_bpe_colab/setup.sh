#!/bin/bash
# setup.sh — sets up LaBSE filter + train_bpe on Google Colab (GPU T4 / L4 / A100).
#
# Run once in a Colab cell:
#     !bash setup.sh
set -euo pipefail
cd "$(dirname "$0")"

echo "=== [1/2] Python deps (sentence-transformers + transformers + torch) ==="
pip install -q -r requirements.txt

echo ""
echo "=== [2/2] Compiling train_bpe (C++17) ==="
command -v c++ >/dev/null 2>&1 || { echo "[ERROR] c++ compiler not found"; exit 1; }
c++ -std=c++17 -O3 -DNDEBUG -pthread -I. -Ibpe \
    -o train_bpe tools/train_bpe.cpp bpe/bpe_tokenizer.cpp

echo ""
echo "=== Ready ==="
echo "  LaBSE filter : python3 filter_parallel_labse.py --help"
echo "  alt filter   : python3 kaggle_labse_filter.py --help"
echo "  BPE trainer  : ./train_bpe --help"
