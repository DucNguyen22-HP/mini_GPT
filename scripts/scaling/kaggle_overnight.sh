#!/usr/bin/env bash
# Script chạy trọn bộ thí nghiệm thống nhất GPT-Deep-27M qua đêm trên Kaggle 2x T4:
#   - Tự tìm data/processed_v3_xxl (train.bin, val.bin, test.bin, test_wiki.bin, *_offsets.npy, tokenizer.json)
#     và checkpoint best_deep_27m.pt trong /kaggle/input/ để tạo symlink (không tốn dung lượng copy).
#   - Chạy lần lượt theo thứ tự ưu tiên:
#       prepare (tự bỏ qua nếu đã có .bin) -> subsets -> bigram -> anchor (Deep 100%)
#       -> model_scaling (LSTM, XS, S, M, L) -> data_scaling (10%, 30%)
#       -> ablation_core (Learned Pos, Dropout 0.1) -> sft_ablation (0% replay)
#       -> ablation_xl (6x512) -> eval -> analyze
#   - Nén toàn bộ kết quả, bảng LaTeX, biểu đồ và metrics log ra /kaggle/working/deep_27m_suite_results.zip.

set -euo pipefail

REPO_DIR="${1:-/kaggle/working/mini_GPT}"
cd "$REPO_DIR"

echo "=== [1/4] Kiểm tra GPU ==="
nvidia-smi --query-gpu=name,memory.total --format=csv,noheader || true

echo "=== [2/4] Nối dữ liệu & checkpoint từ /kaggle/input ==="
TRAIN_BIN="$(find /kaggle/input -name 'train.bin' 2>/dev/null | head -n 1 || true)"
if [ -n "$TRAIN_BIN" ]; then
    DATA_SRC="$(dirname "$TRAIN_BIN")"
    echo "[+] Tìm thấy corpus gốc tại: $DATA_SRC"
    mkdir -p data/processed_multidomain
    for f in "$DATA_SRC"/*; do
        base="$(basename "$f")"
        ln -sfn "$f" "data/processed_multidomain/$base"
    done
    ls -lh data/processed_multidomain/
else
    echo "[!] Không thấy train.bin trong /kaggle/input — bước prepare sẽ tự tải & dựng corpus mới."
fi

CKPT_30K="$(find /kaggle/input -name 'best_deep_27m.pt' 2>/dev/null | head -n 1 || true)"
if [ -n "$CKPT_30K" ]; then
    echo "[+] Tìm thấy checkpoint 30k tại: $CKPT_30K"
    mkdir -p runs/gpt_deep_27m
    ln -sfn "$CKPT_30K" runs/gpt_deep_27m/best_deep_27m.pt
    if [ -f "data/processed_multidomain/tokenizer.json" ]; then
        ln -sfn "$REPO_DIR/data/processed_multidomain/tokenizer.json" runs/gpt_deep_27m/tokenizer.json
    fi
else
    echo "[!] Không thấy best_deep_27m.pt trong /kaggle/input — bước SFT 0% replay sẽ fallback sang scale_27m/best.pt."
fi

echo "=== [3/4] Chạy pipeline 11 GPU run + Bigram CPU + SFT 0% Replay ==="
python scripts/scaling/run_deep_27m_suite.py \
    --stages all \
    --nproc 2 \
    --device cuda \
    --eval-after-each \
    --max-hours 1.5

echo "=== [4/4] Đóng gói kết quả tải về ==="
OUT_ZIP="/kaggle/working/deep_27m_suite_results.zip"
rm -f "$OUT_ZIP"
zip -r "$OUT_ZIP" \
    results/deep_27m_suite \
    figs/deep_27m_*.pdf \
    figs/deep_27m_*.png \
    data/processed_multidomain/subsets/manifest.json \
    runs/deep_27m_suite/*/metrics.jsonl \
    runs/deep_27m_suite/*/config.yaml \
    runs/deep_27m_suite/ablation_sft_no_replay/sft_metrics.jsonl \
    runs/deep_27m_suite/ablation_sft_no_replay/sft_test_metrics_wiki.json || true

ls -lh "$OUT_ZIP" || true
echo "=== HOÀN TẤT ==="
