# Bài Tập Lớn Môn Học Sâu — Đề Tài 9
## Xây dựng mô hình ngôn ngữ nhỏ (mini-GPT) từ đầu cho tiếng Việt

### 1. Thành viên nhóm & Phân công
- **Thành viên 1 — Nguyễn Đức Vũ Bảo:** Pipeline dữ liệu & chuẩn hóa Unicode NFC, Byte-Level BPE Tokenizer (`16.384`), Baseline 1 (`N-gram Add-k`), Instruction-Tuning (SFT cơ sở & SFT có Pretrain Replay), hoàn thiện mô hình cải tiến **`GPT-Deep-27M` (`12L×384 · RoPE`)** và ứng dụng **Web/CLI Demo (`demo.py`)**.
- **Thành viên 2 — Lê Mạnh Cường:** Tự cài đặt kiến trúc GPT Decoder-only (`models/gpt.py`), pipeline huấn luyện `train.py` (AdamW, Cosine LR, AMP FP16, GradAccum), huấn luyện `GPT-L`, `GPT-XL` và thực nghiệm Ablation (`dropout=0`, `RoPE`).
- **Thành viên 3 — Nguyễn Minh Đức:** Cài đặt Baseline 2 (`LSTMLM`), pipeline đánh giá chuẩn `evaluate.py` (PPL/BPB, kiểm chứng SHA-256), thực nghiệm Scaling kích thước (`XS → XL`) & Scaling dữ liệu (`10% / 30% / 100%`), lưới sampling (`generate.py`), phân tích lỗi và chấm mù.

---

### 2. Cấu trúc thư mục dự án
```text
mini_GPT/
├── dataset.py                      # MemmapDataset (.bin uint16) + tùy chọn respect_boundaries
├── train.py                        # Huấn luyện 1 GPU chuẩn (cho bộ đối chiếu Wikipedia 120 MB)
├── train_ddp.py                    # Huấn luyện 1 GPU hoặc đa GPU DDP (cho GPT-Deep-27M)
├── sft_train.py                    # Instruction-Tuning có 18% Pretrain Replay chống quên
├── evaluate.py                     # Đánh giá chuẩn FP32 PPL/BPB & kiểm chứng SHA-256 manifest
├── generate.py                     # Giải mã sinh văn bản (Temperature, Top-k, Top-p, Repetition Penalty, No-Repeat N-gram)
├── demo.py                         # Ứng dụng Web & CLI Demo (so sánh trực tiếp GPT-XL vs GPT-Deep-27M)
├── models/                         # Kiến trúc lõi: gpt.py, lstm_lm.py, ngram.py, factory.py
├── configs/                        # Cấu hình YAML: gpt_xs..xl, ablation, lstm, gpt_deep_27m.yaml
├── scripts/
│   ├── data/                       # download_corpus.py, prepare_data.py, prepare_corpus_multidomain.py, verify_data.py...
│   ├── scaling/                    # make_scaling_configs.py, run_scaling.py, eval_scaling.py, scaling_fit.py...
│   └── evaluation/                 # run_sampling_grid.py, metrics_gen.py, blind_eval.py, aggregate_results.py
├── tests/                          # Bộ kiểm thử tự động (70/70 unit tests)
├── data/processed/                 # Tập chuẩn Wikipedia 120 MB (BPE 16.384)
├── results/                        # Kết quả định lượng, table1.{csv,md,tex}, gen_metrics.json, error_analysis.md
├── runs/                           # Log metrics.jsonl và test_metrics JSON (bao gồm runs/gpt_deep_27m/)
├── figs/                           # Biểu đồ báo cáo (scaling_loglog.png, val_curves.png, gpt_deep_27m_summary.png...)
├── PROJECT_SUMMARY.md              # Tổng hợp đầy đủ số liệu & ví dụ sinh của toàn bộ dự án
├── limitations_and_roadmap.md      # Phân tích hạn chế và kết quả cải tiến GPT-Deep-27M
└── requirements.txt / .gitignore
```

---

### 3. Tóm tắt Kết quả Chính

#### A. Đối chiếu chuẩn trên cùng tập Wikipedia Test 120 MB (`1.174.029` target token, `5.678.413` byte UTF-8)
| Mô hình | Tổng tham số | Phi-Embedding | Test PPL ↓ | Test BPB ↓ |
|---|---:|---:|---:|---:|
| Bigram Add-k (`n=2, k=0.01`, chọn trên `val`) | – | – | `190,4` | `1,566` |
| LSTM (`2 tầng, hidden=640, dropout=0.3`) | `17,05M` | `6,56M` | `217,8` | `1,606` |
| GPT-L (`6L×384, Learned pos`) | `17,04M` | `10,65M` | `112,4` | `1,408` |
| **GPT-XL (`6L×512, Learned pos`)** | `27,44M` | `18,92M` | **`98,7`** | **`1,370`** |

#### B. Cải tiến sản phẩm ở cùng quy mô ~27,5M tham số (`GPT-Deep-27M · 12L×384 · RoPE`)
| Chỉ số | `GPT-XL` (6L×512 · 120 MB) | `GPT-Deep-27M` (12L×384 · 1,57 GB) | Cải thiện |
|---|---:|---:|---|
| Wikipedia Test PPL ↓ | `98,68` | **`22,71`** | **Giảm 4,35×** |
| Wikipedia Test BPB ↓ *(cùng chuẩn UTF-8)* | `1,3697` | **`0,9395`** | **Giảm 31,4%** |
| Test Đa miền (`test`) | – | **`PPL = 22,90` · `BPB = 0,9167`** | `< 1,00 BPB` |
| Wiki PPL sau SFT (chống quên) | `98,68 → 195,11` (`+97,7%`) | **`22,71 → 24,64` (`+8,5%`)** | Khắc phục quên kiến thức |

---

### 4. Hướng dẫn Cài đặt, Tái lập & Chạy Demo

#### Bước 1: Cài đặt môi trường & chạy kiểm thử
```bash
pip install -r requirements.txt
python -m unittest discover -s tests -p "test_*.py"
```

#### Bước 2: Chạy ứng dụng Web Demo trực tiếp
Tải gói trọng số `GPT-Deep-27M` (`best_deep_27m.pt`, `best_deep_27m_sft.pt`, `tokenizer.json`) từ link lưu trữ của nhóm và đặt vào thư mục `runs/gpt_deep_27m/`, sau đó chạy:
```bash
python demo.py
```
Mở trình duyệt tại `http://127.0.0.1:7860` để thử sinh văn bản, hỏi–đáp hoặc so sánh trực tiếp `GPT-XL (6L×512)` với `GPT-Deep-27M (12L×384)`.

#### Bước 3: Tái lập bộ thực nghiệm chuẩn (Wikipedia 120 MB)
```bash
python -m scripts.data.verify_data
python models/ngram.py --n 2 --k 0.01 --prompt "Việt Nam là một"
python train.py --config configs/gpt_xl.yaml --run-dir runs/gpt_xl_repro
python evaluate.py --checkpoint runs/gpt_xl_repro/best.pt --data-dir data/processed --split test --out results/gpt_xl_repro.json
python -m scripts.evaluation.aggregate_results
```

#### Bước 4: Tái lập toàn bộ pipeline `GPT-Deep-27M` (Đa nguồn 1,57 GB + DDP + SFT Replay)
```bash
python scripts/data/prepare_corpus_multidomain.py --out-dir data/processed_multidomain
torchrun --nproc_per_node=2 --standalone train_ddp.py --config configs/gpt_deep_27m.yaml --run-dir runs/gpt_deep_27m
python evaluate.py --checkpoint runs/gpt_deep_27m/best_deep_27m.pt --data-dir data/processed_multidomain --split test_wiki --out runs/gpt_deep_27m/test_metrics_wiki.json
python sft_train.py --checkpoint runs/gpt_deep_27m/best_deep_27m.pt --data-dir data/processed_multidomain --out-dir runs/gpt_deep_27m
```
