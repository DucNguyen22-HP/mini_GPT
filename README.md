# Bài Tập Lớn Môn Học Sâu - Đề Tài 9
## Xây dựng mô hình ngôn ngữ nhỏ (mini-GPT) từ đầu cho tiếng Việt

### 1. Thành viên nhóm & Phân công nhiệm vụ
- **Thành viên 1: Nguyễn Đức Vũ Bảo** (MSSV: `[Điền MSSV]`)
  - *Nhiệm vụ chính:* Xây dựng Data Pipeline, chuẩn hóa Unicode NFC, huấn luyện BPE Tokenizer 16k, cài đặt Baseline 1 (N-gram LM), chuẩn bị dữ liệu Instruction-tuning.
- **Thành viên 2:** `[Họ và tên TV2]` (MSSV: `[Điền MSSV]`)
  - *Nhiệm vụ chính:* Tự cài đặt kiến trúc GPT Decoder-only (Attention, MLP, Pre-LayerNorm, Weight Tying), xây dựng pipeline `train.py` (AdamW, Cosine LR, AMP FP16, GradAccum), huấn luyện mô hình chính (10--30M).
- **Thành viên 3:** `[Họ và tên TV3]` (MSSV: `[Điền MSSV]`)
  - *Nhiệm vụ chính:* Cài đặt Baseline 2 (LSTM LM), pipeline đánh giá Perplexity/BPB, thực nghiệm Scaling Law (khảo sát kích thước mô hình vs loss), xây dựng thuật toán giải mã sinh văn bản (Temperature, Top-$k$, Top-$p$).

---

### 2. Cấu trúc thư mục dự án
```text
BTLDeeplearning/
├── data/
│   ├── raw/                  # Chứa văn bản thô tiếng Việt (Wikipedia dump / txt)
│   ├── processed/            # Tokenizer, manifest, offsets và ba split chuẩn
│   └── instructions.jsonl    # Dữ liệu hỏi-đáp phục vụ Instruction-tuning mở rộng
├── configs/                  # Cấu hình huấn luyện GPT và LSTM
├── runs/                     # Log huấn luyện và checkpoint local
├── scripts/
│   ├── data/                 # Tải, chuẩn bị và kiểm tra dữ liệu
│   ├── scaling/              # Chạy, đánh giá và phân tích scaling
│   └── evaluation/          # Sampling, chấm mù và tổng hợp kết quả
├── models/
│   └── ngram.py              # Baseline 1: Mô hình N-gram LM (Laplace smoothing)
├── train.py                  # Huấn luyện GPT và LSTM
├── evaluate.py               # Đánh giá checkpoint
├── generate.py               # Sinh văn bản từ checkpoint
├── proposal.tex              # Mã nguồn LaTeX bản Proposal 2 trang chuẩn ACL
├── references.bib            # Trích dẫn BibTeX cho 3 bài báo nền tảng
├── dataset.py                # DataLoader np.memmap dùng chung cho cả nhóm
├── requirements.txt          # Danh sách thư viện cần thiết
└── .gitignore                # Bỏ qua file nhị phân nặng, checkpoint mô hình
```

---

### 3. Hướng dẫn cài đặt và Chạy thử nghiệm (Tuần 1)

#### Bước 1: Cài đặt môi trường
```bash
pip install -r requirements.txt
```

#### Bước 2: Chuẩn bị dữ liệu và huấn luyện Tokenizer
Bộ chuẩn nằm trong `data/processed/`. Kiểm tra tokenizer và ba split trước khi chạy thí nghiệm.

```bash
python -m scripts.data.verify_data
```

Chế độ thử nghiệm nhanh tạo văn bản mẫu và dữ liệu đã xử lý dưới `data/demo/`.
```bash
python -m scripts.data.prepare_data --demo
```
Để tái tạo dữ liệu từ Wikipedia trong một thư mục riêng, chạy `python -m scripts.data.download_corpus` rồi chạy `python -m scripts.data.prepare_data --processed_dir data/rebuilt`.

#### Bước 3: Đánh giá Baseline 1 (N-gram Language Model)
```bash
python models/ngram.py --n 3 --prompt "Việt Nam là một"
```

Thêm `--data_dir data/demo/processed` để chạy với dữ liệu mẫu.

#### Bước 4: Trích xuất bảng số liệu thống kê cho Báo cáo
```bash
python -m scripts.data.analyze_corpus
```

Chạy các script từ thư mục gốc của repo. Có thể xem tham số của mỗi script bằng `--help`.

```bash
python -m scripts.data.make_data_subsets
python -m scripts.scaling.run_scaling --dry-run
python -m scripts.evaluation.run_sampling_grid --help
```

---

### 4. Mốc nộp bài Tuần 1: Proposal
Bản Proposal 2 trang theo định dạng ACL được lưu tại mã nguồn `proposal.tex` và trích dẫn tại `references.bib`.
