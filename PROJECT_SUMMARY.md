# Tổng Hợp Toàn Bộ Dự Án — Mini-GPT Tiếng Việt Từ Đầu

**Môn học:** Học sâu (Deep Learning) — Đề tài 9: *Xây dựng mô hình ngôn ngữ nhỏ (mini-GPT) từ đầu cho tiếng Việt*  
**Nhóm thực hiện:**
- **Thành viên 1 (TV1) — Nguyễn Đức Vũ Bảo:** Xây dựng pipeline dữ liệu & Byte-Level BPE Tokenizer (`16.384`), cài đặt & quét siêu tham số Baseline 1 (N-gram Add-k), Instruction-Tuning (SFT cơ sở & SFT có Pretrain Replay), hoàn thiện mô hình cải tiến **GPT-Deep-27M (`12L×384 · RoPE`)** và ứng dụng **Web/CLI Demo (`demo.py`)**.
- **Thành viên 2 (TV2) — Lê Mạnh Cường:** Tự cài đặt kiến trúc GPT Decoder-only (`models/gpt.py`), pipeline huấn luyện `train.py` (AdamW, Cosine LR, FP16, GradAccum), huấn luyện `GPT-L`, `GPT-XL` và thực nghiệm Ablation (`dropout 0`, `RoPE`).
- **Thành viên 3 (TV3) — Nguyễn Minh Đức:** Cài đặt Baseline 2 (`LSTMLM`), pipeline đánh giá chuẩn `evaluate.py` (PPL/BPB, kiểm chứng SHA-256), thực nghiệm Scaling kích thước (`XS → XL`) và Scaling dữ liệu (`10% / 30% / 100%`), lưới sinh văn bản (`generate.py`), phân tích lỗi và chấm mù.

---

## 1. Mục tiêu & Quy ước Tên gọi các Phiên bản trong Dự án

Để tránh nhầm lẫn, toàn bộ báo cáo phân tách rõ **2 cấu hình thực nghiệm chính** (cùng giữ đúng giới hạn **10–30 triệu tham số** của Đề tài 9):

| Tên gọi chuẩn | Kiến trúc & Quy mô | Corpus & Ngân sách huấn luyện | Vai trò trong dự án |
|---|---|---|---|
| **Cấu hình Chuẩn (`GPT-XL · 6L×512`)** | 6 tầng × 512, 8 head, Learned pos, `dropout=0.1`, `block=256` (**`27,44M`** tham số) | **Wikipedia 120 MB** (`23,51M` tok train), train `2.500` bước = **`20,48M`** lượt token | Mốc đối chiếu công bằng cùng `Bigram Add-k`, `LSTM`, `GPT-L` và bộ thí nghiệm Scaling / Ablation. |
| **Cấu hình Cải tiến (`GPT-Deep-27M · 12L×384 · RoPE`)** | 12 tầng × 384, 6 head, **RoPE**, `dropout=0.0`, `block=512`, scaled residual init (**`27,59M`** tham số) | **Đa nguồn sạch 1,57 GB** (Wiki lọc stub + FineWeb-2, `310,12M` tok train), train `30.000` bước = **`983,04M`** lượt token | Bản hoàn thiện chất lượng sinh ở **cùng quy mô ~27,5M tham số**, hạ Wiki BPB `1,3697 → 0,9395` (`-31,4%`) và Wiki PPL `98,68 → 22,71` (`-4,35×`). |
| **SFT Cơ sở (`GPT-XL-SFT · 3,5k`)** | Fine-tune từ `GPT-XL (6L×512)` | `3.500` mẫu `vi-alpaca`, LR cố định `5e-5`, **không replay** | Khảo sát ban đầu khả năng học khuôn hỏi–đáp và phát hiện lỗi quên kiến thức nền. |
| **SFT Cải tiến (`GPT-Deep-27M-SFT · 8k + Replay`)** | Fine-tune từ `GPT-Deep-27M (12L×384)` | `8.000` mẫu lọc sâu + **`18%` Pretrain Replay**, Warmup + Cosine LR (`3e-5 → 3e-6`) | Khắc phục triệt để quên kiến thức nền (Wiki PPL chỉ tăng `+8,5%` thay vì `+97,7%`) và cải thiện rõ câu trả lời thực tế. |

---

## 2. Cấu trúc Thư mục Dự án (Thuần Python/YAML, không chứa `.ipynb`)

```text
mini_GPT/
├── dataset.py                      # MemmapDataset (.bin uint16) + tùy chọn respect_boundaries
├── train.py                        # Huấn luyện chuẩn 1 GPU (cho bộ đối chiếu Wikipedia 120 MB)
├── train_ddp.py                    # Huấn luyện 1 GPU hoặc đa GPU DDP (cho GPT-Deep-27M)
├── sft_train.py                    # Instruction-Tuning có Pretrain Replay (cho GPT-Deep-27M-SFT)
├── evaluate.py                     # Đánh giá chuẩn FP32 PPL/BPB, kiểm chứng SHA-256 manifest
├── generate.py                     # Giải mã sinh văn bản (Temperature, Top-k, Top-p, Repetition Penalty, No-Repeat N-gram)
├── demo.py                         # Ứng dụng Web & CLI Demo so sánh trực tiếp GPT-XL (6L) vs GPT-Deep-27M (12L)
│
├── models/                         # Kiến trúc lõi: gpt.py, lstm_lm.py, ngram.py, factory.py
├── configs/                        # Cấu hình YAML: gpt_xs..xl, ablation, lstm, gpt_deep_27m.yaml
├── scripts/
│   ├── data/                       # download_corpus.py, prepare_data.py, prepare_corpus_multidomain.py, prepare_instructions.py, verify_data.py...
│   ├── scaling/                    # make_scaling_configs.py, run_scaling.py, eval_scaling.py, scaling_fit.py, analyze_data_scaling.py
│   └── evaluation/                 # run_sampling_grid.py, metrics_gen.py, blind_eval.py, aggregate_results.py
├── tests/                          # Bộ kiểm thử tự động (70/70 unit tests PASS)
├── data/processed/                 # Tập chuẩn Wikipedia 120 MB (BPE 16.384)
├── results/                        # Toàn bộ bảng kết quả định lượng, gen_metrics.json, error_analysis.md
├── runs/                           # Log metrics.jsonl và test_metrics JSON của tất cả mô hình
├── figs/                           # Toàn bộ biểu đồ báo cáo (scaling_loglog.png, val_curves.png, gpt_deep_27m_summary.png...)
└── PROJECT_SUMMARY.md / limitations_and_roadmap.md / README.md / requirements.txt
```

---

## 3. Dữ liệu & Byte-Level BPE Tokenizer

| Đặc trưng | Tập Chuẩn (Wikipedia 120 MB) | Tập Mở rộng Đa nguồn (1,57 GB) |
|---|---|---|
| **Nguồn dữ liệu** | Wikipedia tiếng Việt (`20231101.vi`) | ~650 MB Wikipedia tiếng Việt tinh lọc + ~850 MB **FineWeb-2 tiếng Việt (`vie_Latn`)** |
| **Tiền xử lý** | Unicode NFC, bỏ đoạn `< 50` ký tự, giữ ranh giới `<\|doc_sep\|>` | NFC, cắt đuôi bài (`Xem thêm`, `Tham khảo`, `Liên kết ngoài`, `Chú thích`), xóa ký tự ngoại ngữ, lọc bảng Infobox, lọc bài `< 500` ký tự, **loại bài stub bot** (*bọ cánh cứng, tiểu hành tinh, xã Pháp…*), khử trùng lặp MD5 |
| **Tokenizer** | Byte-Level BPE `16.384` (học chỉ trên `train`), `4,87` bytes/token | Byte-Level BPE `16.384` (học chỉ trên `train`), `~4,93` bytes/token |
| **Chia tập theo bài viết** | `train`: `23.514.725` tok (90,5%)<br>`val`: `1.297.292` tok (5,0%)<br>`test`: `1.174.030` tok (4,5%) | `train`: `284.834` bài (`310.119.640` tok)<br>`val`: `2.906` bài (`3.145.553` tok)<br>`test` (đa miền): `2.906` bài (`3.047.567` tok)<br>`test_wiki` (thuần Wiki): `1.500` bài (`2.032.605` tok) |

---

## 4. Kết quả Thực nghiệm Đối chiếu trên Tập Chuẩn (Wikipedia 120 MB)

### 4.1. Bảng 1 — So sánh Chính trên Wikipedia Test (`1.174.029` target token, `5.678.413` byte UTF-8)

| Mô hình | Kiến trúc chính | Tổng tham số | Phi-Embedding | Mean NLL (nats) ↓ | Test PPL ↓ | Test BPB ↓ |
|---|---|---:|---:|---:|---:|---:|
| **Bigram Add-k** (`n=2, k=0.01`) | Đếm tần suất + Add-k (chọn trên `val`) | — | — | `5,2490` | `190,37` | `1,5657` |
| **LSTM LM** | 2 tầng, `hidden=640`, `dropout=0.3`, weight tying | `17,05M` | `6,56M` | `5,3835` | `217,78` | `1,6058` |
| **GPT-L (6L×384)** | 6 tầng × 384, 6 head, `block=256`, Learned pos | `17,04M` | `10,65M` | `4,7219` | `112,38` | `1,4085` |
| **GPT-XL (6L×512)** | 6 tầng × 512, 8 head, `block=256`, Learned pos | `27,44M` | `18,92M` | **`4,5919`** | **`98,68`** | **`1,3697`** |

> **Chi tiết quét N-gram Add-k trên validation (`results/ngram.csv`):**
> - `2-gram (k=0.01)` tốt nhất trên `val` (`Val PPL = 198,56` → `Test PPL = 190,37`, `BPB = 1,5657`).
> - `3-gram (k=0.001)` (`Val 412,46` / `Test 345,57`), `4-gram` (`Test 1.614,80`), `5-gram` (`Test 4.934,63`) tăng vọt do thưa dữ liệu không có backoff Kneser–Ney.
> - **Ghi chú về LSTM:** Với 1 cấu hình mặc định (`dropout=0.3`, `weight_decay=0.1`, `LR=1e-3`, 2.500 bước), LSTM chưa tối ưu siêu tham số nên có PPL cao hơn Bigram trong bảng chạy chuẩn.

### 4.2. Khảo sát Scaling Kích thước Mô hình (`XS → XL`, cùng ngân sách `20,48M` token)

| Cỡ mô hình | Số seed | Tham số phi-embedding ($N$) | Mean Test NLL (nats) ↓ | Độ lệch chuẩn |
|---|---:|---:|---:|---:|
| **GPT-XS** | 3 | `396.800` | `5,5173` | `± 0,0041` |
| **GPT-S** | 3 | `1.779.840` | `5,1980` | `± 0,0031` |
| **GPT-M** | 3 | `4.739.072` | `4,9825` | `± 0,0051` |
| **GPT-L** | 1 | `10.647.552` | `4,7219` | — |
| **GPT-XL** | 1 | `18.915.328` | `4,5919` | — |

- Khớp luật lũy thừa $L(N) = a \cdot N^{-b}$ (`results/scaling_fit.json`): $a \approx 10,30$, $b \approx 0,0479$ (CI 95% bootstrap: `[0,0477, 0,0481]`), $R^2 = 0,9894$, $\text{RMSE} = 0,0341$. Hình: [scaling_loglog.png](file:///c:/Users/Nguyen%20Duc%20Vu%20Bao/Desktop/mini_GPT/figs/scaling_loglog.png).

### 4.3. Khảo sát Scaling Dữ liệu trên `GPT-L` (cùng 2.500 bước, `seed=42`)

| Mức dữ liệu train | Token train | Số epoch lặp | Test PPL ↓ | Test BPB ↓ | Chênh `val − train` cuối run |
|---|---:|---:|---:|---:|---:|
| **10%** | `2,40M` | `8,53` | `129,71` | `1,4512` | `0,6038` nat |
| **30%** | `6,93M` | `2,95` | `118,17` | `1,4234` | `0,2732` nat |
| **100%** | `23,51M` | `0,87` | **`112,38`** | **`1,4085`** | **`0,1113` nat** |

### 4.4. Thực nghiệm Ablation trên `GPT-L` (FP32 Validation ở bước 2.500, `runs/gpt_l_ablation_summary.json`)

| Biến thể | Tổng tham số | Val Loss (nats) ↓ | Val PPL ↓ | Chênh lệch Loss |
|---|---:|---:|---:|---:|
| **Mặc định:** Learned pos + `dropout = 0.1` | `17,04M` | `4,8175` | `123,66` | `0,0000` |
| **Tắt Dropout:** Learned pos + `dropout = 0.0` | `17,04M` | `4,7238` | `112,59` | `-0,0938` |
| **Dùng RoPE:** RoPE + `dropout = 0.1` | `16,94M` | **`4,6404`** | **`103,58`** | **`-0,1772`** |

### 4.5. Đánh giá Chất lượng Sinh & Phân tích Lỗi trên Cấu hình Chuẩn
- **Hiệu quả Sampling (`results/gen_metrics.json`):** Trên `GPT-L`, giải mã `greedy` bị lặp 4-gram tới **`72,81%`** (Bigram `82,43%`, LSTM `63,68%`). Khi chuyển sang `top-p = 0,95`, tỷ lệ lặp 4-gram giảm mạnh còn **`0,24%`** (`distinct-2` tăng từ `0,174 → 0,782`).
- **Chấm mù & SFT Cơ sở (`GPT-XL-SFT · 3,5k`):** Dù giảm lặp bề mặt, chất lượng ngữ nghĩa của cấu hình chuẩn 120 MB vẫn thấp (điểm mạch lạc chấm mù `GPT-L / N-gram / LSTM` chỉ `1,18 / 1,05 / 1,00` trên thang 5, `QWK ≈ 0,20`). Ở `GPT-XL-SFT (3,5k)`, `val_ppl` giảm `104,71 → 29,67`, trên 20 câu held-out thắng `7 / 20` (đạt định dạng `1 → 7`, nội dung `0 → 1`), nhưng bị **quên kiến thức nền nghiêm trọng** (Wiki PPL vọt từ `98,68 → 195,11`, tăng `+97,7%`).

---

## 5. Phân tích Nguyên nhân & Kết quả Bản Cải tiến `GPT-Deep-27M (12L×384 · RoPE)`

### 5.1. 5 nút thắt của cấu hình chuẩn `GPT-XL (6L×512)`
1. **Thiếu dữ liệu huấn luyện (Undertraining):** `GPT-XL (27,44M)` mới học `20,48M` lượt token (`0,75` tok/param — thấp hơn ~25× ngưỡng Chinchilla).
2. **Dữ liệu nhỏ & lẫn rác Wikipedia:** 120 MB đơn miền, chưa cắt `Xem thêm / Liên kết ngoài`, còn ký tự ngoại ngữ, bảng Infobox và nhiều bài stub do bot sinh.
3. **Kiến trúc nông & cắt xuyên ranh giới bài:** `6 tầng × 512`, Learned pos, `dropout 0.1`, `block 256`, cắt ngẫu nhiên qua biên giữa 2 bài (`respect_boundaries=False`) gây trôi chủ đề.
4. **SFT quên kiến thức & thiên lệch danh sách:** Không có replay, lẫn code và quá nhiều mẫu liệt kê `1. 2. 3.`.
5. **Thiếu cơ chế chống lặp khi sinh:** Chưa có `repetition_penalty` và `no_repeat_ngram_size`.

### 5.2. So sánh Định lượng ở cùng Quy mô ~27,5M Tham số
- **Pretrain (`configs/gpt_deep_27m.yaml`, `train_ddp.py`):** **`GPT-Deep-27M`** (`12 tầng × 384`, `6 head`, `RoPE`, `dropout 0.0`, `block 512`, scaled residual init `std = 0,02 / √24`), tổng **`27.585.792` tham số** (`21,29M` phi-embedding — giữ nguyên 100% `models/gpt.py`). Huấn luyện trên 2 GPU T4 (DDP, FP16) trong **`30.000` bước = `983,04M` lượt token** (~`35,6` tok/param, `respect_boundaries=True`).
- **SFT Cải tiến (`sft_train.py`):** `8.000` mẫu `vi-alpaca` lọc sâu (bỏ code, kiểm tra mật độ dấu tiếng Việt, giới hạn `≤ 15%` mẫu danh sách) + **`18%` Pretrain Replay** + Warmup & Cosine LR (`3e-5 → 3e-6`), 3 epoch.

| Chỉ số so sánh trực tiếp (cùng quy mô ~27,5M tham số) | `GPT-XL` (6L×512 · 120MB) | `GPT-Deep-27M` (12L×384 · RoPE · 1,57GB) | Mức cải thiện |
|---|---:|---:|---|
| **Dữ liệu train sạch** | `23,51M` tok (120 MB) | **`310,12M` tok (1,53 GB đa nguồn)** | **× 13,2** |
| **Tổng token huấn luyện** | `20,48M` (`0,75` tok/param) | **`983,04M` (`35,6` tok/param)** | **× 48,0** |
| **Wikipedia Test PPL ↓** | `98,68` | **`22,71`** | **Giảm 4,35×** |
| **Wikipedia Test BPB ↓** *(so công bằng UTF-8)* | `1,3697` | **`0,9395`** | **Giảm 31,4%** |
| **Test Đa miền (`test`)** | — | **`PPL = 22,90` · `BPB = 0,9167`** | Vượt mốc `< 1,00 BPB` |
| **SFT Val PPL ↓** *(Epoch 0 → 3)* | `104,71 → 29,67` | **`10,26 → 6,92 → 6,61 → 6,56`** | **Giảm 4,5×**, không overfit |
| **Chống quên (Wiki PPL sau SFT)** | `98,68 → 195,11` (**`+97,7%`**) | **`22,71 → 24,64` (`+8,5%`, `BPB = 0,9641`)** | **Khắc phục triệt để quên kiến thức** |

Biểu đồ hội tụ & đối chiếu tổng hợp: [gpt_deep_27m_summary.png](file:///c:/Users/Nguyen%20Duc%20Vu%20Bao/Desktop/mini_GPT/figs/gpt_deep_27m_summary.png).

### 5.3. Đánh giá Định lượng Chất lượng Sinh trên Bộ 20 Prompt Chuẩn (`prompts/prompts_vi.json`, lưu tại `results/gpt_deep_27m_gen_metrics.json`)

| Mô hình & Chế độ giải mã | Số mẫu | `Distinct-1` ↑ | `Distinct-2` ↑ | `Distinct-3` ↑ | `Repetition 4-gram` ↓ | `Self-BLEU` ↓ |
|---|---:|---:|---:|---:|---:|---:|
| `GPT-L (6L · 120MB)` — `greedy` | 20 | `0,1054` | `0,1742` | `0,2139` | `72,81%` | — |
| **`GPT-Deep-27M (12L · 1,57GB)` — `greedy`** | 20 | **`0,2255`** | **`0,3969`** | **`0,4690`** | **`48,17%`** | — |
| `GPT-L (6L · 120MB)` — `top-p 0.95` | 100 | `0,2394` | `0,7816` | `0,9407` | `0,24%` | `0,0859` |
| **`GPT-Deep-27M` — `top-p 0.95`** | 40 | **`0,3856`** | **`0,8489`** | **`0,9605`** | `0,75%` | **`0,0267`** |
| **`GPT-Deep-27M` — `t=0.7, top-p 0.9, rp=1.15, nr=3`** | 40 | **`0,3838`** | **`0,8587`** | **`0,9755`** | **`0,00%`** | **`0,0445`** |

- Ngay cả ở `greedy` thuần, `GPT-Deep-27M` đã tăng gấp đôi độ giàu từ vựng (`Distinct-1: 0,105 → 0,226`, `Distinct-2: 0,174 → 0,397`) và giảm mạnh lặp 4-gram từ `72,81% → 48,17%`.
- Khi bật cấu hình giải mã khuyến nghị (`t=0.7, top-k=40, top-p=0.9, repetition_penalty=1.15, no_repeat_ngram=3`), tỷ lệ lặp 4-gram đạt **`0,00%`**, `Distinct-3` đạt **`0,9755`** và `Self-BLEU` chỉ `0,0445`.

---

## 6. Ví dụ Sinh Văn bản Thực tế (Đối chứng trực tiếp, cùng `seed=42`)

### 6.1. Tiếp tục đoạn văn (Pretrain)
- **Prompt:** `Hà Nội là thủ đô của Việt Nam,`
  - **`GPT-XL (6L×512 · 120MB)`:** *"Hà Nội là thủ đô của Việt Nam, Việt Nam là một trong những năm sau, Việt Nam đã được xem là "thức thủ lĩnh" của Việt Nam. Năm 1629, ông tham gia Đảng Cộng sản Việt Nam khóa I..."* *(lặp từ nặng, vô nghĩa, nhảy sang tiểu sử nhân vật)*.
  - **`GPT-Deep-27M (12L×384 · RoPE)`:** *"Hà Nội là thủ đô của Việt Nam, nơi đã được thành lập từ thời Lý - Trần. Lịch sử: Theo sách Lịch sử Việt Nam (1821-1828), thời Lê sơ, năm thứ 3 thời Lê Sơ, vua Lê Thái Tổ... đã có công khai khẩn hoang ở khu vực phía tây sông Hồng, sau đó lại xây dựng một làng nhỏ ở giữa..."* *(ngữ pháp mượt, giữ đúng chủ đề lịch sử Hà Nội & sông Hồng, 0% rác)*.

### 6.2. Hỏi – Đáp (Instruction-Tuning SFT)
- **Câu hỏi 1:** `Hà Nội là thủ đô của nước nào?`
  - **`GPT-XL-SFT (3,5k · không replay)`:** *"1. Hà Nội là thủ đô của Việt Nam. 2. Hà Nội là thủ đô của Việt Nam. 3. Hà Nội, Hà Nội. 5. Hà Nội. Hà Nội..."* *(kẹt vòng lặp liệt kê)*.
  - **`GPT-Deep-27M-SFT (8k + 18% Replay)`:** **`Thủ đô của Việt Nam là Hà Nội.`** *(chính xác, ngắn gọn, tự dừng đúng EOS)*.
- **Câu hỏi 2:** `Hãy nêu một vài lợi ích của việc đọc sách mỗi ngày.`
  - **`GPT-XL-SFT (3,5k · không replay)`:** *"Một ví dụ về việc đọc sách có thể sử dụng một cách đọc sách từ những cách đọc sách và đọc sách. Bạn có thể đọc sách này không?"* *(lặp vô nghĩa)*.
  - **`GPT-Deep-27M-SFT (8k + 18% Replay)`:** *"Đọc sách là một kỹ năng tuyệt vời để làm việc và giải trí. Nó giúp chúng ta rèn luyện khả năng tập trung, tìm hiểu về thế giới xung quanh và khám phá thế giới mới. Ngoài ra, nó còn giúp bạn tạo ra những bài học bổ ích cho cuộc sống hàng ngày."* *(mạch lạc, tự nhiên, đúng trọng tâm)*.

---

## 7. Hướng dẫn Tái lập & Chạy Demo

```powershell
# 1. Cài thư viện và kiểm tra bộ 70 unit test
pip install -r requirements.txt
python -m unittest discover -s tests -p "test_*.py"

# 2. Chạy ứng dụng Web Demo trực tiếp (http://127.0.0.1:7860)
#    (Đặt trọng số GPT-Deep-27M tải về vào runs/gpt_deep_27m/)
python demo.py

# 3. Tái lập toàn bộ pipeline GPT-Deep-27M từ đầu (CLI thuần Python)
python scripts/data/prepare_corpus_multidomain.py --out-dir data/processed_multidomain
torchrun --nproc_per_node=2 --standalone train_ddp.py --config configs/gpt_deep_27m.yaml --run-dir runs/gpt_deep_27m
python evaluate.py --checkpoint runs/gpt_deep_27m/best_deep_27m.pt --data-dir data/processed_multidomain --split test_wiki --out runs/gpt_deep_27m/test_metrics_wiki.json
python sft_train.py --checkpoint runs/gpt_deep_27m/best_deep_27m.pt --data-dir data/processed_multidomain --out-dir runs/gpt_deep_27m
```

---

## 8. Hạn chế còn lại & Hướng phát triển

- **Giới hạn bộ nhớ sự kiện ở quy mô 27,6M tham số:** Dù `GPT-Deep-27M` đã đạt `BPB = 0,9395` (`PPL = 22,71`) và viết tiếng Việt trôi chảy, đúng cấu trúc, mô hình cỡ ~27M vẫn không đủ dung lượng tham số để ghi nhớ chính xác tuyệt đối các mốc ngày tháng/số liệu lịch sử chi tiết (vẫn có thể pha trộn thực thể gần nghĩa). Đây là giới hạn vật lý kinh điển của mô hình ngôn ngữ siêu nhỏ, cần nâng quy mô lên `125M–1B+` tham số khi triển khai thực tế.
- **Cải tiến kỹ thuật tiếp theo:** Thay N-gram Add-k bằng Modified Kneser–Ney (`KenLM`), tối ưu lại siêu tham số LSTM (`dropout=0.1, weight_decay=0.01, LR=2e-3`), bổ sung KV-Cache trong `generate.py` để tăng tốc suy luận ở `block_size >= 512`, và thử nghiệm kiến trúc `RMSNorm + SwiGLU` kết hợp `Document-Level Attention Mask`.
