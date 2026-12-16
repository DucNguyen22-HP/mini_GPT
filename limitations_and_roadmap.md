# Phân Tích Hạn Chế & Lộ Trình Hoàn Thiện Mini-GPT Tiếng Việt (Đề tài 9)

> **Nguyên tắc bám sát Đề tài 9 (Học sâu, UET):**
> - Giữ nguyên toàn bộ bộ đối chiếu chuẩn trên tập **Wikipedia 120 MB** (`Bigram Add-k`, `LSTM 17M`, `GPT-L 17M`, `GPT-XL 27,4M`) để bảo toàn phần việc đã chốt của cả nhóm.
> - Xây dựng cấu hình hoàn thiện **`GPT-Deep-27M` (`12L×384 · RoPE`, `27,59M` tham số)** nằm gọn trong khoảng **10–30 triệu tham số** và ngang bằng quy mô `GPT-XL (27,44M)`, chứng minh chất lượng đầu ra cải thiện mạnh nhờ **corpus đa nguồn sạch + kiến trúc sâu 12 tầng RoPE + huấn luyện đủ token + SFT có Pretrain Replay**.

---

## 1. Tại sao cấu hình chuẩn `GPT-XL (6L×512 · 120MB)` đầu ra còn kém?

1. **Thiếu dữ liệu huấn luyện (Undertraining):** `GPT-XL (27,44M)` mới train `2.500` bước = **`20,48M` lượt token** (~`0,75` token/tham số, `< 1` epoch) — thấp hơn ~25× ngưỡng tối ưu Chinchilla (~20 token/tham số).
2. **Dữ liệu nhỏ, đơn miền & lẫn rác Wikipedia:** Tập 120 MB chỉ gồm Wikipedia tiếng Việt, chưa cắt đuôi bài (`Xem thêm`, `Tham khảo`, `Liên kết ngoài`), còn ký tự ngoại ngữ, mảnh bảng Infobox và rất nhiều bài stub ngắn do bot tự sinh (*xã thuộc tỉnh, loài bọ cánh cứng, tiểu hành tinh*).
3. **Kiến trúc nông & cắt xuyên ranh giới bài viết:** `6 tầng × 512` tốn `8,4M` tham số cho bảng Embedding (chỉ còn `18,9M` cho 6 tầng Transformer), dùng `Learned` positional embedding, `dropout 0.1`, `block_size 256` và lấy mẫu ngẫu nhiên xuyên qua nhiều bài (`respect_boundaries: false`) → rất dễ trôi chủ đề.
4. **SFT cơ sở quên kiến thức nền & giải mã chưa chống lặp:** `GPT-XL-SFT (3,5k)` không có replay nên Wiki PPL tăng vọt **`98,68 → 195,11` (`+97,7%`)**; `generate.py` cũ chưa có `repetition_penalty` và `no_repeat_ngram_size`.

---

## 2. Giải pháp Đã Triển Khai trong `GPT-Deep-27M` (`12L×384 · RoPE`)

1. **Corpus đa nguồn sạch (`scripts/data/prepare_corpus_multidomain.py`):** ~650 MB Wikipedia tiếng Việt tinh lọc (bỏ stub bot, đuôi bài, ký tự ngoại ngữ, bảng Infobox, bài `< 500` ký tự) + ~850 MB **FineWeb-2 tiếng Việt (`vie_Latn`)** → `310,12M` token train + `test_wiki.bin` tách riêng; BPE `16.384` học chỉ trên `train`.
2. **Pretrain sâu & đủ token (`configs/gpt_deep_27m.yaml`, `train_ddp.py`):** `12 tầng × 384`, `6 head`, `RoPE`, `dropout 0.0`, `block 512`, khởi tạo residual chuẩn GPT-2 (`std = 0,02 / √24`), tổng **`27,59M` tham số** (`21,29M` phi-embedding), chạy DDP 2 GPU `30.000` bước = **`983,04M` lượt token** (`35,6` tok/param) với `respect_boundaries: true`.
3. **SFT chống quên (`sft_train.py`):** `8.000` mẫu hỏi–đáp thuần Việt đã lọc sâu (bỏ code, giới hạn `≤ 15%` danh sách) + **`18%` Pretrain Replay** + Warmup & Cosine LR (`3e-5 → 3e-6`).
4. **Giải mã & Demo (`generate.py`, `demo.py`):** Bổ sung `--repetition-penalty` (`1.15`) và `--no-repeat-ngram-size` (`3`), cùng giao diện Web Demo so sánh trực tiếp `GPT-XL (6L)` vs `GPT-Deep-27M (12L)`.

---

## 3. Kết quả Đạt Được (Cùng quy mô ~27,5M tham số)

| Chỉ số | `GPT-XL` (6L×512 · 120MB) | `GPT-Deep-27M` (12L×384 · 1,57GB) | Kết quả |
|---|---:|---:|---|
| Dữ liệu train sạch | `23,51M` tok (120 MB) | **`310,12M` tok (1,53 GB)** | Đạt (× 13,2) |
| Ngân sách token train | `20,48M` (`0,75` tok/param) | **`983,04M` (`35,6` tok/param)** | Đạt (× 48,0) |
| **Wikipedia Test PPL ↓** | `98,68` | **`22,71`** | **Giảm 4,35×** |
| **Wikipedia Test BPB ↓** *(UTF-8)* | `1,3697` | **`0,9395`** | **Giảm 31,4%** |
| **Test Đa miền BPB ↓** | — | **`0,9167`** (`PPL = 22,90`) | Vượt mốc `< 1,00` |
| **Wiki PPL sau SFT (chống quên)** | `98,68 → 195,11` (`+97,7%`) | **`22,71 → 24,64` (`+8,5%`)** | **Hết quên kiến thức** |

---

## 4. Hạn chế còn lại (Hướng phát triển tương lai)

- **Dung lượng nhớ sự kiện chi tiết của mô hình 27,6M:** Dù ngữ pháp, mạch lạc và văn phong đã cải thiện vượt bậc (`BPB < 1,00`), mô hình cỡ 27M vẫn còn ảo giác ở các mốc ngày tháng/số liệu lịch sử cụ thể (giới hạn dung lượng bộ nhớ tham số của mô hình siêu nhỏ).
- **Cải tiến kỹ thuật tiếp theo:** Thay N-gram Add-k bằng Modified Kneser–Ney (`KenLM`), sweep lại siêu tham số LSTM (`dropout=0.1, weight_decay=0.01, LR=2e-3`), thêm KV-Cache cho `generate.py`, và thử nghiệm `RMSNorm + SwiGLU` kết hợp `Document-Level Attention Mask`.
