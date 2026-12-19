# Mini-GPT tiếng Việt · Đề tài 9

Nhóm tự cài đặt Transformer decoder, RoPE, Bigram Add-k, mô hình LSTM,
huấn luyện, SFT và giải mã. PyTorch cung cấp tensor, tự động vi phân và
các toán tử, còn Tokenizers xây dựng byte-level BPE.

Giai đoạn 1 kiểm tra ảnh hưởng của kích thước GPT, quy mô corpus và ablation
trên cùng Wiki test. Các mô hình thần kinh nhận 40.960.000 lượt token trong
5.000 bước. Giai đoạn 2 dùng GPT-Deep-27M có 12 lớp, chiều ẩn 384, RoPE,
context 512 và 27.585.792 tham số. Mô hình được huấn luyện 983.040.000 lượt
token trên corpus đa nguồn gồm 310.119.640 token ID.

| Phép thử | Kết quả |
| --- | --- |
| Baseline test giai đoạn 1 | Bigram 172,96 · LSTM 130,72 · GPT-L 74,50 · GPT-XL RoPE 64,42 PPL |
| Model scaling XS → S → M → L → XL | 149,94 → 109,61 → 91,69 → 74,50 → 64,42 PPL. PPL tính từ NLL trung bình theo seed. |
| Data scaling 10% / 30% / 100% | 67,57 / 60,62 / 64,42 PPL trên cùng test |
| Ablation vị trí học được / RoPE / RoPE bỏ dropout | 73,98 / 64,42 / 57,86 PPL |
| GPT-Deep-27M, Wiki test riêng | NLL 3,1229 · PPL 22,71 · BPB 0,9395 |
| GPT-Deep-27M, test đa nguồn riêng | NLL 3,1313 · PPL 22,90 · BPB 0,9167 |
| GPT-Deep-27M SFT 0% / 18% replay | Wiki PPL 28,35 / 24,64 · QA validation PPL 6,43 / 6,56 |

Hai giai đoạn dùng tokenizer và tập kiểm thử khác nhau. Kết luận về
ảnh hưởng của vị trí, dropout hay quy mô dữ liệu dựa trên các đối chứng
trong giai đoạn 1. PPL giai đoạn 2 mô tả hệ GPT-Deep-27M cùng giao thức
đánh giá của mô hình đó.

## Cài đặt và bố cục

Chạy từ thư mục repo với Python 3.11 trở lên. Chọn bản PyTorch có CUDA
phù hợp với driver cho các lệnh GPU. PowerShell dưới đây bật UTF-8 để in
log tiếng Việt.

~~~powershell
$env:PYTHONUTF8 = "1"
python -m pip install -r requirements.txt
python -m pytest tests -q
~~~

| Đường dẫn | Nội dung |
| --- | --- |
| models/ · dataset.py · xl_v2_windows.py | Mô hình và bộ lấy cửa sổ |
| train.py · train_ddp.py · sft_train.py | Pretraining và SFT |
| configs/xl_v2/ · configs/gpt_deep_27m.yaml | Cấu hình ma trận và GPT-Deep |
| scripts/data/ · scripts/xl_v2/ | Tiền xử lý, tập con, huấn luyện thí nghiệm |
| scripts/evaluation/ | Kiểm chứng chỉ số, chấm mẫu và dựng hình |
| report/bao/ | Báo cáo ACL, BibTeX và hình |
| runs/ | Log và chỉ số nhỏ phục vụ tái tạo bảng |

## Dữ liệu và trọng số

Dữ liệu công khai gồm
[Wikipedia tiếng Việt 20231101](https://huggingface.co/datasets/wikimedia/wikipedia/tree/859a946/20231101.vi),
[FineWeb-2 tiếng Việt](https://huggingface.co/datasets/HuggingFaceFW/fineweb-2/tree/af9c13333eb981300149d5ca60a8e9d659b276b9)
và [Vi-Alpaca](https://huggingface.co/datasets/bkai-foundation-models/vi-alpaca).
Danh mục corpus giai đoạn 1 và snapshot bổ sung nằm trong
[configs/xl_v2/sources.json](configs/xl_v2/sources.json).

Tải ba gói ZIP và tệp SHA256SUMS.txt từ
[thư mục dữ liệu và trọng số trên Google Drive](https://drive.google.com/drive/folders/16KwwXRAR24aaFa7HwUmODSDD94FPffTx?usp=sharing).
Giải nén cả ba vào thư mục gốc của bản mã nguồn để ghép các thư mục cùng tên.
Dùng thư mục đó làm kho hiện vật. Kiểm tra các ZIP bằng SHA256SUMS.txt đi kèm.

| Tên ZIP | Nội dung |
| --- | --- |
| MiniGPT_DeTai09_Corpus.zip | Hai corpus đã khóa, bộ test, tokenizer và bộ QA |
| MiniGPT_DeTai09_Models.zip | Checkpoint LSTM, GPT-XL và GPT-Deep trước và sau SFT |
| MiniGPT_DeTai09_Study_Checkpoints.zip | 15 checkpoint còn lại của ma trận scaling và ablation |

Sau khi giải nén, các tệp nằm tại những đường dẫn dưới đây.

| Đường dẫn tương đối trong kho hiện vật | Nội dung |
| --- | --- |
| runs/xl_v2/data_candidate_03/ | Corpus giai đoạn 1, BPE 16.384, offsets và manifest |
| runs/xl_v2/rebuild_xl/ | Ma trận, checkpoint step_05000.pt, kết quả đánh giá và log |
| runs/xl_v2/rebuild_xl/ngram/ | test.json và samples.jsonl của Bigram |
| runs/gpt_xl_clean_continue_140m_20261210/package/data/ | Bộ Wiki validation/test đã khóa, corpus lịch sử của đối chứng |
| data/processed_multidomain/ | Corpus và BPE 16.384 riêng của GPT-Deep, bốn split và manifest |
| runs/gpt_deep_27m/ | best_deep_27m.pt, best_deep_27m_sft.pt, tokenizer.json và chỉ số theo checkpoint |
| runs/final_two_stage/bao_input/ | sft_qa_8000.jsonl, gồm 7.700 train và 300 validation theo thứ tự đã khóa |
| runs/final_two_stage/sft_zero/ | Checkpoint và log đối chứng GPT-Deep SFT 0% |

Tên thư mục lưu bộ Wiki giai đoạn 1 phản ánh nơi bộ dữ liệu được chuẩn bị.
Các bảng của báo cáo dùng checkpoint ở bước 5.000. Hai BPE có cùng kích
thước từ vựng nhưng ánh xạ ID khác nhau.

~~~powershell
$artifacts = (Resolve-Path (Read-Host "Đường dẫn kho hiện vật có runs và data")).Path
python -m scripts.data.build_xl_v2 --help
python -m scripts.data.prepare_corpus_multidomain --help
~~~

Để tái lập từng byte corpus giai đoạn 1, dùng đúng snapshot và bộ nguồn đóng
băng được mô tả bởi configs/xl_v2/sources.json. Với GPT-Deep, có thể dựng từ
hai tệp sạch wiki_clean.txt và fineweb_clean.txt cùng tokenizer đã khóa.
Các tệp văn bản thô này nằm ngoài bộ nộp. Để tái lập các bảng và chạy demo,
hãy dùng corpus đã xử lý trong gói Corpus và kiểm tra SHA theo manifest.

~~~powershell
$data = Join-Path $artifacts "data/processed_multidomain"
python -m scripts.data.prepare_corpus_multidomain --local-only --raw-dir path/to/frozen_raw --tokenizer-path "$data/tokenizer.json" --out-dir scratch/multidomain
~~~

## Giai đoạn 1 · 40,96M lượt token

Tạo lại tập con theo tài liệu và cấu hình theo đường dẫn trên máy hiện tại.
Lịch learning rate có 17.090 bước, checkpoint đánh giá lấy tại 5.000.

~~~powershell
$xl = Join-Path $artifacts "runs/xl_v2/data_candidate_03"
$test = Join-Path $artifacts "runs/gpt_xl_clean_continue_140m_20261210/package/data"
python -m scripts.xl_v2.matrix --corpus $xl --historical $test --out scratch/matrix --position rope --step 5000
python -m scripts.xl_v2.run --matrix scratch/matrix/matrix.json --test-data $test --out scratch/study --step 5000
python -m scripts.evaluation.ngram_rebuild $xl "$test/manifest.json" prompts/prompts_vi.json scratch/ngram
python -m scripts.xl_v2.summarize --matrix scratch/matrix/matrix.json --runs scratch/study --test-data $test --bigram scratch/ngram/test.json --out scratch/study_results
~~~

Tham số jobs chọn nhóm thí nghiệm. Với data scaling, dùng
gpt_xl_data_10, gpt_xl_data_30 và gpt_xl_s42. Với ablation, dùng
gpt_xl_s42, gpt_xl_position_alt, gpt_xl_dropout_0 và gpt_xl_historical.
Model scaling gồm các cấu hình GPT-XS/S/M với seed 42–44 và GPT-L/XL
với seed 42.

## Giai đoạn 2 · GPT-Deep-27M

Config trỏ mặc định đến data/processed_multidomain. Đặt corpus đúng vị trí
hoặc sao chép config và cập nhật các đường dẫn data. Hai GPU dùng tổng cộng
8 lượt tích lũy cho 32.768 token mỗi bước. Chạy lệnh DDP hai GPU trên Linux.

~~~bash
python -m scripts.data.multidomain_offsets data/processed_multidomain
python -m torch.distributed.run --standalone --nproc-per-node=2 train_ddp.py --config configs/gpt_deep_27m.yaml --run-dir scratch/deep --max-hours 10
~~~

Dùng train_ddp.py trực tiếp cho một GPU, kèm resume khi có last.pt.
Đánh giá checkpoint đã huấn luyện, với FP32 và mỗi next-token target được
đếm một lần.

~~~powershell
$deep = Join-Path $artifacts "runs/gpt_deep_27m"
python evaluate.py --checkpoint "$deep/best_deep_27m.pt" --data-dir $data --split test_wiki --device cuda --out scratch/deep_wiki.json --reference "$deep/test_metrics_wiki.json"
python evaluate.py --checkpoint "$deep/best_deep_27m.pt" --data-dir $data --split test --device cuda --out scratch/deep_mixed.json --reference "$deep/test_metrics_mixed.json"
~~~

### SFT và replay

Hai nhánh tải cùng checkpoint pretrained và cùng tập QA. Tỷ lệ 18% là
1.386 cửa sổ replay trên 7.700 cặp QA train, tương đương 15,25% bản ghi
sau trộn. Mỗi cửa sổ replay có 384 target.

~~~powershell
$qa = Join-Path $artifacts "runs/final_two_stage/bao_input/sft_qa_8000.jsonl"
$qaHash = "61444fab27b950d4697813bb153a7984f6d37a17c5061da97c94c57ce64898af"
foreach ($ratio in @(0, 0.18)) {
    python -u sft_train.py --checkpoint "$deep/best_deep_27m.pt" --data-dir $data --qa-file $qa --qa-sha256 $qaHash --out-dir "scratch/sft_$ratio" --replay-ratio $ratio --device cuda
}
python -m scripts.evaluation.final_samples --rq rq4 --artifact-root $artifacts --qa-file $qa --qa-sha256 $qaHash --out scratch/qa --device cuda
~~~

## Tái tạo kết quả và chạy demo

Có thể xuất bảng từ các log nhỏ trong gói mã nguồn bằng artifact-root
trỏ vào thư mục gốc hiện tại. Tùy chọn check-artifacts kiểm thêm checkpoint,
corpus và tokenizer nếu kho hiện vật đã được tải.

~~~powershell
python -m scripts.evaluation.bao_report --artifact-root . --out scratch/tables --plots
python report/bao/figures.py runs
python -m scripts.evaluation.bao_report --artifact-root $artifacts --out scratch/audit --check-artifacts
python -m scripts.evaluation.attention_map --artifact-root $artifacts --out scratch/attention.pdf
python -m scripts.evaluation.final_samples --rq rq1 --artifact-root $artifacts --out scratch/generation --device cuda
python -m scripts.evaluation.final_samples --deep-sweep --artifact-root $artifacts --out scratch/deep_sweep --device cuda
python demo.py --artifact-root $artifacts --device auto
~~~

Lệnh deep-sweep dựng lại chín cấu hình giải mã ở 64 token với seed 42.
Bảng 7 dùng 180 mẫu của lần chạy lại, lưu cùng chỉ số trong
[results/deep_sweep](results/deep_sweep).

Bảng PPL của Bigram dùng Add-k. Mẫu sinh Bigram lưu cùng thí nghiệm dùng
tần suất quan sát, với phân phối đều khi tiền tố chưa gặp. Demo dùng logits
đã làm mịn Add-k.

Demo chạy tại [localhost:7860](http://127.0.0.1:7860), hỗ trợ greedy,
temperature, top-k, top-p và so sánh hai mô hình. Cặp sinh tiếp là GPT-XL
40,96M và GPT-Deep. Cặp hỏi đáp là GPT-Deep SFT 0% và 18% replay.
Demo xác minh SHA-256 của checkpoint và tokenizer trước khi nạp.
Khi gọi `generate.py` trực tiếp, truyền `--tokenizer` theo checkpoint.
Checkpoint giai đoạn I dùng `runs/xl_v2/data_candidate_03/tokenizer.json`.
GPT-Deep và hai nhánh SFT dùng `runs/gpt_deep_27m/tokenizer.json`.

Biên dịch báo cáo bằng XeLaTeX và BibTeX hoặc Tectonic. Dùng Times New Roman
và các font được khai báo trong nguồn LaTeX.

~~~powershell
Push-Location report/bao
tectonic --keep-logs Nhom07_DeTai09.tex
Pop-Location
~~~
