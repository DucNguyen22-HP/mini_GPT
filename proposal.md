# Mini-GPT từ đầu cho tiếng Việt: so sánh với n-gram, LSTM và khảo sát quy luật mở rộng quy mô

**Nhóm `[XX]` - Bài tập lớn môn Học sâu, Đề tài 9**

- **Nguyễn Đức Vũ Bảo** - MSSV: `24022264`
- **Lê Mạnh Cường** - MSSV: `24022276`
- **Nguyễn Minh Đức** - MSSV: `24022294`

---

## 1. Bài toán và mục tiêu

Nhóm tự cài đặt một mô hình ngôn ngữ kiểu GPT cỡ nhỏ (10-30M tham số) bằng PyTorch trên văn bản tiếng Việt, so sánh với baseline n-gram và LSTM, và khảo sát loss thay đổi thế nào khi tăng kích thước mô hình và lượng dữ liệu.

**Đầu vào:** lúc huấn luyện là corpus tiếng Việt đã mã hóa thành token; lúc suy luận là một prompt $x_1,\dots,x_t$. **Đầu ra:** phân phối $P(x_{t+1}\mid x_{\le t})$ trên 16384 token và văn bản sinh tiếp từ prompt.

**Tối thiểu** (theo đề): baseline n-gram và LSTM; GPT tự cài 10-30M tham số; so sánh perplexity và chất lượng văn bản sinh. **Mở rộng:** scaling theo kích thước mô hình, so sánh temperature, top-$k$, top-$p$, instruction-tune nhẹ; nhóm thêm scaling theo dữ liệu và ablation.

## 2. Công trình liên quan

Nhóm đọc kỹ ba bài. Vaswani et al. (2017) đề xuất Transformer với self-attention nhiều đầu, huấn luyện song song được trên GPU. Radford et al. (2019) (GPT-2) dùng decoder với LayerNorm đặt trước mỗi khối con và BPE mức byte. Kaplan et al. (2020) cho thấy loss giảm theo luật lũy thừa theo số tham số không tính embedding và lượng dữ liệu, làm cơ sở cho thí nghiệm scaling; Hoffmann et al. (2022) đưa ra mức compute-optimal khoảng 20 token mỗi tham số, ngân sách của nhóm thấp hơn nên sẽ được nêu rõ. Các thành phần khác: LSTM (Hochreiter & Schmidhuber, 1997), Kneser-Ney (Kneser & Ney, 1995) qua KenLM (Heafield, 2011), weight tying (Press & Wolf, 2017), nucleus sampling (Holtzman et al., 2020).

## 3. Dữ liệu và tiền xử lý

Corpus chính là Wikipedia tiếng Việt (HuggingFace `wikimedia/wikipedia`, bản `20231101.vi`), 150-200MB văn bản thuần, ước tính thô 40-50 triệu token (đo lại sau khi tokenize). Làm sạch: chuẩn hóa Unicode NFC (tránh một chữ thành hai chuỗi NFC/NFD), bỏ markup, bảng, danh sách tham khảo, đoạn dưới 50 ký tự và đoạn trùng. Chia 90/5/5 (train/val/test) *theo bài viết* bằng hash tiêu đề để tránh rò rỉ. Tokenizer Byte-Level BPE, vocab 16384, chỉ huấn luyện trên train, không tách từ trước, token đặc biệt `<|endoftext|>` và `<|pad|>`. Dữ liệu lưu thành mảng `uint16` (`np.memmap`), ngữ cảnh 256 token. Một tập nhỏ truyện cổ tích hoặc lục bát (1-2MB) dùng đo perplexity ngoài miền nếu còn thời gian.

## 4. Phương pháp

**N-gram.** KenLM, Kneser-Ney, order 3, 4, 5, huấn luyện trên chuỗi ID của chính tokenizer trên (cùng không gian từ vựng với GPT); nhóm tự tính lại tổng NLL trên test thay vì dùng perplexity KenLM in sẵn.

**LSTM.** Embedding $16384\times640$ dùng chung trọng số với lớp đầu ra, 2 lớp LSTM hidden 640, dropout 0.3; tổng khoảng 17.05M tham số (6.56M không tính embedding), ngang GPT-L.

**GPT.** Tự cài decoder-only: learned positional embedding, Pre-LayerNorm, MLP GELU, causal self-attention (cài cả bản mask thủ công và bản scaled dot-product attention của PyTorch, kiểm thử cho kết quả bằng nhau), weight tying. AdamW ($\beta=(0.9,0.95)$, weight decay 0.1), warmup 200 bước rồi cosine, clip 1.0, 32768 token mỗi bước, fp16 với GradScaler. Năm cỡ ở Bảng 1, $N=12\,n_{\text{layer}}d^2$ là số tham số không tính embedding; L là mô hình chính, XL lớn nhất, cả hai nằm trong 10-30M theo cả hai cách đếm. Mọi cỡ train đúng 2 epoch (cùng số bước và dữ liệu, khoảng 4-9 token mỗi tham số $N$ ở L và XL); learning rate đỉnh từ $10^{-3}$ đến $4\times10^{-4}$ sau sweep ngắn cho M và L.

| Cỡ | Lớp | $d$ | Head | $N$ | Tổng |
| :--- | :---: | :---: | :---: | :---: | :---: |
| XS | 2 | 128 | 4 | 0.39M | 2.5M |
| S | 4 | 192 | 6 | 1.77M | 5.0M |
| M | 6 | 256 | 8 | 4.72M | 9.0M |
| L | 6 | 384 | 6 | 10.6M | 17.0M |
| XL | 6 | 512 | 8 | 18.9M | 27.4M |

*Bảng 1: Năm cỡ GPT (vocab 16384, weight tying). $N$ không tính embedding.*

## 5. Đánh giá và thí nghiệm

**Chỉ số.** Perplexity trên test (cùng tokenizer nên so sánh trực tiếp) và bits-per-byte $\mathrm{BPB}=\mathrm{NLL}/(\ln 2\cdot\text{số byte})$ để so sánh được cả khi đổi tokenizer. Một script `evaluate.py` chung; GPT và LSTM đánh giá trên block 256 token không chồng lấn; bảng kết quả kèm số tham số và thời gian train.

**Văn bản sinh.** 20 prompt đa chủ đề, 5 mẫu mỗi prompt, 100-150 token, cho cả ba mô hình. Đo distinct-1/2/3, tỉ lệ 4-gram lặp, self-BLEU; ba thành viên chấm mù (che tên mô hình) theo trôi chảy, đúng ngữ pháp, mạch lạc (thang 1-5) và tính độ đồng thuận.

**Mở rộng.** (1) Scaling theo kích thước: 5 cỡ, fit $L(N)=aN^{-b}+c$ trên thang log-log, 3 seed cho XS, S, M; chỉ có 5 điểm nên nêu rõ độ bất định. (2) Scaling theo dữ liệu: L trên 10%, 30%, 100%, theo dõi train-val gap. (3) Sampling: greedy; $T\in\{0.5,0.8,1.0,1.2\}$; top-$k\in\{10,50\}$; top-$p\in\{0.9,0.95\}$. (4) Instruction-tune nhẹ: 3-5k mẫu hỏi đáp sạch, loss chỉ trên phần trả lời, learning rate $5\times10^{-5}$-$10^{-4}$, 2-3 epoch, so trước/sau trên 20 câu giữ lại; kỳ vọng học được định dạng nhưng nội dung còn yếu. (5) Ablation trên cỡ M: dropout 0/0.1, learned/RoPE. Nếu mô hình lớn không tốt hơn, nhóm vẫn báo cáo và phân tích nguyên nhân.

## 6. Phân công và lịch 6 tuần

Phân công theo gợi ý của đề (corpus và tokenizer; GPT; baseline, đánh giá, scaling), có chia lại để cân tải. Nhóm chưa chọn trưởng nhóm; quyết định chung do cả ba thống nhất. Mỗi người review code của một người khác để cùng nắm toàn hệ thống; cả ba cùng chấm mù và viết phần báo cáo của mình. Nhóm huấn luyện trên Kaggle hoặc Colab (T4/P100, fp16), dùng chung repo GitHub (đã mời giảng viên) và log W&B hoặc TensorBoard từ tuần 1, khai báo việc dùng công cụ AI trong báo cáo.

| Người | Việc chính |
| :--- | :--- |
| Bảo | Corpus, NFC, tokenizer, `.bin`; n-gram; dữ liệu instruction; scaling theo dữ liệu; phân tích lỗi |
| Cường | Cài GPT, `train.py`; train L và XL; ablation; instruction-tune; demo |
| Đức | LSTM; `evaluate.py`; scaling XS, S, M, fit power law; code sampling và số đo văn bản sinh |

*Bảng 2: Phân công.*

| Tuần | Nội dung | Nộp |
| :---: | :--- | :--- |
| 1 | Đọc 3 bài báo; corpus, tokenizer, `.bin`; GPT chạy trên mẫu 5MB; chốt ngân sách token | Proposal |
| 2 | N-gram, LSTM, GPT-L; perplexity đầu tiên | -- |
| 3 | Hoàn thiện GPT chính; scaling XS, S, M | Milestone |
| 4 | XL; scaling theo dữ liệu; ablation; tinh chỉnh learning rate | -- |
| 5 | Sampling, instruction-tune, chấm mù; phân tích lỗi, trực quan hóa | Bản nháp |
| 6 | Hoàn thiện báo cáo ACL, mã nguồn, slide, demo | Báo cáo cuối |

*Bảng 3: Lịch 6 tuần.*

## Tài liệu tham khảo

- Heafield, Kenneth. 2011. *KenLM: Faster and Smaller Language Model Queries*. Sixth Workshop on Statistical Machine Translation, tr. 187–197.
- Hochreiter, Sepp và Jürgen Schmidhuber. 1997. *Long Short-Term Memory*. Neural Computation, 9(8), tr. 1735–1780.
- Hoffmann, Jordan, Sebastian Borgeaud, Arthur Mensch và cộng sự. 2022. *Training Compute-Optimal Large Language Models*. arXiv:2203.15556.
- Holtzman, Ari, Jan Buys, Li Du, Maxwell Forbes và Yejin Choi. 2020. *The Curious Case of Neural Text Degeneration*. ICLR.
- Kaplan, Jared, Sam McCandlish, Tom Henighan và cộng sự. 2020. *Scaling Laws for Neural Language Models*. arXiv:2001.08361.
- Kneser, Reinhard và Hermann Ney. 1995. *Improved Backing-Off for M-gram Language Modeling*. ICASSP, tr. 181–184.
- Press, Ofir và Lior Wolf. 2017. *Using the Output Embedding to Improve Language Models*. EACL (tập 2, bài ngắn), tr. 157–163.
- Radford, Alec, Jeffrey Wu, Rewon Child, David Luan, Dario Amodei và Ilya Sutskever. 2019. *Language Models Are Unsupervised Multitask Learners*. Báo cáo kỹ thuật, OpenAI.
- Vaswani, Ashish, Noam Shazeer, Niki Parmar và cộng sự. 2017. *Attention Is All You Need*. Advances in Neural Information Processing Systems, tập 30.
