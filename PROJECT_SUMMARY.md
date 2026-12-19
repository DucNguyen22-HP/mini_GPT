# Mini-GPT tiếng Việt

Giai đoạn 1 dùng 17 lượt chạy thần kinh tại 5.000 bước và Bigram Add-k.
Model scaling gồm GPT-XS, S, M, L và XL. Data scaling dùng ba tập con
lồng nhau của corpus 70,03M token văn bản. Ablation GPT-XL khảo sát vị trí
và dropout với cùng test Wiki.

Giai đoạn 2 dùng GPT-Deep-27M, 12 lớp × 384 chiều, context 512 và RoPE.
Mô hình pretrained đạt Wiki test PPL 22,71 và BPB 0,9395. Bản SFT replay
18% đạt Wiki PPL 24,64, so với 28,35 ở đối chứng replay 0%.

Xem README để tái tạo các bảng và chạy demo.
