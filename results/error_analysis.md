# Phân tích lỗi sinh văn bản (thủ công, 24 mẫu ngẫu nhiên)

**Nguồn mẫu:** `results/samples.jsonl` (1260 mẫu). Lấy ngẫu nhiên có cố định seed 0: 12 mẫu GPT-L, 6 mẫu LSTM, 6 mẫu n-gram.
**Cách gán nhãn:** đọc thủ công, mỗi mẫu có thể mang nhiều nhãn. Đây là phân loại định tính trên mẫu nhỏ, không phải thống kê đại diện.
**Lưu ý:** mọi mẫu kết thúc giữa câu vì giới hạn độ dài sinh, nên "cụt giữa câu" không tính là lỗi của mô hình.

## Bảng đếm theo loại lỗi (số mẫu có lỗi / số mẫu)

| Loại lỗi | GPT-L (12) | LSTM (6) | n-gram (6) |
|---|---:|---:|---:|
| Nhiễu token: ký tự lạ, từ dính liền, mảnh ngoại ngữ | 4 | 4 (từ vô nghĩa) | 6 (mảnh ngoại ngữ, 2 mẫu có chữ CJK) |
| Lặp (cụm từ, tên riêng, dòng trống, khung cuối bài) | 6 | 1 | 0 |
| Trôi chủ đề, không bám prompt | 5 | 5 | 6 (đổi chủ đề giữa các mệnh đề) |
| Sai sự thật, bịa thực thể, bịa số hoặc ngày | 7 | 3 | 5 |
| Rò rỉ khung Wikipedia (tiêu đề, "Xem thêm", dòng trống) | 5 | 1 | 1 |
| Câu trơn nhưng vô nghĩa | 2 | 0 | 0 |

## Ví dụ trích nguyên văn

**GPT-L**
- Nhiễu token (t1.2, prompt 15): "...Av\">adt ở London phải bảo vệ Ấném nút phải đồ SinhNữ 1996 làXuất tố ngoại liên lạcन化Bầu trại..." (chữ Devanagari và CJK, từ dính liền).
- Nhiễu token (t1.2, prompt 19): "...Vào nămScript,ب ấm giới thiệu..." (chữ Ả Rập, từ dính liền).
- Lặp (topk10, prompt 3): "Chiến tranh thế giới thứ hai bắt đầu từ năm 1515 đến tháng 9." rồi "...một số chiến thắng của Đức và Đức, Đức là một trong cuộc chiến tranh của Đức." (bịa năm và lặp "Đức").
- Lặp (topk10, prompt 14): "Nhà Nguyễn là triều đại, Lê, Nguyễn Thị Minh và Trần Văn, Nguyễn Văn Minh, Nguyễn Thị Minh..." rồi "Năm 1711, Hoàng Việt Minh (15-1714)..." (danh sách tên lặp, bịa năm).
- Lặp dòng trống (t0.5, prompt 5): "Đội tuyển bóng đá quốc gia Việt Nam" rồi hàng trăm dòng trống xen "Đường sắt".
- Sai sự thật (topk10, prompt 16): "Trái Đất quay quanh Trái Đất, một số điểm của Sao Hỏa." rồi lặp "Liên kết ngoài".
- Sai thực thể và ngày (topk50, prompt 1): "...Liên hiệp Canada là Việt Nam Dân chủ Cộng hòa." và "Ngày 21/2/11/1946".
- Trôi chủ đề (t1.0, prompt 19): "Bệnh tiểu đường là thành phố khoảng năm. Tiếp tuyến đường 16.000 đắp cho xe..." rồi lặp "xe tăng" nhiều lần, "T-1 đến T-95".

**LSTM**
- Từ vô nghĩa (t1.0, prompt 8): "Hồ Chí Minh sinh năm 1478,..." rồi "Choriềulavwuto" (bịa năm sinh và từ không tồn tại).
- Từ vô nghĩa (topp0.95, prompt 6): "Phở là món ăn Rarmta, The lải Per..." và "Hackideely".
- Lặp từ (t1.0, prompt 4): "khác nhau nhau", "trong trong 140", "lý lý dưới".
- Bịa số (t1.0, prompt 11): "Hà Nội là thủ đô của tự định (517-3445 TCN)".
- Khung Wikipedia (topp0.95, prompt 15): "Xem thêm" rồi "Interist City".

**n-gram**
- Ghép mảnh (t1.0, prompt 3): "Chiến tranh thế giới thứ hai bắt đầu học nhạc cụ này rất phát triển vào cuối thế kỷ. 仮名 vạn diệp..." rồi "Ocimum sanctomycetaceae".
- Ghép thực thể (t1.0, prompt 15): "Bộ phim này kể về Hải Phòng, Quảng Đông, Chương I: năm 1523... Frédéric Chopin in Paris năm 1919".
- Trôi chủ đề (topp0.95, prompt 19): "Bệnh tiểu đường là khoảng không vũ trụ lên quỹ đạo Sao Thủy, Quảng Trị 1967..."
- Mảnh ngoại ngữ (t1.0, prompt 17): "...Document Object Model từ một khối lượng của nhiên liệu trong các nguyên tố lửa."

## Nhận xét chính

1. **Mỗi mô hình hỏng theo một kiểu khác nhau.** n-gram trơn ở mức vài từ liền nhau nhưng rối ở mức toàn đoạn (trôi chủ đề 6/6, ghép mảnh ngoại ngữ 6/6), không lặp (0/6). LSTM hỏng ở mức từ (từ vô nghĩa 4/6). GPT-L giữ được cú pháp tốt hơn ở top-p và top-k nhưng hay lặp (6/12) và sai sự thật (7/12).
2. **Cấu hình sampling quyết định kiểu lỗi** (chỉ là quan sát trên mẫu nhỏ): ở t1.2 cả 3 mẫu GPT-L đều là nhiễu token đa ngữ. Ở topk10 cả 3 mẫu đều có lặp hoặc khung cuối bài. Ở top-p 0.95 và top-k 50, câu trơn hơn nhưng trôi chủ đề hoặc sai sự thật. Điều này khớp với `results/gen_metrics.json` (greedy lặp 4-gram cao, top-p thì gần 0).
3. **Không mô hình nào bám prompt "Bệnh tiểu đường là"** (cả 3 mẫu của prompt này, ở GPT-L và n-gram, đều trôi sang quân sự, xe tăng hoặc vũ trụ). Mô hình nhỏ huấn luyện dưới 1 epoch trên Wikipedia tiếng Việt chưa có kiến thức thực tế đáng tin.
4. **Mô hình đã học cấu trúc trang Wikipedia** (tiêu đề, "Xem thêm", "Tham khảo", "Liên kết ngoài", dòng trống), nên đôi khi sinh khung trang thay vì nội dung.
