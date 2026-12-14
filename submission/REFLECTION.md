# Phản tư và khai báo sử dụng AI · Lab Day 27

## 1. Khai báo sử dụng công cụ AI

- **Công cụ** OpenAI Codex.
- **Phạm vi** Codex hỗ trợ trực tiếp viết mã CP1–CP5, thử thách mở, hai thí nghiệm mở rộng, chạy pipeline và soạn báo cáo theo kết quả thực nghiệm. Năm dự đoán do trợ lý soạn trước khi chạy pipeline trên MSHV `2A202603549`.

## 2. Kiểm chứng độc lập

Các kiểm tra dưới đây dùng kết quả tính tay hoặc đếm trực tiếp từ dữ liệu làm chuẩn đối chiếu với mã. Các phép kiểm được chạy trong quá trình hoàn thiện bằng Codex.

- Hai hộp `[0, 0, 10, 10]` và `[5, 0, 15, 10]` có giao 50 và hợp 150, nên IoU là `1/3`. Hộp đảo góc `[3, 4, 1, 2]` có diện tích và IoU bằng 0. Kết quả từ `box_area` và `box_iou` khớp cả hai trường hợp.
- Đếm trực tiếp 12 khung đêm mưa trong train. Trọng số 15 cho 12 khung đó và 1 cho 672 khung còn lại cho ESS `852² / 3372 = 215,274021`, khớp với số trong `cp3_curation.json`.
- Tại `α = 0,30` và ngưỡng 0,60 ở CP5, kiểm tra bằng đếm trực tiếp có 8 báo động giả trên 180 mẫu âm tính ban ngày, tức FPR 4,44%. Trong 60 mẫu dương đêm mưa, 56 mẫu được phát hiện, tức Recall 93,33%.

Phép so sánh trước và sau khi đổi ngưỡng cho thấy FPR đạt ràng buộc 5% đồng thời Recall ban ngày giảm từ 95,56% xuống 92,22%. Vì thế cần kiểm lại cả Recall ban ngày tại ngưỡng định dùng khi chuyển sang kiểm thử vòng kín.
