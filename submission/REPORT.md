# Báo cáo Lab Day 27 · Dữ liệu tổng hợp và Sim-to-Real cho ca hiếm

- **MSHV** `2A202603549`
- **Họ và tên** Hoàng Văn Bảo
- **Lớp** L3

## 1. Dự đoán trước khi chạy pipeline

| # | Dự đoán | Cơ chế dự kiến |
|---|---|---|
| 1 | Chia theo khung sẽ làm Recall `night_rain` cao hơn chia theo cảnh. | Các khung lân cận có cùng bối cảnh, cảm biến và vật thể. Mô hình gặp khung tương tự lúc huấn luyện nên bài kiểm định dễ hơn. |
| 2 | Trộn trực tiếp `gen_pool` sẽ cho lợi ích thấp hoặc làm giảm Recall `night_rain` và có thể làm giảm chất lượng `day_clear`. | Vật ma và vật bị bỏ sót tạo nhãn sai theo cả hai chiều, còn các mẫu có hộp lệch làm tăng nhiễu. Trộn cùng ngân sách cũng giảm trọng số dành cho cảnh thật. |
| 3 | Oversample 24 khung ×15 tạo 360 lượt nhưng ESS riêng cho nhóm lặp vẫn là 24. | Mỗi khung gốc nhận cùng trọng số 15. Theo công thức Kish, ESS = 360² / (24 × 15²) = 24. |
| 4 | Targeted DR sẽ đạt Recall đêm mưa cao hơn wide DR trên dữ liệu thật. | Hiệu chỉnh tỷ lệ rớt tín hiệu và biên độ theo log thật giúp mô hình học đúng phạm vi vận hành. Nhiễu quá rộng xóa tín hiệu có ích. |
| 5 | F1 `day_clear` sẽ cảnh báo khi `α = 0,85` làm mô hình quên nhóm cũ, kể cả lúc Recall giữ tương đối tốt. | F1 kết hợp Precision và Recall. Nếu mô hình báo nhầm nhiều hơn, Precision và F1 sẽ giảm. Mức giảm Recall vẫn cần được kiểm tra riêng. |

## 2. Kiểm toán ban đầu và rò rỉ cảnh (CP1)

| Cách chia | Recall tổng | Macro Recall | Recall `day_clear` | Recall `night_rain` | Cảnh chung / khung val bị rò rỉ |
|---|---:|---:|---:|---:|---:|
| Theo cảnh (`honest_split`) | 88,89% | 86,11% | 97,78% | 53,33% | 0 / 0 |
| Theo khung (`leaky_split`) | 96,30% | 93,80% | 97,92% | 81,82% | 216 / 432 |

`optimism_gap` của `night_rain` là **+28,48 điểm phần trăm**. Ở bản chia theo cảnh, `day_clear` chiếm 360/612 khung kiểm định trong khi `night_rain` chiếm 120/612. Recall tổng 88,89% che khuất việc chỉ phát hiện 32/60 mẫu dương tính đêm mưa. Với bản chia theo khung, cả 432 khung val có cảnh xuất hiện trong train. Các khung cùng cảnh chia sẻ bối cảnh và trạng thái cảm biến, tạo điều kiện để head tận dụng đặc trưng cảnh đã gặp. Kết quả 18/22 mẫu dương tính đêm mưa ở bản chia này đánh giá một tập cảnh dễ hơn. Bản chia nhóm tự tạo cũng có 0 cảnh chung. Nguồn số liệu gồm `cp1_audit.json` và `fig_cp1_slices.png`.

## 3. Phễu làm sạch dữ liệu AI sinh và cỡ mẫu hiệu dụng (CP2–CP3)

| Giai đoạn | Còn lại | Loại ở bước này | Diễn giải |
|---|---:|---:|---|
| Kho `gen_pool` | 640 | — | Đầu vào trước cổng xác minh nhãn. |
| Label Trust | 443 | 197 | 65 thiếu vật, 65 lệch hộp, 67 vật ma. Cổng ghi một nguyên nhân đầu tiên cho mỗi mẫu. Trên 60 mẫu kiểm tay, giữ 41/41 mẫu sạch và loại toàn bộ 19 mẫu bẩn. |
| Khử rò rỉ và trùng lặp | 322 | 121 | Loại 20 mẫu tương tự với real val và 101 mẫu trùng trong kho sinh. |
| Ngân sách mẫu giàu thông tin | 140 | 182 | Giữ các mẫu gần biên của `det-v1` và bảo đảm tỷ lệ tối thiểu từng lớp khi nguồn có đủ mẫu. Phép trộn CP5 dùng toàn bộ kho sau bước khử trùng. |

Trên tập train thật có 684 khung, 12 khung `night_rain` có trọng số 15 và 672 khung khác có trọng số 1. Tổng trọng số là 852, nhưng ESS Kish chỉ **215,27** vì tổng bình phương trọng số là `672 + 12 × 15² = 3.372`. Với 852 mẫu độc lập có trọng số đều, ESS đạt 852. Số lượt cập nhật danh nghĩa tăng trong khi thông tin của các khung lặp tập trung ở cùng 12 quan sát. Để riêng nhóm đêm mưa thì tăng đều trọng số vẫn giữ ESS của nhóm ở 12. Nguồn số liệu gồm `cp2_label_trust.json`, `cp3_curation.json` và `fig_cp3_funnel.png`.

## 4. Thu hẹp khoảng cách Sim-to-Real (CP4)

Sau khi loại 9 hàng có giá trị phi hữu hạn và 4 hàng vượt biên độ, còn 407/420 mẫu sim. Từ log thật đêm mưa chưa gán nhãn, tỷ lệ rớt tín hiệu `dropout_p` ước lượng **18,42%**. Khoảng cách L2 giữa hai vectơ trung bình theo kênh là **10,41919**.

| Cấu hình | Recall `night_rain` | Recall `day_clear` | F1 `day_clear` | Macro Recall |
|---|---:|---:|---:|---:|
| `real_only` | 53,33% | 97,78% | 97,24% | 86,11% |
| `raw_sim` | 68,33% | 48,33% | 55,77% | 75,00% |
| `wide_dr` | 76,67% | 96,11% | 96,11% | 92,36% |
| `targeted_dr` | 96,67% | 95,00% | 93,96% | 97,92% |

Sim thô nâng Recall đêm mưa 15,00 điểm nhưng làm Recall ban ngày mất 49,44 điểm. Thang đo và độ phân tán theo kênh lệch với log thật, còn sim thô thiếu kiểu mất tín hiệu của cảm biến thật. Khi trộn, head học ranh giới dựa trên các giá trị đặc trưng khó xuất hiện ngoài thực tế. Wide DR phục hồi phần lớn Recall ban ngày, nhưng dropout 78% và nhiễu biên độ ±340% làm mất cấu trúc phân biệt lớp. Targeted DR căn chỉnh trung bình và độ lệch chuẩn, dùng tỷ lệ rớt tín hiệu đo từ log và thêm jitter hẹp. Recall đêm mưa tăng **28,33 điểm phần trăm** so với sim thô và 20,00 điểm so với wide DR. Nguồn số liệu gồm `cp4_sim_adapt.json` và `fig_cp4_sim_dr.png`.

## 5. Quyết định tỷ lệ trộn, hiệu chuẩn ngưỡng và bàn giao `det-v2` (CP5)

Trên tập kiểm định thật, tỷ lệ chọn là **`α* = 0,30`** tại ngưỡng mặc định 0,50. Ngưỡng bảo vệ giảm tối đa 4,00 điểm phần trăm so với `α = 0` tương ứng với F1 ban ngày tối thiểu 93,24% và Recall ban ngày tối thiểu 93,78%. Ba mức `0,45`, `0,65`, `0,85` vi phạm cả hai điều kiện. Chẳng hạn `α = 0,45` đạt Recall đêm mưa 100% nhưng chỉ có F1 ban ngày 92,56% và Recall ban ngày 93,33%.

| Cấu hình cùng ngân sách 684 | Ngưỡng | Recall `night_rain` | F1 `day_clear` |
|---|---:|---:|---:|
| `v1`, `α = 0` | 0,50 | 53,33% | 97,24% |
| Oversample đêm mưa ×15 | 0,50 | 61,67% | 96,38% |
| Trộn bừa, `α = 0,30` | 0,50 | 45,00% | 71,04% |
| Lọc nhãn + Targeted DR, `α = 0,30` | 0,50 | 98,33% | 94,25% |
| Ứng viên `det-v2` sau chọn ngưỡng | 0,60 | 93,33% | 93,79% |

Ngưỡng hiệu chuẩn **0,60** đạt F1 đêm mưa **96,55%**, Precision đêm mưa 100% và FPR ban ngày **4,44%** (8/180 âm tính). ECE **0,036502** đo trên xác suất của head. Việc đổi ngưỡng làm thay đổi quyết định nhị phân, còn xác suất dùng để tính ECE giữ nguyên. Ứng viên bàn giao có Precision ban ngày 95,40% và Recall ban ngày 92,22%. Mức Recall này thấp hơn `v1` 5,56 điểm, nên cổng Day 28 cần đo lại ràng buộc Recall tại chính ngưỡng triển khai. Hai lần chọn giải quyết hai mục tiêu khác nhau, với CP5 bảo vệ F1/Recall khi trộn và bảo vệ FPR khi chỉnh ngưỡng.

Tập test bẫy gồm 240 mẫu từ kho dùng để trộn và 60 mẫu thật. Đường Recall của nó đạt 97,33% ở cả `α = 0,65` và `0,85`, cao hơn 95,33% tại `α*`. Nếu chọn theo đường này, `α = 0,65` vẫn thắng `α*` dù F1 ban ngày trên val thật chỉ 89,20%. Tỷ trọng mẫu sinh 80% và việc tái dùng mẫu từ nguồn huấn luyện thưởng cho hiệu suất trên dữ liệu quen thuộc, che khuất chi phí ở cảnh thật ban ngày. Nguồn số liệu gồm `cp5_mixing.json`, `candidate_v2.json` và `fig_cp5_mixing.png`.

| Lỗi cài sẵn | Vị trí và hệ quả | Sửa |
|---|---|---|
| B1 | `audit.optimism_gap` lấy hiệu ngược dấu, khiến mức thổi phồng do rò rỉ xuất hiện như suy giảm. | Lấy Recall chia theo khung trừ Recall chia theo cảnh. |
| B2 | `label_trust.box_area` có thể cho diện tích dương khi cả hai cạnh đảo chiều, khiến verifier giữ hộp sai. | Chặn từng chiều ở 0 trước khi nhân. |
| B3 | `sim_adapt.channel_mean_std` gộp cả ma trận, xóa khác biệt thang đo giữa các kênh. | Tính mean và std theo `axis=0`. |
| B4 | `mixing.expected_calibration_error` cho mọi bin có trọng lượng bằng nhau, làm bin ít quan sát chi phối quá mức. | Nhân sai số từng bin với tỷ trọng `n_b / N`. |

`build_v2_recipe` cho thử thách mở cân bằng lớp theo từng nguồn, thử các mức trộn và co trọng số của những kênh có dấu hiệu mang nhiều bối cảnh. Recipe dùng hiệu chuẩn Platt và chọn ngưỡng theo F1 đêm mưa, F1/FPR ban ngày và ECE trên val thật. Bản xem trước trên P1/P2 đạt 15/15 điểm. Kết quả trên Release Pack E1–E5 chưa được xác minh.

## 6. Đối chiếu dự đoán và đề xuất cho Buổi 13

1. **Đúng.** Chia theo khung cho Recall đêm mưa 81,82% so với 53,33% trên cảnh tách biệt. Việc 432/432 khung val chia sẻ cảnh với train phù hợp với mức thổi phồng 28,48 điểm.
2. **Đúng trên đối chứng gộp.** Trộn bừa giảm Recall đêm mưa từ 53,33% xuống 45,00% và F1 ban ngày từ 97,24% xuống 71,04%. Đối chứng chứa cả `gen_pool` chưa qua Label Trust và sim chưa thích nghi, nên phép đo gộp tác động của nhiễu nhãn và chênh lệch miền.
3. **Đúng về ESS, số khung cá nhân khác ví dụ.** Ví dụ 24 khung có ESS riêng bằng 24. Ở dữ liệu này, 12 khung đêm mưa cho 180 lượt và ESS riêng bằng 12. Tiếp tục tính cả train cho ESS 215,27 trên 852 lượt.
4. **Đúng.** Targeted DR đạt Recall 96,67% so với 76,67% của wide DR. Dropout đo được 18,42% thấp đáng kể so với 78% của wide DR, cho thấy lý do cần điều chỉnh biên nhiễu theo log thật.
5. **Đúng.** Ở `α = 0,85`, F1 ban ngày giảm từ 97,24% xuống 84,15%. Recall ban ngày cũng giảm từ 97,78% xuống 85,56%. Lợi ích tối đa 100% Recall đêm mưa đi kèm giảm khả năng xử lý nhóm vận hành phổ biến.

Ở Buổi 13, cố định trọng số và ngưỡng ứng viên trước khi chạy kiểm thử vòng kín trên log thật mới, tách theo `scene_id` và theo phiên thu thập. Chạy `det-v1` song song trên các cảnh đó, đo Recall/F1 đêm mưa và Precision/Recall/F1/FPR ban ngày, rồi bootstrap theo cảnh để ước lượng khoảng tin cậy cho mức chênh. Giữ hai yêu cầu bảo vệ F1 và Recall ban ngày trong 4 điểm phần trăm cùng FPR không quá 5%. Nếu Recall của ngưỡng 0,60 tiếp tục hụt, chỉnh trên một tập hiệu chuẩn riêng dưới đồng thời các điều kiện bảo vệ, sau đó kiểm lại trên cảnh giữ kín mới trước khi phát hành.
