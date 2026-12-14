# Phần mở rộng · Lab Day 27

Dữ liệu dùng MSHV `2A202603549` và bản chia thật theo cảnh của CP5. Các cấu hình giữ ngân sách tổng trọng số 684, cùng lưới `α` và cùng ràng buộc F1/Recall `day_clear` giảm tối đa 4,00 điểm phần trăm.

## ST1 · Chọn ngưỡng Label Trust trên tập kiểm tay

Chạy `python -m stretch.tune_trust`. Script quét các mốc IoU và score làm thay đổi tập giữ lại trên 60 mẫu kiểm tay. Cặp ngưỡng phải đạt `clean_precision_kept ≥ 0,98`. Trong các cặp hợp lệ, script tối đa hóa số mẫu kiểm tay được giữ, ưu tiên Precision cao hơn rồi chọn cặp gần mặc định nhất. Sau đó áp dụng ngưỡng lên toàn bộ `gen_pool`, khử trùng và lẫn tập val, ghép sim đã qua Targeted DR và chạy lại quy trình CP5.

| Cấu hình | IoU tối thiểu | Score tối thiểu | Giữ trong 60 mẫu | Precision sạch | Giữ trong `gen_pool` | Sau khử trùng/rò rỉ | `α*` | Recall đêm mưa ở 0,50 | Recall đêm mưa sau hiệu chuẩn |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| Mặc định | 0,60 | 0,55 | 41 | 100,00% | 443 | 322 | 0,30 | 98,33% | 93,33% |
| Quét lưới | 0,60 | 0,55 | 41 | 100,00% | 443 | 322 | 0,30 | 98,33% | 93,33% |

Ngưỡng mặc định đã giữ 41 mẫu sạch trong tập audit. Khi giữ thêm một mẫu bẩn, Precision tối đa còn `41/42 = 97,62%`, dưới sàn 98%. Do đó ngưỡng tự chọn giữ nguyên và Recall đêm mưa thay đổi **0,00 điểm phần trăm**. Kết luận dựa trên 60 mẫu kiểm tay. Với audit độc lập lớn hơn, mỗi mẫu bẩn chiếm tỷ trọng nhỏ hơn và cặp ngưỡng được chọn có thể thay đổi.

## ST2 · Hard mining ở cùng ngân sách

Chạy `python -m stretch.hard_mining --seed 42`. Dùng `det-v1` huấn luyện trên tập thật để tính `|p − 0,5|` cho 729 mẫu tổng hợp sau làm sạch (322 mẫu AI sinh và 407 mẫu sim đã thích nghi). Hai nhánh giữ cùng 364 mẫu. Nhánh hard giữ các mẫu có biên nhỏ nhất, nhánh ngẫu nhiên lấy mẫu đều không hoàn lại. Biên trung bình lần lượt là 0,1618 và 0,2793, còn tỷ lệ dương lần lượt là 54,12% và 49,45%.

| `α` | Recall đêm mưa ngẫu nhiên | F1 ban ngày ngẫu nhiên | Recall đêm mưa hard | F1 ban ngày hard |
|---:|---:|---:|---:|---:|
| 0,00 | 53,33% | 97,24% | 53,33% | 97,24% |
| 0,10 | 86,67% | 95,58% | 83,33% | 95,58% |
| 0,20 | 93,33% | 95,05% | 86,67% | 95,05% |
| 0,30 | 98,33% | 94,54% | 93,33% | 95,03% |
| 0,45 | 100,00% | 93,19% | 98,33% | 94,25% |
| 0,65 | 100,00% | 91,01% | 100,00% | 92,93% |
| 0,85 | 100,00% | 85,56% | 100,00% | 88,11% |

Nhánh ngẫu nhiên chọn `α* = 0,30`, Recall ban ngày 96,11%. Nhánh hard chọn `α* = 0,45`, Recall ban ngày 95,56%. Cả hai đạt Recall đêm mưa 98,33% tại ngưỡng mặc định và 93,33% tại ngưỡng sau hiệu chuẩn. Hard mining giữ F1 ban ngày tốt hơn khi `α` cao, nhưng ở `α = 0,30` Recall đêm mưa thấp hơn nhánh ngẫu nhiên 5,00 điểm. Điểm bất định của `det-v1` chọn nhiều mẫu gần biên, đồng thời thay đổi tỷ lệ lớp và giảm số ví dụ có tín hiệu lớp rõ. Trên lần rút seed 42, lấy ngẫu nhiên đạt cùng Recall đêm mưa với trọng số tổng hợp thấp hơn. Kết quả của một seed chưa ước lượng được độ biến thiên của đối chứng ngẫu nhiên.
