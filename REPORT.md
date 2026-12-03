# Báo cáo Day 19 · Active learning

## 1. Dữ liệu

- **Weight khởi tạo**: `yolo26n.pt` (COCO pretrained, cố định cho cả `baseline`, `round0`, `round1`, `round2`; cấu hình `50 epoch`, `imgsz=640`, `freeze=23`).
- **Số ảnh test và số box theo từng lớp**: 30 ảnh, tổng 111 box (`car`: 80, `truck`: 17, `pedestrian`: 14).
- **Cách tôi chọn 20 ảnh vòng 0 và lý do**: Dùng `python tools/al.py init --seed 42` để lấy ngẫu nhiên 20 ảnh trải đều qua các đoạn ghi trong `data/pool/images/`, đảm bảo hai ảnh cùng đoạn ghi cách nhau ít nhất 3 giây. Cách chọn này giúp tập khởi tạo bao phủ nhiều bối cảnh ánh sáng và mật độ giao thông khác nhau thay vì dồn vào một đoạn đường duy nhất.
- **Quy ước tôi tự thêm khi gán nhãn**: Áp dụng chặt ngưỡng chiều cao tối thiểu 16 px trên ảnh gốc 480×300 (loại bỏ toàn bộ xe/người ở xa dưới 16 px); pickup thùng chuẩn gán `car`, chỉ gán `truck` cho xe tải/van thân kín chở hàng; bỏ hẳn xe buýt, rơ-moóc và bóng phản chiếu kính lái.

## 2. Kết quả từng phase

| Model | Ảnh train | mAP50 | Precision | Recall | F1 | AP50 car | AP50 truck | AP50 pedestrian |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| baseline | 0 | 0.754 | 0.810 | 0.730 | 0.768 | 0.897 | 0.632 | 0.734 |
| round0 | 20 | 0.709 | 0.743 | 0.730 | 0.736 | 0.893 | 0.568 | 0.667 |
| round1 | 35 | 0.729 | 0.730 | 0.757 | 0.743 | 0.898 | 0.587 | 0.704 |
| round2 | 50 | 0.707 | 0.708 | 0.766 | 0.736 | 0.896 | 0.536 | 0.690 |

## 3. Từng vòng active learning

| Vòng | Số ảnh đã duyệt / số ảnh được chọn | Số box giữ / chỉnh / đổi lớp / thêm / xóa | ID ảnh bất định tiêu biểu và vì sao model phân vân |
|---|---:|---|---|
| round1 | 15 / 15 | 69 / 2 / 0 / 3 / 9 | `d19_238.jpg` (uncertainty `0.9167`), `d19_230.jpg` (`0.8740`): nhiều xe ở xa, bị che khuất một phần và có các box nhỏ sát ngưỡng 16 px nên confidence rơi gần 0.5. |
| round2 | 15 / 15 | 51 / 0 / 0 / 1 / 2 | `d19_207.jpg` (uncertainty `0.8321`), `d19_237.jpg` (`0.8273`): bối cảnh nhiều xe đỗ chồng nhau ở hai bên đường và người đi bộ nhỏ trong vùng tối. |

## 4. Phân tích

- **So sánh model sau train với baseline COCO**:
  - `baseline` (COCO gốc) đạt `mAP50 = 0.754` (`AP50 car = 0.897`, `truck = 0.632`, `pedestrian = 0.734`).
  - Sau `round0` (20 ảnh), `mAP50` giảm xuống `0.709` do tập train quá nhỏ (chỉ 9 `truck`, 6 `pedestrian`). Sang `round1` (35 ảnh), `mAP50` phục hồi lên `0.729` (+0.020) nhờ cả 3 lớp đều tăng (`car` lên `0.898` vượt baseline, `pedestrian` lên `0.704`, `truck` lên `0.587`).
  - Ở `round2` (50 ảnh), **Recall tăng đều qua mọi vòng** (`0.730 → 0.730 → 0.757 → 0.766`, vượt baseline +0.036), nhưng `Precision` giảm (`0.810 → 0.708`) và `AP50 truck` hạ xuống `0.536` khiến `mAP50` chung đạt `0.707`.
- **Lớp cải thiện nhiều nhất và lớp kém nhất**:
  - **Cải thiện tốt / ổn định nhất**: `car` (`0.893 → 0.898 → 0.896`) và `pedestrian` tăng mạnh ở `round1` (`0.667 → 0.704`, +0.037). `car` chiếm đa số mẫu train (134/172 box sau 3 vòng) nên đầu detect học rất vững.
  - **Kém nhất**: `truck` (`0.536` ở `round2`). Nguyên nhân là số mẫu `truck` trong tập train rất ít (vòng 2 chỉ bổ sung thêm 3 box `truck` so với 45 `car`), dễ bị nhầm hình dáng với SUV/pickup (`car`), và bộ test chỉ có 17 box `truck` nên chỉ vài lỗi dự đoán đã làm AP50 biến động mạnh.
- **Lỗi theo ID ảnh (trên `results/round2/test_predictions.csv`)**:
  - **Bỏ sót (FN)**: `d19_042.jpg` bỏ sót 1 `car` nhỏ (cao `16.7 px`, sát ngưỡng 16 px) và 1 `pedestrian` (`32.7 px`); `d19_024.jpg` bỏ sót 2 `truck` (`27.7 px` và `23.1 px`) cùng 1 `pedestrian` (`21.9 px`). Giả thuyết: ảnh gốc độ phân giải thấp (480×300), vật nhỏ hoặc bị che một phần không đủ đặc trưng khi chỉ mở khóa đầu detect (`freeze=23`).
  - **Nhận nhầm (FP)**: `d19_024.jpg` dự đoán `car` (`conf=0.869`, cao `23.7 px`) tại vị trí thực tế là `truck` (nhầm lớp `car`/`truck`), và `d19_267.jpg` dự đoán `truck` (`conf=0.803`, cao `61.2 px`) tại vật không thuộc 3 lớp cần gán. Giả thuyết: mất cân bằng lớp nghiêng mạnh về `car` và ít mẫu `truck` khiến ranh giới phân loại giữa `car`, `truck` và nền còn yếu.
- **Ảnh model chọn khác gì so với ảnh tự chọn ở vòng 0**:
  - Vòng 0 lấy đều theo thời gian nên có 4/20 ảnh trống (0 box) và nhiều khung hình đường thoáng, ít xe.
  - Ảnh ở `round1` và `round2` do chiến lược uncertainty sampling chọn có mật độ vật dày hơn (trung bình ~4–5 box/ảnh so với ~2.3 box/ảnh ở vòng 0), tập trung vào các cảnh xe đỗ chồng nhau, bị che khuất và vật nhỏ sát ngưỡng 16 px. Độ bất định đỉnh giảm từ `0.9167` (`round1`) xuống `0.8321` (`round2`) và số box phải sửa/xóa cũng giảm mạnh (từ 14 box ở `round1` xuống còn 3 box ở `round2`), cho thấy model ngày càng khớp với guideline hơn.

## 5. Giới hạn

- **Giới hạn của bộ test 30 ảnh từ ba đoạn ghi**: Với 30 ảnh và chỉ 17 box `truck`, 14 box `pedestrian`, độ phân giải phép đo khá thô — chỉ 1–2 box FN/FP ở lớp thiểu số đã làm AP50 nhảy ±0.03 đến ±0.05. Ngoài ra, 3 đoạn ghi chưa đại diện cho điều kiện ban đêm, mưa hoặc đường cao tốc, nên khó khẳng định khả năng tổng quát hóa ngoài miền.
- **Điểm dừng và hướng làm tiếp nếu có thêm hai giờ**: Tôi dừng sau `round2` (50 ảnh train) vì đã hoàn thành đủ 2 vòng Active Learning theo yêu cầu và Recall đã đạt `0.766` (cao hơn baseline). Nếu có thêm 2 giờ, tôi sẽ: (1) chạy tiếp `round3` trên 15 ảnh model đã gợi ý sẵn ở `selections/round3.txt`, đồng thời ưu tiên bổ sung thêm mẫu `truck` và `pedestrian` để giảm mất cân bằng lớp; (2) mở rộng bộ test thêm các đoạn ghi đa dạng hơn (trời tối, ngược sáng) để đo ổn định hơn.
