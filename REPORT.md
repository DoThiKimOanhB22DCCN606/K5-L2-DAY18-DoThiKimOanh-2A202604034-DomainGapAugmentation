# Báo cáo Day 18

Mã số: 2A202604034
Link fork GitHub: [link](https://github.com/DoThiKimOanhB22DCCN606/K5-L2-DAY18-DoThiKimOanh-2A202604034-DomainGapAugmentation/tree/main)
Nơi train và thiết bị (CPU/GPU): máy cá nhân, CPU Intel Core Ultra 7 155U, Python 3.11, ultralytics 8.4.214

## 1. Dữ liệu và rà nhãn

| Tập | Giữ nguyên | Chỉnh | Thêm | Xóa | car | person |
|---|---:|---:|---:|---:|---:|---:|
| 24 ảnh `test_real` | 121 | 4 | 14 | 18 | 112 | 27 |
| 30 ảnh `real_train` | 140 | 6 | 17 | 31 | 146 | 17 |

Mỗi ảnh được xem ở cỡ phóng to 3 lần, vùng tối hoặc khó được làm sáng và phóng to 9 lần. Nhãn gán sẵn có bốn nhóm lỗi chính:

- **Gán nhầm đầu xe của camera:** nhiều ảnh train có box `car` ở mép dưới, ví dụ r047, r054 và r061. Đây là lỗi bị xóa nhiều nhất ở tập train.
- **Gán người đi xe đạp thành `person`:** r011, r018, r025, r031, r033 và r034. Các box này bị xóa theo quy tắc nhãn.
- **Gán vật khác thành `car`:** biển hiệu ở r031, bệ trang trí ở r032 và xe điện sân golf ở r063. Một số xe còn bị gán hai box, ví dụ ở r028.
- **Bỏ sót người và xe ở vùng tối hoặc bị che:** thêm hai người ở r027, một người ở r015 và bốn người ở r058, nơi phần đầu đã bị che để ẩn danh.

Trường hợp khó nhất là r012, r014 và r029. Ở r014, chỉ thấy một người cúi về trước sau bụi cây, không thấy rõ xe. Ở r029, một người đeo ba lô chống chân bên xe đạp. Cả ba được coi là người đi xe đạp nên không gán `person`. Nếu người chấm hiểu khác, AP50 của `person` sẽ thay đổi vì tập này chỉ có 27 người.

## 2. Baseline và domain gap

Domain gap (điểm AP50): 69.5

| Baseline | AP50 thật | AP50 car (ảnh thật) | AP50 person (ảnh thật) | AP50 synth |
|---|---:|---:|---:|---:|
| real_only | 42.4 | 70.3 | 14.6 | 74.4 |
| synth_only | 30.3 | 44.6 | 16.0 | 99.8 |

`synth_only` gần như hoàn hảo trên ảnh mô phỏng (99,8) nhưng chỉ đạt 30,3 trên ảnh thật. Model học tốt những gì có trong simulator mà không chuyển được sang đường thật. Ở ngưỡng tin cậy 0,25, lượt này có precision 86,4 nhưng recall chỉ 27,3, nên lỗi chính là bỏ sót chứ không phải báo nhầm.

Trong `results/synth_only_misses.jpg`, ảnh r015 cho thấy model bỏ sót hai ô tô lớn đỗ sát bên phải, bị che và cắt ở mép ảnh, cùng nhóm người nhỏ trong bóng râm bên trái. Ở r020, nó bỏ sót gần hết dãy xe nhỏ đỗ hai bên đường.

Một khác biệt có thể giải thích lỗi này là cỡ và mật độ vật thể. Trong ảnh mô phỏng, người cao trung vị 70 pixel và mỗi ảnh thường chỉ có một người cùng rất ít xe. Trong nhãn gán sẵn của ảnh thật để so cấu hình, người cao trung vị 40 pixel và nhiều xe đỗ chồng lên nhau. Ngoài ra, một nửa ảnh mô phỏng là ban đêm, còn ảnh thật đều chụp ban ngày.

`real_only` yếu nhất ở `person` (14,6). Tập train thật chỉ có 17 người, nên các lượt sau tập trung vào lớp này.

## 3. Quá trình thử nghiệm

Mọi lượt dùng seed 0, 400 bước và `freeze` 10. Mỗi lượt chỉ đổi một yếu tố so với lượt được ghi ở cột "Đổi gì". Số người tìm được tính ở ngưỡng tin cậy 0,25, trên tổng số 27 người.

| Lượt | Đổi gì | AP50 thật | person | Người tìm được | Quyết định |
|---|---|---:|---:|---:|---|
| thu1 | `real_only` + 200 ảnh mô phỏng | 43.9 | 19.9 | 5 | Tăng ít, thử giảm số lượng |
| thu2 | thu1, giảm còn 100 ảnh mô phỏng | 47.4 | 24.0 | 8 | Giữ 100 ảnh |
| thu3 | thu2 + `fliplr` 0,5 (đơn giản) | 49.4 | 22.4 | 6 | Giữ lật ngang |
| thu4 | thu3 + dán người và ô tô nhỏ (nâng cao) | 56.1 | 40.4 | 13 | Giữ dán vật thể |
| thu5 | thu3, chỉ lấy ảnh mô phỏng ban ngày | 45.7 | 19.6 | 9 | Bỏ bộ lọc này |
| thu6 | thu4, tăng `imgsz` từ 480 lên 640 | 63.7 | 48.6 | 13 | Chọn |

**Số lượng ảnh mô phỏng (thu1, thu2).** Giả thuyết là ảnh mô phỏng bù được phần thiếu người. Cả hai lượt đều hơn `real_only`, nhưng 200 ảnh kém 100 ảnh. Có thể vì tổng số bước cố định: càng nhiều ảnh mô phỏng thì 30 ảnh thật càng ít được lặp lại. AP50 `car` của thu1 (67,9) còn thấp hơn `real_only` (70,3).

**Lật ngang (thu3).** Giả thuyết là đường phố gần đối xứng nên lật ngang an toàn. AP50 chung tăng 2,0 điểm nhờ `car` (70,8 lên 76,4), còn `person` giảm nhẹ. Mức này nhỏ nên có thể là nhiễu. `results/thu3_batch.jpg` cho thấy chữ CARLA trên một xe buýt bị lật ngược, còn box vẫn khớp người và xe.

**Dán vật thể (thu4).** thu2 và thu3 còn bỏ sót nhiều người nhỏ, nên giả thuyết là cần thêm người cỡ nhỏ trên nền ảnh thật. Mỗi ảnh thật có thêm một bản sao được dán 1–3 ô tô và 0–4 người. Tổng số người trong 30 bản sao là 53, so với 17 ở ảnh gốc. AP50 `person` tăng từ 22,4 lên 40,4, còn `car` giảm từ 76,4 xuống 71,8. Trong `results/thu4_augmented.jpg`, vật dán vẫn nhận ra được nhưng thiếu bóng đổ, có chiếc xe trông mờ và lệch màu so với nền. Ở `r063_c1` trong `results/thu4_batch.jpg`, một ô tô dán nằm sát xe thật nên hai box chồng lên nhau.

**Lọc ảnh mô phỏng (thu5).** Ảnh thật đều là ban ngày, nên giả thuyết là bỏ ảnh đêm sẽ thu hẹp gap. Bộ lọc `night: 0` còn 224 ảnh, lượt này lấy 100 ảnh. Kết quả giảm 3,7 điểm so với thu3, nên giả thuyết không được ủng hộ. Tập 100 ảnh của thu3 có 54 ảnh đêm, và số vật thể gần như bằng nhau (62 và 61 xe, đều 104 người). Ánh sáng vì vậy có lẽ không phải phần chính của gap, nhưng hai lượt cũng dùng các ảnh khác nhau.

**Tăng cỡ ảnh (thu6).** Vật ở xa chỉ cao khoảng 20–35 pixel, nên giả thuyết là ảnh lớn hơn giúp tìm được chúng. AP50 tăng 7,6 điểm, `car` từ 71,8 lên 78,8 và `person` từ 40,4 lên 48,6. Số người tìm được vẫn là 13, nên phần tăng của `person` đến từ việc xếp hạng dự đoán tốt hơn. Thời gian train tăng từ khoảng 5 phút lên 9 phút trên CPU.

Không sửa `scripts/augment.py`.

## 4. Kết quả và kết luận

| Thử nghiệm | Thật+Synth+Aug | Bước | imgsz | freeze | AP50 thật | car | person | Recall | Precision | AP50 synth |
|---|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| real_only | 30+0+0 | 400 | 480 | 10 | 42.4 | 70.3 | 14.6 | 56.8 | 73.8 | 74.4 |
| synth_only | 0+448+0 | 400 | 480 | 10 | 30.3 | 44.6 | 16.0 | 27.3 | 86.4 | 99.8 |
| thu6 | 30+100+30 | 400 | 640 | 10 | 63.7 | 78.8 | 48.6 | 69.1 | 77.4 | 99.8 |
| thu4 | 30+100+30 | 400 | 480 | 10 | 56.1 | 71.8 | 40.4 | 61.9 | 73.5 | 100.0 |
| thu3 | 30+100+0 | 400 | 480 | 10 | 49.4 | 76.4 | 22.4 | 60.4 | 80.8 | 99.8 |
| thu2 | 30+100+0 | 400 | 480 | 10 | 47.4 | 70.8 | 24.0 | 61.2 | 73.9 | 99.8 |
| thu5 | 30+100+0 | 400 | 480 | 10 | 45.7 | 71.8 | 19.6 | 60.4 | 69.4 | 99.5 |
| thu1 | 30+200+0 | 400 | 480 | 10 | 43.9 | 67.9 | 19.9 | 53.2 | 72.5 | 99.8 |

**Cấu hình đã chọn: `thu6`.** AP50 trên ảnh thật là 63,7, cao hơn `real_only` 21,3 điểm. Phần lớn mức tăng đến từ `person` (14,6 lên 48,6); `car` tăng từ 70,3 lên 78,8.

Hai thay đổi có mức tăng lớn nhất là dán vật thể nhỏ vào ảnh thật (+6,7 điểm) và tăng cỡ ảnh (+7,6 điểm). Chỉ thêm nhiều ảnh mô phỏng hơn thì không đủ.

**Giới hạn của bằng chứng:**

- Bảy cấu hình khác được so với `thu6` trên cùng 24 ảnh, và các lượt sau được thiết kế sau khi xem lỗi trên chính tập này. Con số 63,7 vì vậy có thể lạc quan hơn kết quả trên tập chấm riêng.
- Tập này chỉ có 27 người, nên thêm hoặc mất một người đã đổi recall của `person` khoảng 3,7 điểm. Mỗi cấu hình chỉ chạy một seed, nên các chênh lệch vài điểm như giữa thu2 và thu3 chưa đủ để kết luận.
- Chưa chạy `real_only` ở `imgsz` 640, nên chưa tách được bao nhiêu phần của mức tăng 21,3 điểm chỉ do cỡ ảnh.

`thu6` vẫn bỏ sót 14 trong 27 người. `results/thu6_misses.jpg` cho thấy nhóm người trong bóng râm ở r015 và cả hai người đi bộ ở gần tại r024. Bước tiếp theo nên là chạy lại `thu4` và `thu6` với vài seed, rồi thử `real_only` ở 640.
