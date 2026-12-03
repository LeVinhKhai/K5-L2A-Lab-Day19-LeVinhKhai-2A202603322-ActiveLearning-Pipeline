# Báo cáo Day 19 · Active learning

Giữ các đề mục và điền nội dung vào từng chỗ trống. Nếu chưa có dữ liệu, điền `N/A` và lý do. Giữ thông tin cá nhân ngoài báo cáo.

## 1. Dữ liệu

- **Weight khởi tạo** `yolo26n.pt` (COCO), giữ nguyên cho mọi vòng; 50 epoch, imgsz 640, freeze=23.
- **Số ảnh test và số box theo từng lớp** (`car`, `truck`, `pedestrian`) 30 ảnh (đoạn ghi R04, R05, R06), 104 box: car 80, truck 12, pedestrian 12. 4 ảnh không có vật đạt tiêu chí: d19_035, d19_068, d19_139, d19_267.
- **Cách tôi chọn 20 ảnh vòng 0 và lý do** Dùng `al.py init --seed 42` và giữ nguyên danh sách gợi ý. Lệnh chia đều ảnh theo đoạn ghi: R01, R02, R03, R07, R08, R09 mỗi đoạn 3 ảnh, R10 có 2 ảnh. Hai ảnh trong cùng đoạn cách nhau ít nhất 3 giây. Lý do: tập train đầu tiên trải đủ 7 đoạn ghi của pool để có nhiều bối cảnh (đường phố, ánh sáng, mật độ xe), tránh lấy nhiều khung gần giống nhau trong một đoạn. Tôi không lọc ảnh theo nội dung để vòng 0 làm mốc ngẫu nhiên khi so với ảnh do model chọn ở vòng 1–2. Ảnh test (R04–R06) không có trong pool.
- **Quy ước tôi tự thêm khi gán nhãn** (kèm ID ảnh nếu có)
  - Pickup thùng thấp chuẩn có giá nóc hoặc giá thang → `car` (d19_037). Pickup lắp service body (hộp dụng cụ hai bên thùng) → `truck` (d19_070).
  - Vật có box cao dưới 16 px thì bỏ, kể cả khi nhìn rõ là xe. Vì vậy d19_068 có 0 box: chiếc xe giữa đường chỉ cao 14 px.
  - Xe buýt và shuttle cỡ lớn không gán, không đổi thành `truck` (d19_084).
  - Vật bị che một phần: gán nếu còn nhận ra lớp, box chỉ ôm phần nhìn thấy. Không quy định ngưỡng % bị che.

## 2. Kết quả từng phase

Dán bảng từ `results/summary.md` sau khi chạy `python3 tools/al.py summary`.

| Model | Ảnh train | mAP50 | Precision | Recall | F1 | AP50 car | AP50 truck | AP50 pedestrian |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| baseline | 0 | 0.701 | 0.827 | 0.779 | 0.802 | 0.883 | 0.435 | 0.785 |
| round0 | 20 | 0.760 | 0.835 | 0.827 | 0.831 | 0.914 | 0.554 | 0.812 |
| round1 | 35 | 0.813 | 0.798 | 0.837 | 0.817 | 0.907 | 0.667 | 0.865 |
| round2 | 50 | 0.787 | 0.809 | 0.856 | 0.832 | 0.914 | 0.601 | 0.846 |

**AP50** đo chất lượng phát hiện của từng lớp ở ngưỡng [IoU](docs/GUIDELINE.md#2-cách-vẽ-box) 0,50. **mAP50** là trung bình AP50 của các lớp có nhãn trong bộ test. Dấu `–` nghĩa là chỉ số chưa xác định, chẳng hạn AP50 của một lớp không có nhãn test.


## 3. Từng vòng active learning

Dùng số ảnh trong `selections/roundN.txt` làm mẫu số. Lấy số box từ `labels/roundN.edits.json`. Nếu còn ảnh chưa duyệt, ghi lý do.

| Vòng | Số ảnh đã duyệt / số ảnh được chọn | Số box giữ / chỉnh / đổi lớp / thêm / xóa | ID ảnh bất định tiêu biểu và vì sao model phân vân |
|---|---:|---|---|
| round1 | 15 / 15 | 56 / 8 / 2 / 22 / 5 | d19_091 (0,931): ngược sáng, bóng cây đậm trên mặt đường, xe đỗ trong vùng tối nên độ tin cậy quanh 0,5. d19_288 (0,931, 12 box có conf ≥ 0,05): lóa nắng và vệt lóe ống kính, nhiều xe nhỏ ở xa. Model gợi ý 71 box, tôi phải thêm 22 box (25% số box cuối), nên lỗi chính của model round0 là bỏ sót. |
| round2 | 15 / 15 | 41 / 4 / 2 / 8 / 8 | d19_060 (0,893, 11 box): nhìn từ phía sau một xe chuyên dụng có khung lồng, không rõ là car hay truck, cạnh đó có pickup trắng. d19_237 (0,841). Model gợi ý 55 box, chỉ cần thêm 8 và xóa 8, ít sót hơn vòng 1. |

Nếu đã hoàn thành vòng 3, thêm một dòng vào bảng.

## 4. Phân tích

- **So sánh model sau train với baseline COCO** (dùng AP50 theo từng lớp nếu có) Model cuối (round2, 50 ảnh train) đạt mAP50 0,787 so với 0,701 của baseline (+0,086). Theo lớp: car 0,883 → 0,914 (+0,031), truck 0,435 → 0,601 (+0,166), pedestrian 0,785 → 0,846 (+0,061). Recall tăng từ 0,779 lên 0,856, precision gần như giữ nguyên (0,827 → 0,809). Model tốt nhất trên test là round1 (mAP50 0,813). Từ round1 sang round2, mAP50 giảm 0,026, chủ yếu do truck (0,667 → 0,601). Tôi vẫn nộp model round2 theo quy định là dùng model của vòng cuối, không chọn model theo điểm test.
- Lớp nào cải thiện nhiều nhất, lớp nào kém nhất và vì sao? `truck` cải thiện nhiều nhất (+0,166 ở round2, +0,232 ở round1) nhưng vẫn là lớp kém nhất (0,601). Giả thuyết:
  1. Định nghĩa `truck` của guideline khác COCO. Pickup thùng thấp và van có kính bị tính là `car`, nên baseline COCO nhầm nhiều. Train trên nhãn của tôi giúp model học lại ranh giới này.
  2. Bộ test chỉ có 12 truck, mỗi xe bỏ sót hoặc nhận nhầm làm AP dao động mạnh. Ở round2 truck có TP 7, FP 7, FN 5.
  3. Các ca ranh giới car/truck (pickup có giá, van trắng, xe chuyên dụng) vẫn khó và tôi gán chưa hoàn toàn nhất quán (xem mục 5).

  `car` tăng ít nhất (+0,031) vì baseline đã tốt sẵn (0,883) và có 80 box test. `pedestrian` tăng vừa phải dù cả ba vòng chỉ có 14 box người đi bộ trong tập train.
- **Lỗi theo ID ảnh** (một ví dụ bỏ sót và một ví dụ nhận nhầm nếu có, kèm giả thuyết cho từng lỗi) Số liệu của model round2: FN = 15 (car 5, truck 5, pedestrian 5), FP = 21 (car 13, truck 7, pedestrian 1).
  - *Bỏ sót:* d19_266, hai người đi bộ (box cao 42 px và 29 px) đứng sát đuôi một xe con đang mở cốp, có kéo vali. Giả thuyết: người chồng lên box của xe và bị che một phần. Tập train chỉ có 14 box người đi bộ, nhiều khả năng có ít cảnh người đứng sát xe, nên model gộp người vào vùng xe hoặc cho độ tin cậy dưới 0,25.
  - *Nhận nhầm:* d19_220, model dự đoán `car` (0,80) cho chiếc pickup trắng có giá thang mà nhãn test là `truck`, đồng thời dự đoán `truck` (0,40) cho rơ-moóc kéo phía sau, vốn không được gán. Giả thuyết: theo quy ước pickup có giá → `car`, dự đoán của model là hợp lý, nhãn test của ảnh này không nhất quán với d19_037 (cùng chiếc xe, cùng đoạn R06, gán `car`). Rơ-moóc có thân hộp lớn nên model nhầm thành truck.
  - Ví dụ khác: d19_068, model dự đoán `car` (0,89) cho chiếc xe cao khoảng 14–17 px mà tôi bỏ vì dưới ngưỡng 16 px. Đây là lỗi ở ranh giới của quy tắc kích thước, không phải lỗi nhận dạng.
  - d19_184, model dự đoán `truck` (0,34) cho đuôi xe buýt ở mép trái. Guideline loại xe buýt nhưng hình dạng thân hộp giống xe tải.
- Ảnh model chọn khác gì so với ảnh tôi tự chọn ở vòng 0? Vòng 0 trải đều 7 đoạn ghi (2–3 ảnh mỗi đoạn) và không xét nội dung. Ảnh model chọn tập trung hơn: vòng 1 lấy 5/15 ảnh từ R07, vòng 2 lấy 4 ảnh từ R08 và 4 ảnh từ R03. Đó là các cảnh khó: ngược sáng và lóa (d19_091, d19_288), đông xe nhỏ ở xa (6–12 box có conf ≥ 0,05), phương tiện khó phân lớp (d19_060). Ảnh model chọn có nhiều box hơn: 88 box ở vòng 1 và 55 box ở vòng 2, so với 55 box ở vòng 0. Vì vậy mỗi ảnh gán nhãn đem lại nhiều thông tin hơn. Ở vòng 1, recall tăng và mAP50 tăng từ 0,760 lên 0,813.

Tìm dự đoán theo ID trong `results/roundN/test_predictions.csv`. Trong `preview.jpg`, box xanh là nhãn test và box đỏ là dự đoán. CSV và preview chỉ hiện dự đoán có độ tin cậy từ 0,25. AP50 còn tính dự đoán dưới ngưỡng này.

Nếu `fn = 0` (bỏ sót) hoặc `fp = 0` (nhận nhầm) trong `metrics.json`, ghi `N/A` cho loại lỗi tương ứng, ví dụ `N/A (FP = 0)`.

## 5. Giới hạn

- Bộ test 30 ảnh từ ba đoạn ghi giới hạn cách tôi diễn giải kết quả như thế nào?
  - Bộ test nhỏ, đặc biệt truck và pedestrian chỉ có 12 box mỗi lớp, nên một box đúng hay sai làm recall lớp đó thay đổi khoảng 8%. Mức chênh 0,026 mAP50 giữa round1 và round2 có thể chỉ là nhiễu.
  - Mỗi vòng chỉ train một lần, không đo phương sai theo seed.
  - Ba đoạn ghi R04–R06 chỉ đại diện cho vài con đường ban ngày, không có cảnh đêm hay mưa.
  - Nhãn test của tôi có một số chỗ không nhất quán: d19_220 gán `truck` cho pickup có giá trong khi d19_037 gán `car`. d19_084 có một box `truck` nằm trong vùng phản chiếu trên kính xe, lẽ ra phải bỏ. Các lỗi này làm AP truck thấp hơn thực tế. Tôi giữ nguyên bộ test đã chốt và ghi nhận ở đây thay vì sửa sau khi thấy kết quả.
- Tôi dừng ở vòng nào, vì sao và sẽ làm gì nếu có thêm hai giờ? Tôi dừng ở round2, vòng bắt buộc cuối cùng. Model đã chọn sẵn 15 ảnh cho round3 (`selections/round3.txt`) nhưng vòng 3 là tùy chọn và không cộng điểm. Nếu có thêm hai giờ, tôi sẽ:
  1. Làm round3 để xem mAP có ổn định lại không.
  2. Rà lại nhãn train theo quy ước pickup/van để thống nhất ranh giới car/truck.
  3. Train lại mỗi vòng với 3 seed để biết mức dao động thật.
  4. Thử `yolo26s.pt` như một thí nghiệm riêng, không dùng điểm test để chọn cấu hình.
