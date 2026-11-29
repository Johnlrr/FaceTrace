# Đăng ký trước: năm phép so sánh chính

> **Bản nháp, cả nhóm duyệt và chốt trước 21:00 thứ Ba 01/12/2026.** Sau thời điểm đó file này không được sửa. Mọi phân tích không có trong file được ghi là "khám phá thêm" trong bài.

Nguồn: mục 6.6 của `PROPOSAL.md`. File này chỉ định nghĩa cụ thể cách đo, để không ai phải chọn cách đo sau khi đã thấy kết quả.

## Cần nhóm quyết định trước khi khóa

Proposal không ghi các chi tiết dưới đây. Bản nháp điền giá trị đề xuất. Nhóm giữ hoặc sửa, rồi xóa mục này.

- Ngưỡng chính là BPCER 5%. Mức 1% chỉ báo cáo thêm.
- Bootstrap 10.000 lần, seed 2026, khoảng phân vị. p-value lấy từ cùng phân phối bootstrap.
- Có 3 seed thì lấy trung bình theo generator trước khi làm thống kê.
- Phân tích độ nhạy: chạy lại khi bỏ hai generator đã xem ở v1.
- Baseline metadata tốt nhất chọn theo trung vị AUROC trên val. Nếu hòa, chọn baseline có trung bình AUROC trên val cao hơn, rồi đến baseline đơn giản hơn (đuôi file, dung lượng, cây kích thước, cây toàn bộ metadata).

## Quy ước chung

- **Dữ liệu:** `manifests/aiface_main.csv` và 6 lượt chia trong `manifests/folds.csv`. Mỗi generator làm test đúng một lần.
- **Đơn vị thống kê là generator.** Mỗi giá trị là một số đo trên một generator test, so với ảnh thật của tập test cùng lượt chia. Nếu có 3 seed, lấy trung bình 3 seed cho mỗi generator trước khi làm thống kê.
- **Ngưỡng quyết định** chốt trên tập val của từng lượt chia, sao cho 5% ảnh thật bị báo nhầm (BPCER 5%). Không bao giờ chọn ngưỡng trên tập test.
- **Khoảng tin cậy 95%:** bootstrap ghép cặp, lấy mẫu lại các generator test với hoàn lại, 10.000 lần, seed 2026. Dùng khoảng phân vị.
- **p-value:** từ cùng phân phối bootstrap, hai phía: `2 × min(P(Δ* ≤ 0), P(Δ* ≥ 0))`.
- **Hiệu chỉnh Holm** cho bốn phép kiểm định (phép 2 đến phép 5), mức ý nghĩa 0,05.
- **Generator đã xem ở v1** (STARGAN, StableDiffusion_Inpainting): nằm trong phân tích chính. Báo cáo thêm một lần bỏ hai generator này, gọi là phân tích độ nhạy.
- **Số liệu** để 3 chữ số thập phân.

## Năm phép so sánh

### 1. Quy tắc metadata tốt nhất (mô tả, không kiểm định)

Với mỗi dataset (AI-Face, DeepFakeFace, ArtiFact) và mỗi cách lấy mẫu (chỉ imdb_wiki; cân bằng định dạng nếu có FFHQ):
- chạy bốn baseline metadata của `src/audit/baselines.py`;
- báo cáo AUROC và Balanced Accuracy của từng generator test;
- báo cáo trung vị và giá trị nhỏ nhất trên các generator của baseline tốt nhất.

Baseline tốt nhất là baseline có trung vị AUROC trên val cao nhất.

### 2. Phần Forensic thêm vào Local, trước và sau khi gỡ lối tắt

- Với mỗi generator test `g`: `gain(g, điều kiện) = AUROC(Local + Forensic) − AUROC(Local)`.
- Đại lượng kiểm định: `Δ(g) = gain(g, dữ liệu gốc) − gain(g, chuẩn hóa đầy đủ)`.
- H0: trung bình của Δ trên các generator bằng 0.

### 3. Local so với Global sau khi gỡ lối tắt

- Trên dữ liệu chuẩn hóa đầy đủ: `Δ(g) = AUROC_Local(g) − AUROC_Global(g)`.
- H0: trung bình bằng 0.

### 4. Ngụy trang định dạng làm tăng tỷ lệ né tránh

- Tỷ lệ né tránh (APCER) của generator `g` là tỷ lệ ảnh AI của `g` có điểm dưới ngưỡng.
- `Δ(g) = APCER(ảnh AI đã ngụy trang định dạng) − APCER(ảnh AI gốc)`, tính trên detector v1.
- Ngụy trang định dạng: lưu lại thành JPEG ở kích thước gốc, chất lượng 95, lấy mẫu màu 4:2:0. Đây là thông số của mọi ảnh thật imdb_wiki trong gói pilot (16.000/16.000 ảnh, đo bằng `src/audit/metadata.py`, xem `manifests/aiface_pilot_v1.csv`).
- H0: trung bình bằng 0.
- CNNDetection và UnivFD: báo cáo cùng đại lượng kèm khoảng tin cậy, nhưng không tính vào hiệu chỉnh Holm.

### 5. Phòng thủ trước kẻ tấn công dùng mô hình thay thế

- Kẻ tấn công chọn trên mô hình thay thế (huấn luyện ở lượt chia khác) biến đổi có tỷ lệ né tránh cao nhất, rồi áp biến đổi đó lên hệ thống thật.
- `Δ(g) = APCER(detector chuẩn hóa) − APCER(detector chuẩn hóa + tăng cường + chốt lại ngưỡng)`.
- Chỉ tính những ảnh mà ArcFace vẫn nhận là cùng người với ảnh gốc, theo ngưỡng hiệu chỉnh ở `src/evasion/identity.py`.
- H0: trung bình bằng 0.

## Những gì được chốt cùng file này

- Danh sách generator và các nhóm: `manifests/aiface_main.csv` tại commit khóa thiết kế.
- Kích thước và chất lượng nén cho dữ liệu chuẩn hóa: Linh chốt bằng ba phép thử rò rỉ trên train và val, ghi vào đây trước khi khóa.
- Danh sách 10 biến đổi: `src/evasion/transforms.py` tại commit khóa thiết kế.

| Tham số | Giá trị |
|---|---|
| Kích thước sau đồng bộ | _(Linh điền)_ |
| Chất lượng JPEG khi nén lại | _(Linh điền)_ |
| Ngưỡng ArcFace giữ danh tính | _(Nguyên điền)_ |
| Commit khóa thiết kế | _(điền khi khóa)_ |
