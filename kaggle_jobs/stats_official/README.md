# Thống kê chính thức từ điểm đã lưu

Job này chỉ đọc output `dinhbaobao/facetrace-score`; không fit đầu mô hình và không gọi detector để chấm lại ảnh. Kernel private, dùng CPU, tắt internet. Đầu Local chạy riêng khi có `scores_local.csv`.

Đầu vào được ghim:

- `result.json`: SHA-256 `bda694265bc41a79bdff678f2e3e3e818216d99b0f8e3626f55e7eedaef10a6e`.
- `scores.csv`: SHA-256 `019645d7f2fadb9f5f531324a7c9a18806794126bdaecd7ba7ae4a9a6243539e`, 1.241.568 dòng; báo cáo nguồn phải là `official`, đủ 24 lần fit hội tụ, không thiếu/trùng/thừa khóa hoặc giá trị không hữu hạn.
- Code dataset private `ntklinhfitus/facetrace-linh-code`: snapshot `08a6589`. Bảy file phân tích được so với bản khóa `ddbcd7c`; hồ sơ ghi nhận khóa tại `224ae6f`. Các file hỗ trợ và dựng hình được ghim theo snapshot đã được ghi nhận ở Mục 12.

Wrapper từ chối thay đổi nội dung trước khi import code phân tích. Bản checkout CRLF được đối chiếu sau chuẩn hóa LF. Harness còn kiểm tra version và hash manifest của kernel nguồn trước khi submit. Nếu nguồn được chạy version mới, dừng và đối chiếu bằng chứng trước khi sửa cấu hình; không tự dùng điểm khác.

```powershell
& .\.venv\Scripts\python.exe -m tools.kaggle kernel run --account ntklinhfitus --kaggle-bin .venv/Scripts/kaggle.exe --kind experiment --run-id linh_stats_official_20261205_01 --config kaggle_jobs/stats_official/kernel.yaml --source kaggle_jobs/stats_official
```

Source của wrapper phải được commit trước lần chạy experiment. Trước đó, kiểm thử nhỏ kiểm tra các chốt nguồn và đường chạy không có biến `__file__` như trong notebook Kaggle; bộ thống kê, điểm vận hành và dựng hình đã được kiểm tra ghép trên điểm giả lập.

Job đo thời gian đọc 2% CSV trước khi xử lý toàn bộ. Không tính chỉ số trên phần đọc thử. Ước lượng CPU trước đó trong Mục 9 là khoảng 35 giây cho thống kê, 25 giây cho độ nhạy và 2 phút cho điểm vận hành; mọi tính toán thật ở job này chạy trên Kaggle.

Đầu ra chính:

- `stats/`: 160 ô chính, 120 ô độ nhạy, khoảng hoán đổi, hiệu hai phía, kết quả can thiệp; bootstrap 2.000 lần, seed 2026.
- `operating/`: ngưỡng, APCER/BPCER và độ dịch điểm, từ cùng hash điểm số.
- `swap_cells.csv`: 160 dòng, 14 cột chuẩn.
- `figures/`: hình PDF/PNG, CSV dữ liệu hình và bảng ba đầu đặt cạnh nhau; chỉ trình bày các giá trị đã lưu.
- `input_provenance.json`, `result.json` và các báo cáo thành phần: hash, phiên bản thư viện, thời gian và kiểm tra đầu ra.

Harness yêu cầu đủ 25 artifact và kiểm tra các số dòng, bootstrap, seed, trạng thái kiểm tra điểm. Khi một giai đoạn lỗi, job giữ traceback và ghi `stage=failed`; trạng thái COMPLETE của Kaggle không thay thế các kiểm tra này. Thư mục có đầu ra cũ được giữ nguyên.

Chỉ đưa bảng tổng hợp, hình và bằng chứng chạy vào Git; không commit `scores.csv` theo từng ảnh. Script không viết nội dung nghiên cứu hay chú thích cho bài.
