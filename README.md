# FaceTrace

Phát hiện ảnh khuôn mặt do AI tạo trên bộ AI-Face.

**Bản v2 (bài đầy đủ 16 trang nộp WISTP 2027):** khi detector DINOv3 đóng băng nhận ra ảnh từ một generator chưa gặp, nó nhận ra dấu vết sinh ảnh trên khuôn mặt hay nhận ra kiểu lưu của file? Trong AI-Face, mỗi nguồn ảnh có đúng một định dạng và một kích thước, và một cây quyết định chỉ đọc metadata đã đoán đúng nhãn ở 13/14 generator chưa gặp. Bài đo điều đó bằng phép thử hoán đổi kiểu lưu giữa hai lớp trên cùng ảnh, rồi can thiệp vào liên hệ kích thước–nhãn khi huấn luyện.

Tài liệu cần đọc: `EXPERIMENTAL_DESIGN.md` (thiết kế), `PREREGISTRATION.md` (phần đã khóa), `PLAN.md` (phân công và lịch), `AGENTS.md` (cách chạy trên Kaggle).

**Bản v1 (báo cáo cuối kỳ AIO2026 Module 4):** nghiên cứu khả năng bổ sung giữa đặc trưng toàn ảnh, đặc trưng cục bộ và dấu vết forensic. Tài liệu ở `docs/aiface-*.md` và `paper_draft/`. Phần dưới đây là hướng dẫn của v1.

## Cấu trúc

- `configs/`: cấu hình baseline và thí nghiệm local.
- `notebooks/`: audit dữ liệu, trích xuất feature và các thí nghiệm theo kế hoạch.
- `src/`: module dữ liệu, model, training, evaluation và tiện ích.
- `scripts/`: entry point chạy train/evaluate.
- `outputs/`: nơi lưu checkpoint, feature và kết quả (không commit dữ liệu sinh ra).
- `docs/aiface-pilot-plan.md`: kế hoạch và protocol hiện tại của AI-Face pilot.
- `docs/aiface-phase-e-report.md`: báo cáo kết quả Phase E.

## Bắt đầu

1. Tạo môi trường Python 3.10+ và cài dependencies:

   ```bash
   pip install -r requirements.txt
   ```

2. Cập nhật `data.root` trong config tương ứng để trỏ tới dữ liệu cục bộ. Dataset cần có nhãn real/fake và metadata nguồn/generator để tạo split source-disjoint. Định dạng manifest sẽ được thống nhất sau khi audit dữ liệu.

3. Khảo sát dữ liệu trong `notebooks/00_dataset_audit.ipynb`. Không dùng random split theo ảnh làm đánh giá chính nếu có thể xác định nguồn.

4. Chạy baseline sau khi dataset loader và manifest đã được cấu hình:

   ```bash
   python scripts/train_baseline.py --config configs/baseline.yaml
   ```

   Các script/module hiện là scaffold ban đầu; một số bước cần hoàn thiện sau khi chốt định dạng dữ liệu và checkpoint DINOv3 được phép truy cập.

## Thiết kế thí nghiệm

Các chỉ số chính: AUROC và Balanced Accuracy; Accuracy và F1 là chỉ số bổ sung. Báo cáo kết quả trên nguồn giữ lại khỏi train. Robustness với JPEG, resize, blur và crop là trục đánh giá riêng. Khi so sánh các nhánh, giữ nguyên split, seed và quy trình huấn luyện để quy kết thay đổi cho representation.

Thứ tự ưu tiên:

1. Audit dữ liệu và kiểm tra shortcut (nguồn, cân bằng lớp, resolution, nén, crop).
2. Frozen DINOv3 + global feature + linear/MLP classifier.
3. Global + local patch feature từ cùng backbone.
4. Residual branch độc lập; xem xét kết hợp khi có bằng chứng bổ sung.
5. LoRA/fine-tuning và robustness khi các thí nghiệm chính đã ổn định.

## Lưu ý dữ liệu và tái lập

Không đưa dữ liệu khuôn mặt, checkpoint, feature cache hoặc kết quả lớn vào Git. Ghi lại seed, danh sách nguồn train/validation/test, phiên bản dữ liệu, model ID/checkpoint và cấu hình cho mỗi lần chạy. Không dùng nguồn test để chọn threshold hay tinh chỉnh cấu hình.
