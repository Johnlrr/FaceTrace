# Chạy luồng phân tích phát triển

Luồng này kiểm tra giao diện điểm số → thống kê → điểm vận hành → hình và bảng. Chỉ chấm ảnh val của lượt 5 (nhóm 6) và `ffhq_dev.csv`. Script fit bốn đầu của lượt 5 trên đúng bốn nhóm train; không fit lại các lượt khác. Kết quả phát triển không thay thế kết quả chính thức và không dùng để chọn cấu hình.

## Đầu vào và đầu ra

`scripts/stats_dev_scores.py` dùng hai bộ đặc trưng đã trích:

| Bộ đặc trưng | Nguồn đã ghi nhận | File |
|---|---|---|
| Cache chính | `dinhbaobao/facetrace-extract`, phiên bản 1 | `cls.npy`, `fourier.npy`, `index.csv.gz` |
| STARGAN JPEG phát triển | `dinhbaobao/facetrace-extract-dev-trial` | Ba file cùng tên, chỉ chứa `jpeg244` của STARGAN nhóm 6 |

SHA-256 của cả sáu file được ghim theo `results/dev/step_two_checks.json`. Bốn manifest đầu vào được kiểm tra theo các SHA-256 đã đăng ký; bản checkout CRLF trên Windows được đối chiếu thêm sau chuẩn hóa LF. Script từ chối bản JPEG thiếu, trùng, khác biến thể, sai nguồn, khác chiều đặc trưng hoặc có giá trị không hữu hạn trước khi fit. Dòng index được dùng để ánh xạ điểm, không giả định thứ tự ID ảnh.

CSV phát triển thông thường có 99.600 dòng. Bản đầy đủ thêm 8.000 dòng STARGAN JPEG (2.000 ảnh × 4 đầu), thành **107.600 dòng**. Schema vẫn là `image_id,variant,head,fold,logit`. Script giữ nguyên file đầu ra đã tồn tại và không có chế độ chấm chính thức.

Đầu ra gồm `scores.csv`, `fits.csv`, `result.json`. Báo cáo ghi hash đầu vào, mã nguồn, phiên bản thư viện, thời gian chạy, hội tụ và kết quả kiểm tra tính đầy đủ. Không commit CSV điểm theo từng ảnh hoặc cache đặc trưng.

## Chạy trên Kaggle CPU

Job đã chuẩn bị tại `kaggle_jobs/stats_dev/`. Nó dùng CPU, tắt internet, kernel private, gắn hai output trích đặc trưng và dataset code private. Mọi thao tác Kaggle dùng `python -m tools.kaggle`.

Trước lần chạy đầu:

1. Bảo đảm harness đã có tài khoản được chia sẻ quyền đọc các input private; kiểm tra bằng `python -m tools.kaggle accounts list`.
2. Cập nhật dataset private `ntklinhfitus/facetrace-linh-code` từ commit cần chạy, gồm `src`, `scripts`, `configs`, `manifests` và `PREREGISTRATION.md`, theo hướng dẫn đóng gói code trong `AGENTS.md`. Chỉ gói file đã commit; không đưa dữ liệu khuôn mặt vào dataset code. Chờ dataset sẵn sàng.
3. Kiểm tra owner trong cấu hình phù hợp với tài khoản chạy. Job xác minh hash thực tế của hai cache, không chỉ dựa vào tên thư mục. Harness còn ghim phiên bản và manifest của cache chính. Cache JPEG được ghim theo hash của từng file trong script.

Ví dụ PowerShell tại gốc repo:

```powershell
& .\.venv\Scripts\python.exe -m tools.kaggle kernel run --account ntklinhfitus --kind smoke --config kaggle_jobs/stats_dev/kernel.yaml --source kaggle_jobs/stats_dev
```

Job giữ toàn bộ tính toán thật trên Kaggle. Nó chạy thử 20 lượt bootstrap (1% của 2.000), ghi ước lượng thời gian rồi mới tính bảng đầy đủ. Tham số `parameters.replicates` trong YAML dành cho số lượt bootstrap phát triển, mặc định 2.000. Không diễn giải khoảng tin cậy từ một lần smoke ít lượt. Khi source đã commit và smoke đạt, dùng `--kind experiment` để có bản ghi commit và kiểm tra tái lập của harness.

Job xuất bảng ghép **40 dòng × 14 cột**, cùng bảng thống kê, điểm vận hành, hình PDF/PNG và báo cáo nguồn gốc. `result.json` phải có `stage=done`, bốn đầu hội tụ, `score_rows=107600`, `cells=40`, `operating_valid=true`, `test_images_scored=0`, `ffhq_prereg_scored=0`. Nếu có lỗi, job giữ traceback và ghi `stage=failed`; COMPLETE trên Kaggle chưa đủ để kết luận thành công.

## Các bước thành phần

Các lệnh sau minh họa đường dẫn bên trong kernel. Không dùng chúng để fit dữ liệu thật trên máy local khi chưa đo thời gian và đối chiếu quy tắc chạy trong `AGENTS.md`.

```bash
python scripts/stats_dev_scores.py --features /path/main-cache --trial /path/dev-jpeg-cache --out-dir /kaggle/working/scores
python scripts/stats_swap.py --mode dev --scores /kaggle/working/scores/scores.csv --out-dir /kaggle/working/stats --replicates 2000
python scripts/operating_eval.py --mode dev --scores /kaggle/working/scores/scores.csv --out-dir /kaggle/working/operating
python scripts/operating_merge.py --stats /kaggle/working/stats/stats_cells.csv --operating /kaggle/working/operating/operating_cells.csv --out /kaggle/working/swap_cells.csv --report /kaggle/working/merge_report.json
python scripts/stats_render.py --stats-dir /kaggle/working/stats --operating-dir /kaggle/working/operating --out-dir /kaggle/working/figures
```

## Dựng hình và bảng từ kết quả đã lưu

`scripts/stats_render.py` chỉ đọc các bảng tổng hợp. Nó kiểm tra hash và số dòng của mỗi CSV được sử dụng, yêu cầu thống kê và điểm vận hành dùng cùng hash `scores.csv`, cùng chế độ, cùng khóa ghép và số ảnh. Chế độ chính thức còn yêu cầu khóa bước hai hiện có và hai báo cáo đều đã ghi nhận khóa. Đầu Local được giữ riêng, không đưa vào hình/bảng chính này.

| File | Nội dung |
|---|---|
| `figure2_effects.pdf`, `.png`, `.csv` | Khoảng hoán đổi và hiệu AUROC phía ảnh thật của đầu gốc và Fourier; ba khối JPEG/FFHQ, kích thước/FFHQ, kích thước/IMDB-WIKI |
| `figure2_operating.pdf`, `.png` | APCER và BPCER của bốn ô, theo nguồn ảnh giả và đầu |
| `figure2_real_shifts.pdf`, `.png`, `.csv` | Độ dịch logit trung bình phía ảnh thật; CSV giữ cả thông tin đổi quyết định |
| `table2.csv` | Ba đầu gốc, tạo liên hệ, cân bằng đặt cạnh nhau trên bốn ô kích thước; giữ AUROC, khoảng tin cậy, APCER, BPCER, ngưỡng và số ảnh |
| `swap_cells.csv` | Bảng ghép chuẩn 14 cột, 40 dòng phát triển hoặc 160 dòng chính thức |
| `render_report.json` | Chế độ, nhãn, hash báo cáo nguồn và các file xuất |

Khoảng tin cậy của các hiệu được lấy trực tiếp từ bootstrap ghép cặp đã lưu; không trừ hai cận khoảng tin cậy của hai ô. Dòng `fold_group=0` là trung bình các nhóm với trọng số bằng nhau đã được tính trong thống kê, không phải một generator mới. Không gộp khoảng tin cậy giữa các nhóm khi dựng hình.

Hình phát triển có nhãn `DEVELOPMENT ONLY - fold 5`; hình giả lập có nhãn `SYNTHETIC TEST DATA` và không được ghi vào `results/`. Đầu ra cần thư mục trống để giữ bằng chứng các lần chạy trước. Các file hình là tài sản để tác giả xem xét và bố trí; script không viết chú thích hay kết luận nghiên cứu cho bài.

Exporter và renderer đặt file giữ chỗ `.facetrace-output.lock` khi bắt đầu ghi; job đặt `.stats-dev.lock` trước khi xử lý. Giữ các file này cùng đầu ra để ngăn lần chạy đồng thời hoặc chạy lại ghi đè bằng chứng. Job từ chối thư mục có bất kỳ đầu ra cũ nào do nó quản lý, kể cả báo cáo lỗi.

## Kiểm tra local bằng dữ liệu giả lập

```powershell
& .\.venv\Scripts\python.exe -m pytest tests/test_stats_dev_scores.py tests/test_stats_dev_job.py tests/test_stats_render.py -p no:cacheprovider --basetemp "$env:TEMP/facetrace-dev-pipeline-tests" -q
```

Kiểm thử sử dụng ID ảnh tự tạo, đặc trưng nhỏ và dữ liệu tổng hợp. Các đặc trưng không được phép chấm được đặt NaN để phát hiện việc truy cập nhầm. Không cần Kaggle, GPU, ảnh khuôn mặt hoặc token.
