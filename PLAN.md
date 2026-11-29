# Kế hoạch làm việc FaceTrace v2 cho WISTP 2027 (bài ngắn 8 trang)

Thiết kế nghiên cứu nằm trong `PROPOSAL.md`. File này chỉ trả lời ba câu hỏi: ai làm gì, làm theo thứ tự nào, và bàn giao cho nhau lúc nào. Cách dùng GPU Kaggle xem `AGENTS.md`.

## Tóm tắt nhanh

- Ba người làm ba mảng song song, mỗi người một nhánh riêng tách từ `main`:

  | Người | Nhánh | Mảng phụ trách | Phần trong bài |
  |---|---|---|---|
  | **Bảo** | `bao` | Dữ liệu và kiểm toán metadata | Bảng 1, mục kiểm toán, Introduction |
  | **Linh** | `linh` | Gỡ lối tắt và đánh giá lại ba nhánh mô hình | Hình 1, Bảng 2, mục thiết lập và đánh giá |
  | **Nguyên** | `nguyen` | Né tránh, phòng thủ và hai detector công khai | Hình 2, Bảng 3, mục mô hình đe dọa và né tránh |

- Không ai phải chờ ai từ ngày đầu. Linh và Nguyên dựng pipeline trên gói pilot 32.000 ảnh đã có trên Kaggle (`nguyentrann0703/aiface-pilot-32k-single-bin`). Khi Bảo bàn giao dữ liệu đầy đủ thì chỉ cần đổi đường dẫn manifest.
- Các mốc chung:

  | Thời điểm | Mốc |
  |---|---|
  | 21:00 thứ Ba 01/12 | Khóa thiết kế |
  | 23:59 thứ Sáu 04/12 | Dừng thí nghiệm |
  | Tối Chủ nhật 06/12 | Gửi bản nháp cho mentor |
  | 12:00 thứ Tư 09/12 | Nộp bài lên EDAS |

- GPU: Kaggle RTX Pro 6000. Mỗi tài khoản có 30 giờ mỗi tuần. Proposal ước tính cần 15–25 giờ cho cả bài.

## Quy trình làm việc với Git

Mỗi người chỉ làm trên nhánh của mình. Xong mỗi phần việc (không để quá một ngày), đưa vào `main` theo đúng thứ tự:

```bash
# một lần lúc bắt đầu
git checkout main && git pull
git checkout -b bao              # hoặc linh / nguyen
git push -u origin bao

# mỗi khi xong một phần việc
git add <file của mình> && git commit -m "audit: metadata table for AI-Face"
git pull origin main             # kéo main mới nhất về nhánh của mình (merge)
#   có conflict thì sửa, chạy lại test, rồi: git add <file> && git commit
git push                         # đẩy nhánh của mình
git checkout main && git pull && git merge bao && git push   # đưa vào main
git checkout bao                 # quay lại nhánh của mình làm tiếp
```

Để ít conflict nhất, **mỗi người chỉ sửa thư mục của mình**:

| Người | Được sửa | Không sửa |
|---|---|---|
| Bảo | `src/audit/`, `scripts/data_*.py`, `kaggle_jobs/data_*/`, `manifests/`, `results/audit/`, `paper/sections/intro.tex`, `paper/sections/audit.tex` | Code của Linh và Nguyên |
| Linh | `src/deconfound/`, `src/models/`, `src/training/`, `src/evaluation/generator_stats.py`, `scripts/model_*.py`, `kaggle_jobs/model_*/`, `results/models/`, `paper/sections/setup.tex`, `paper/sections/results.tex` | Code của Bảo và Nguyên |
| Nguyên | `src/evasion/`, `src/public_detectors/`, `scripts/evasion_*.py`, `kaggle_jobs/evasion_*/`, `results/evasion/`, `paper/sections/threat.tex`, `paper/sections/evasion.tex` | Code của Bảo và Linh |

- File dùng chung (`requirements.txt`, `paper/main.tex`, `paper/references.bib`, `AGENTS.md`, `PLAN.md`): sửa nhỏ, merge sớm, báo trong nhóm chat trước khi sửa.
- Cần đổi code của người khác thì nhắn người đó sửa, không tự sửa.
- Commit message không ghi AI là đồng tác giả (xem `AGENTS.md`).

## Quy ước dữ liệu chung (chốt trước 12:00 thứ Hai 30/11)

Hai loại file sau là cầu nối giữa ba mảng, nên phải thống nhất định dạng trước. Bảo viết bản đầu, Linh và Nguyên xem lại.

**Manifest ảnh**, mỗi dòng một ảnh, lưu trong `manifests/<tên thiết kế>.csv`. File chỉ chứa mã ảnh, không chứa ảnh, nên được commit.

| Cột | Ý nghĩa |
|---|---|
| `image_id` | Mã ảnh duy nhất |
| `path` | Đường dẫn tương đối bên trong dataset Kaggle |
| `dataset` | `aiface`, `deepfakeface` hoặc `artifact` |
| `generator` | Tên generator, hoặc nguồn ảnh thật (`imdb_wiki`, `ffhq`) |
| `family` | `gan`, `diffusion` hoặc `real` |
| `label` | 0 là ảnh thật, 1 là ảnh AI |
| `format`, `width`, `height`, `file_bytes` | Metadata đo từ file gốc |
| `identity` | Khóa danh tính (mã nm hoặc mã wiki), để trống nếu không có |
| `fold_group` | Nhóm generator (1–6) dùng cho cách chia theo nhóm |

**Kết quả theo generator**, lưu trong `results/<mảng>/<thí nghiệm>/per_generator.csv`: `fold, condition, detector, seed, generator, auroc, bacc, n_real, n_fake`. File dự đoán theo ảnh (`predictions.csv`: `image_id, fold, condition, detector, seed, score`) nằm trong output Kaggle, không commit.

Script sinh bảng và hình của bài chỉ đọc các file `per_generator.csv` này.

## Việc của từng người

### Bảo: dữ liệu và kiểm toán metadata

Phần lớn là việc CPU. Việc nào dài hơn 10 phút thì chạy trên Kaggle CPU.

| Khi nào | Việc | Bàn giao |
|---|---|---|
| CN 29/11 tối | Viết kernel Kaggle có internet tải AI-Face từ link chính thức. Tận dụng `scripts/create_aiface_subset.py`, vốn đọc thẳng zip lồng nhau, để chỉ giải nén ảnh được lấy mẫu (giới hạn 20 GB ở `/kaggle/working`). Gắn ArtiFact trực tiếp làm `dataset_sources` vì nó đã có sẵn trên Kaggle. Tải DeepFakeFace từ Hugging Face | Dữ liệu đang tải |
| T2 30/11 sáng | Chạy lệnh kiểm kê ở Phụ lục B của proposal. Chốt cấp độ phạm vi (đầy đủ, trung bình hay tối thiểu) theo mục 5 | Báo nhóm cấp độ phạm vi |
| T2 30/11 | Viết quy ước manifest. Xuất manifest của pilot 32.000 ảnh theo quy ước mới | **12:00: manifest pilot** cho Linh và Nguyên |
| T2 30/11 | Kiểm toán metadata: AI-Face toàn kho từ annotation, AI-Face theo file, DeepFakeFace, ArtiFact. Tận dụng `src/evaluation/shortcut.py` | Bảng metadata theo nguồn |
| T2–T3 | Bốn baseline chỉ dùng metadata (đuôi file, dung lượng, cây hai tầng trên kích thước, cây ba tầng trên toàn bộ metadata), báo cáo theo từng generator. Kiểm chứng nghịch lý dung lượng file (AttGAN gần 1.0, Palette khoảng 0.08) | `results/audit/` |
| T3 01/12 | Lấy mẫu khoảng 2.000 ảnh mỗi generator. Tách danh tính theo mã nm. Chia 6 nhóm generator. Dựng thiết kế cân bằng (imdb_wiki JPG trộn FFHQ PNG) nếu có FFHQ. Loại ảnh trùng giữa các dataset bằng perceptual hash | **12:00: manifest đầy đủ** cho Linh và Nguyên |
| T3 01/12 | Thí nghiệm "cùng kho ảnh, hai cách lấy mẫu": chạy bốn baseline trên thiết kế chỉ imdb_wiki và trên thiết kế cân bằng | Kết quả cho Bảng 1 |
| T3 01/12 tối | Viết file đăng ký trước: năm phép so sánh chính (mục 6.6 của proposal), commit vào `main` | **21:00: khóa thiết kế** |
| T4–T5 | Test chéo trên DeepFakeFace (InsightFace) bằng mô hình của Linh. Script sinh Bảng 1. Viết bản nháp Introduction và mục kiểm toán | Bảng 1, hai mục bài |

### Linh: gỡ lối tắt và đánh giá lại ba nhánh

Phần lớn là việc GPU trên Kaggle RTX Pro 6000. Việc đầu tiên là chuẩn bị input offline theo `AGENTS.md`: code repo và trọng số DINOv3 dưới dạng dataset Kaggle private.

| Khi nào | Việc | Bàn giao |
|---|---|---|
| CN 29/11 tối | Upload trọng số DINOv3 (`facebook/dinov3-vitb16-pretrain-lvd1689m`) và code repo thành dataset private. Chạy thử một kernel RTX trích đặc trưng trên pilot | Đường chạy RTX hoạt động |
| T2 30/11 | Viết module cho năm cách chuẩn bị dữ liệu: dữ liệu gốc, chỉ đồng bộ kích thước, chỉ nén lại JPEG, chuẩn hóa đầy đủ, chuẩn hóa cộng tăng cường | `src/deconfound/` |
| T2–T3 | Ba phép thử rò rỉ (lịch sử nén, lịch sử resize, dung lượng file) trên train và val, để chọn kích thước (192, 160, 128) và chất lượng nén (95, 90, 85) | **T3 01/12 12:00: kích thước và chất lượng đã chọn**, báo Nguyên |
| T3 01/12 | Cách chia theo nhóm generator (mỗi generator làm test đúng một lần). Code thống kê cấp generator: bootstrap theo generator, ghép cặp, hiệu chỉnh Holm. Tận dụng `src/evaluation/aiface_phase_e.py` và `aiface_phase_f.py` | `src/evaluation/generator_stats.py` |
| T3–T4 | Trích đặc trưng Global, Local, Forensic trên manifest đầy đủ, cho mọi cách chuẩn bị dữ liệu và cho thiết kế cân bằng | Đặc trưng trên Kaggle |
| T4 02/12 | Huấn luyện 7 tổ hợp nhánh (có Global + Forensic) × 6 lượt chia × 3 seed. Chạy kịch bản kênh truyền bằng bộ biến đổi của Nguyên | `results/models/` |
| T4 02/12 tối | Bàn giao bốn detector cho phần né tránh: detector v1, chuẩn hóa, chuẩn hóa cộng tăng cường, và bản có ngưỡng chốt lại | **20:00: bốn detector** cho Nguyên |
| T5–T6 | Tính phép so sánh chính số 2 và 3. Script sinh Hình 1 và Bảng 2. Viết bản nháp mục thiết lập và mục đánh giá | Hình 1, Bảng 2 |

### Nguyên: né tránh, phòng thủ và hai detector công khai

Hai việc đầu không phụ thuộc ai nên bắt đầu ngay.

| Khi nào | Việc | Bàn giao |
|---|---|---|
| CN 29/11 tối | Upload checkpoint CNNDetection và UnivFD (cùng CLIP mà UnivFD cần) thành dataset private. Chạy thử hai detector trên pilot bằng kernel RTX | Hai detector chạy được offline |
| T2 30/11 | Viết bộ 10 biến đổi: JPEG 90, 70, 50; thu nhỏ rồi phóng lại 0.5, 0.25; làm mờ 1.0, 2.0; cắt giữa 80%; mô phỏng mạng xã hội; ngụy trang định dạng. Tận dụng `corrupt_image` trong `src/evaluation/aiface_phase_f.py` | **12:00 T3 01/12: `src/evasion/transforms.py`** cho Linh |
| T2–T3 | Hiệu chỉnh ngưỡng ArcFace từ các cặp ảnh cùng mã nm (bắt được ít nhất 95% cặp cùng người). Viết kiểm tra giữ danh tính cho từng ảnh đã biến đổi | `src/evasion/identity.py` |
| T3 01/12 | Code tính tỷ lệ né tránh tại ngưỡng 5% và 1% ảnh thật bị báo nhầm, và mức tăng báo động nhầm trong kịch bản kênh truyền | `src/evasion/metrics.py` |
| T4 02/12 | Chạy hai detector công khai trên manifest đầy đủ, với dữ liệu gốc và với ngụy trang định dạng. Chốt ngưỡng của chúng trên tập val của nhóm | Kết quả phép so sánh số 4 |
| T4 tối – T5 | Với bốn detector của Linh: kịch bản tấn công với điều kiện giữ danh tính, ba kiểu kẻ tấn công (thông thường, dùng mô hình thay thế, trường hợp xấu nhất) | `results/evasion/` |
| T5–T6 | Tính phép so sánh chính số 4 và 5. Script sinh Hình 2 và Bảng 3. Viết bản nháp mục mô hình đe dọa và mục né tránh | Hình 2, Bảng 3 |

## Các điểm bàn giao

Đây là những chỗ một người cần kết quả của người khác. Trễ mốc thì báo nhóm ngay. Người nhận tiếp tục làm trên pilot cho đến khi nhận được.

| Mốc | Từ | Đến | Nội dung | Nếu trễ |
|---|---|---|---|---|
| 12:00 T2 30/11 | Bảo | Linh, Nguyên | Quy ước manifest và manifest pilot | Dùng manifest cũ của pilot |
| 12:00 T3 01/12 | Bảo | Linh, Nguyên | Manifest đầy đủ và các lượt chia | Chạy cấp độ tối thiểu: 8 generator của pilot |
| 12:00 T3 01/12 | Linh | Nguyên | Kích thước và chất lượng nén đã chọn | Nguyên dùng 160 px và chất lượng 90 |
| 12:00 T3 01/12 | Nguyên | Linh | Bộ biến đổi | Linh chỉ chạy kịch bản kênh truyền sau khi nhận |
| 20:00 T4 02/12 | Linh | Nguyên | Bốn detector và dự đoán trên val | Nguyên chạy trước trên detector v1 |
| 23:59 T6 04/12 | Cả ba | Cả nhóm | Mọi `per_generator.csv` đã ở trên `main` | Phần nào thiếu thì ghi vào giới hạn |

## Viết bài (thứ Bảy 05/12 – thứ Tư 09/12)

| Ngày | Bảo | Linh | Nguyên |
|---|---|---|---|
| T7 05/12 | Introduction, mục kiểm toán; ghép `paper/main.tex` | Thiết lập, đánh giá lại | Mô hình đe dọa và nghiên cứu liên quan, né tránh |
| CN 06/12 | Thảo luận, giới hạn, kết luận; gửi mentor tối | Đọc chéo bài của Nguyên | Đọc chéo bài của Bảo |
| T2 07/12 | Sửa theo góp ý mentor | Đưa mọi con số vào macro sinh từ `per_generator.csv` | Đọc chéo bài của Linh |
| T3 08/12 | Kiểm tra ẩn danh, đúng 8 trang, phần bảo vệ dữ liệu, khai báo dùng AI | Rà lại số liệu trong bài | Rà lại tài liệu tham khảo |
| T4 09/12 | **Nộp lên EDAS trước 12:00** | | |

Tác giả tự viết bài và tự kiểm tra từng trích dẫn. Theo CFP của WISTP, AI chỉ được dùng để sửa ngôn ngữ và hỗ trợ code (xem mục 12 của proposal).

## Việc chuẩn bị chung (tối 29/11)

- Mỗi người thêm token Kaggle của mình: `.venv/bin/python -m tools.kaggle accounts add <user> --token-file <file>`.
- Trên web Kaggle, tham gia competition `generalist-gaming-agent` và chấp nhận luật. Thiếu bước này thì không dùng được RTX Pro 6000.
- Dataset Kaggle để private, chia sẻ cho tài khoản của hai người còn lại.
- Đọc `AGENTS.md` mục "Chuẩn bị input offline", và chạy thử `kaggle_jobs/rtx_probe/` trên tài khoản của mình.
