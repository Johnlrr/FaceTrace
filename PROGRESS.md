# Tiến độ phần dữ liệu và kiểm toán (Bảo)

## Cập nhật thứ Sáu 04/12/2026: đổi hướng bài

**Hướng mới.** Bài hỏi: khi detector DINOv3 đóng băng nhận ra ảnh từ một generator chưa gặp, nó nhận ra khuôn mặt hay nhận ra kiểu lưu của file? Thiết kế đầy đủ ở `EXPERIMENTAL_DESIGN.md` (đọc mục 6–8), phần khóa ở `PREREGISTRATION.md`, phân công và lịch mới ở `PLAN.md`. Bảo chịu trách nhiệm và đã chốt các giá trị ngày 04/12; Linh và mentor đọc lại sau, mọi thay đổi sau khóa ghi vào bảng cuối `PREREGISTRATION.md`.

Tóm tắt thí nghiệm:
- **Phép thử hoán đổi:** bốn nguồn ảnh giả vốn là PNG 244 px (commercial_tools, stylegan3, StableDiffusion1.5, StableDiffusion_Inpainting), mỗi nguồn chấm bằng detector của lượt mà nó là test. Ảnh thật chính là 1.000 ảnh FFHQ. Hai yếu tố, mỗi yếu tố bốn ô: PNG hay JPEG 95 ở 244 px; 244 hay 112 px. Đo AUROC khi đổi lớp nào nhận kiểu lưu nào.
- **Can thiệp khi huấn luyện:** hai đầu học trên cùng ảnh (bản 244 và bản 112), chỉ khác trọng số: một đầu tạo liên hệ "ảnh nhỏ là ảnh giả" (0,9/0,1), một đầu cân bằng (0,5/0,5).
- Khoảng 122.000 lượt ảnh qua DINOv3, 24 lần fit. Không còn tăng cường ngẫu nhiên, nhiều seed, CLIP-L hay phép chiếu.

**Đã xong hôm nay:**
- Cột `person_cluster` trong `manifests/aiface_main.csv`: khóa người sau khi gộp ảnh gần trùng, tái tạo đúng `fold_group` của cả 23.678 ảnh thật. **Bootstrap theo cột này, không theo `identity`.** Các cột khác không đổi.
- `manifests/ffhq_prereg.csv` (1.000 ảnh) và `manifests/ffhq_dev.csv` (300 ảnh). Chỉ được thử pipeline trên `ffhq_dev.csv`.
- Đọc lại bài liên quan: Grommelt có can thiệp kích thước, BIAS-ID đã có bảng hai lớp cho JPEG, "Real Images, Fake Verdicts" không trùng thiết kế. Phần nhận đóng góp đã thu hẹp (mục 1.4 và 5 của tài liệu thiết kế).

**Những gì trong bản 30/11 dưới đây không còn dùng:**
- `aiface_balanced.csv` và `aiface_jpeg_only.csv` không dùng cho thí nghiệm v2 (vẫn dùng cho kiểm toán).
- Đoạn "File đăng ký trước" (năm phép so sánh) đã bị thay.
- Mục "Riêng cho Linh" về chuẩn hóa và chọn kích thước, chất lượng nén; mục "Riêng cho Nguyên" về ngụy trang định dạng, ArcFace và detector công khai.
- Bảng "Việc còn lại" ở cuối; việc mới ở `PLAN.md`.
- File kết quả `per_generator.csv`: thay bằng `scores.csv` và `results/swap/swap_cells.csv` (`PLAN.md`).

**Vẫn đúng:** dữ liệu trên Kaggle, cách đọc ảnh theo `reading_order`, quy ước cột manifest, các con số kiểm toán.

**Gửi Linh và Nguyên:** kéo `main` mới nhất, đọc `PLAN.md` (phần việc của mình và các mốc 04–06/12). Trước khi khóa bước hai (trưa 05/12), không tính điểm detector trên test, val của lượt 1–4 và 6, hay `ffhq_prereg.csv`.

---

## Bản ngày thứ Hai 30/11/2026

Mọi thứ dưới đây đã nằm trên `main` từ 30/11. Phần 1 tóm tắt những gì đã xong. Phần 2 là lời nhắn cho Linh và Nguyên: dùng dữ liệu thế nào, cần chú ý gì. Xem phần cập nhật 04/12 ở trên để biết những gì không còn dùng.

---

## 1. Đã làm được gì

### Dữ liệu trên Kaggle

| Dataset | Nội dung | Quyền |
|---|---|---|
| `dinhbaobao/aiface-v2-raw` | 9 archive AI-Face (DCFace, Palette, SD1.5, SD Inpainting, latent_diffusion, công cụ thương mại, AttGAN, MMD_GAN, MSG_STYLE_GAN) và 2 file annotation | Private |
| `dinhbaobao/aiface-v2-raw-extra` | STARGAN, STGAN, STYLEGAN, stylegan3, VQGAN và toàn bộ 238.955 ảnh thật imdb_wiki | Private |
| `rahulbhalley/ffhq-1024x1024` | Bản FFHQ gốc, dùng thay cho thư mục `Real/FFHQ` 89 GB của AI-Face (cùng 70.000 ảnh, cùng tổng dung lượng) | Công khai |
| `dinhbaobao/facetrace-code` | Code và manifest đã commit, cho kernel chạy offline | Private |

Archive được giữ nguyên dạng zip (đổi đuôi thành `.zip.bin` để Kaggle không tự giải nén). Code đọc thẳng ảnh bên trong zip.

Nhóm đã quyết định bỏ ProGAN (97,8 GB), StyleGAN2 (18,4 GB) và phần video deepfake vì quá nặng. Bài dùng **14 generator** (ba công cụ thương mại gộp làm một) và **hai nguồn ảnh thật** (imdb_wiki, FFHQ). Như vậy bài ở giữa cấp Đầy đủ và cấp Trung bình theo mục 5 của proposal.

### Ba manifest

| File | Thiết kế | Số ảnh | Dùng cho |
|---|---|---|---|
| `manifests/aiface_main.csv` | Ảnh thật chỉ lấy từ imdb_wiki | 47.356 | **Mọi thí nghiệm chính** |
| `manifests/aiface_balanced.csv` | Cân bằng định dạng: ảnh thật trộn imdb_wiki (JPEG) và FFHQ (PNG) | 47.356 | Cách gỡ lối tắt thứ hai (Hình 1) |
| `manifests/aiface_jpeg_only.csv` | Chỉ 4 generator JPEG | 16.000 | Kiểm tra phụ |

Cả ba file đều đã được đọc và giải mã đủ trên Kaggle: 0 lỗi đọc, metadata khớp 100% (`runs/experiments/exp_0005`, `exp_0006`).

Sáu nhóm generator trong manifest chính và thiết kế cân bằng:

| Nhóm | Generator |
|---|---|
| 1 | STYLEGAN, STGAN, công cụ thương mại |
| 2 | latent_diffusion, stylegan3, VQGAN |
| 3 | AttGAN, StableDiffusion1.5 |
| 4 | MMD_GAN, StableDiffusion_Inpainting |
| 5 | DCFace, MSG_STYLE_GAN |
| 6 | Palette, STARGAN |

Lượt chia `k`: nhóm `k` làm test, nhóm `k+1` làm val (nhóm 6 thì val là nhóm 1), bốn nhóm còn lại làm train (`manifests/folds.csv`).

Đã kiểm tra:
- Mỗi nhóm có số ảnh thật bằng số ảnh AI, nên mọi tập của mọi lượt chia đều theo tỷ lệ 1:1.
- Không người nào nằm ở hai nhóm. Hai lỗi rò rỉ đã sửa:
  - StableDiffusion1.5 và StableDiffusion_Inpainting dùng chung ảnh gốc của 131 người, nên đã bỏ 131 ảnh Inpainting của những người đó.
  - IMDB-WIKI có ảnh bị gán cho hai người (ảnh chụp chung, trang trùng). Những người có chung một ảnh được tính là một người khi chia nhóm.
- Kiểm tra trùng bằng perceptual hash (ngưỡng 2 bit): không có cặp ảnh trùng nào nằm ở hai nhóm khác nhau.

### Kiểm toán metadata (`results/audit/`)

Mỗi nguồn ảnh trong AI-Face có đúng **một định dạng và một kích thước** (936.267 file đã đọc, xem `aiface_metadata_by_source.csv`):

| Nguồn | Định dạng và kích thước |
|---|---|
| Ảnh thật imdb_wiki | JPEG 244×244, chất lượng 95, 4:2:0 |
| Ảnh thật FFHQ | PNG 1024×1024 |
| STYLEGAN | JPEG 1024×1024, chất lượng 98, 4:4:4 |
| DCFace | JPEG 112×112, chất lượng 95 |
| Palette, VQGAN | JPEG 200×200, chất lượng ngẫu nhiên |
| SD1.5, SD Inpainting, công cụ thương mại, stylegan3 | PNG 244×244 |
| latent_diffusion, AttGAN, STARGAN | PNG 256×256 |
| MMD_GAN, MSG_STYLE_GAN, STGAN | PNG 160×160, không nén |

Bốn baseline chỉ dùng metadata, AUROC trung vị trên các generator test (`table1_metadata_baselines.csv`):

| Thiết lập | Đuôi file | Dung lượng | Cây kích thước | Cây toàn bộ metadata |
|---|---|---|---|---|
| AI-Face, ảnh thật imdb_wiki | 1,0 | 1,0 | 1,0 | 1,0 |
| AI-Face, cân bằng định dạng | 0,5 | 0,81 | 1,0 | 1,0 |
| AI-Face, chỉ JPEG | 0,5 | 0,06 | 1,0 | 1,0 |
| DeepFakeFace | 0,5 | 0,71 | 1,0 | 1,0 |
| ArtiFact (đối chứng âm) | 0,5 | 0,48 | 0,5 | 0,46 |

- Tái lập v1 ra đúng số cũ, kể cả nghịch lý dung lượng: AttGAN gần 1,0, Palette khoảng 0,08 (`metadata_baselines_pilot_v1.csv`).
- Cân bằng định dạng gỡ hẳn lối tắt định dạng, nhưng **lối tắt kích thước vẫn còn**. Proposal kỳ vọng thiết kế cân bằng về gần 0,5, nhưng điều đó chỉ đúng với định dạng.

### Các dataset dùng lại ảnh của nhau (đã xác nhận)

- **StableDiffusion1.5 và StableDiffusion_Inpainting của AI-Face** là vùng mặt cắt từ ảnh của DeepFakeFace: trùng 100% mã wiki, đã so bằng mắt (`results/audit/deepfakeface/`).
- **Palette và VQGAN của AI-Face** là bản sao file của ArtiFact: 4.000/4.000 ảnh trùng, cùng dung lượng và cùng chất lượng JPEG (`results/audit/artifact/`).

### File đăng ký trước

`PREREGISTRATION.md` là **bản nháp**, định nghĩa cách đo năm phép so sánh chính theo mục 6.6 của proposal. Mục "Cần nhóm quyết định trước khi khóa" liệt kê các chi tiết proposal không ghi; tôi đã điền giá trị đề xuất.

---

## 2. Gửi Linh và Nguyên

### Việc cần làm trước tiên

1. **Đổi remote rồi kéo `main` mới nhất về nhánh của mình.** GitHub đã chuyển repo sang địa chỉ mới:
   `git remote set-url origin https://github.com/Johnlrr/FaceTrace.git && git pull origin main`.
2. **Đọc `manifests/README.md`**: ý nghĩa từng cột, ba thiết kế, cách chia nhóm, cách đọc ảnh.
3. **Quyền đọc dataset trên Kaggle:** các dataset `dinhbaobao/*` là private và đã được chia sẻ cho tài khoản Kaggle của hai bạn. Nếu kernel vẫn báo không tìm thấy dataset, nhắn Bảo. FFHQ là dataset công khai, gắn trực tiếp được.
4. **Duyệt `PREREGISTRATION.md` trước 21:00 thứ Ba 01/12.** Linh điền kích thước và chất lượng nén đã chọn, Nguyên điền ngưỡng ArcFace. Ai thấy giá trị đề xuất nào chưa ổn thì nói trong nhóm trước giờ khóa.

### Cách đọc ảnh trong kernel

Gắn các dataset sau vào `dataset_sources` trong `kernel.yaml`:

| Manifest | Dataset cần gắn |
|---|---|
| `aiface_main.csv`, `aiface_jpeg_only.csv` | `dinhbaobao/aiface-v2-raw`, `dinhbaobao/aiface-v2-raw-extra`, `dinhbaobao/facetrace-code` |
| `aiface_balanced.csv` | Như trên, thêm `rahulbhalley/ffhq-1024x1024` |

```python
from src.audit.packages import PackageReader

reader = PackageReader({"raw": "/kaggle/input", "ffhq": "/kaggle/input"})
ordered = reader.reading_order(manifest)        # sắp theo vị trí trong từng file zip
data = reader.read(row.package, row.path)       # bytes gốc của file
```

- **Phải đọc theo `reading_order`.** Ổ input của Kaggle đọc ngẫu nhiên rất chậm. Đọc theo thứ tự manifest chỉ được khoảng 6 ảnh/giây và kernel bị dừng vì quá giờ. Đọc theo thứ tự trong zip, chia mỗi archive cho một process, được khoảng 42 ảnh/giây trên 4 CPU.
- Mẫu có sẵn: `kaggle_jobs/data_read_check/run.py`. Chép phần chia việc theo `archive_file` sang job trích đặc trưng.
- Mỗi process mở một `PackageReader` riêng. Không chia sẻ một reader giữa các process.
- Ảnh FFHQ và STYLEGAN là 1024×1024, nặng hơn hẳn các nguồn khác. Thiết kế cân bằng có 15.678 ảnh FFHQ (khoảng 20 GB khi đọc). Ước lượng thời gian trước khi chạy.

### Quy ước manifest khác một chút so với `PLAN.md`

- Cột định dạng tên là `true_format` (đọc từ byte đầu file), không phải `format`. Đuôi file nằm ở cột `extension`.
- Có thêm cột `package` (`raw`, `ffhq` hoặc `pilot`) để biết đọc ảnh ở đâu, và cột `design` cho biết ảnh thuộc thiết kế nào.
- Cột `seen_in_v1_test` đánh dấu STARGAN và StableDiffusion_Inpainting, hai generator nhóm đã xem kết quả test ở v1. Bài báo cáo thêm một lần bỏ hai generator này (phân tích độ nhạy).
- Kết quả vẫn ghi theo `PLAN.md`: `results/<mảng>/<thí nghiệm>/per_generator.csv` với các cột `fold, condition, detector, seed, generator, auroc, bacc, n_real, n_fake`.

### Riêng cho Linh

- **Kích thước ảnh rất khác nhau giữa các nguồn:** từ 112 (DCFace) đến 1024 (STYLEGAN, FFHQ). Chuẩn hóa bằng cách đồng bộ kích thước là bắt buộc. Phép thử rò rỉ nên kiểm tra cả lịch sử resize, không chỉ lịch sử nén.
- **Thiết kế cân bằng không gỡ được lối tắt kích thước** (cây kích thước vẫn đạt 1,0). Khi so sánh hai cách gỡ lối tắt trong Hình 1, cần lưu ý: cách cân bằng chỉ gỡ định dạng, cách chuẩn hóa gỡ cả hai.
- Khi chọn kích thước và chất lượng nén, chỉ dùng train và val, không dùng test.
- Thống kê theo generator: 14 generator, mỗi generator làm test đúng một lần qua 6 lượt chia.
- Test chéo trên DeepFakeFace: **chỉ nguồn `insight` là thật sự chưa gặp**, vì text2img và inpainting chính là nguồn của SD1.5 và SD Inpainting trong AI-Face. 1.703 ảnh thật imdb_wiki trong manifest chính cũng trùng người với DeepFakeFace. Khi có mô hình, Bảo sẽ dựng tập test chéo đã loại trùng.

### Riêng cho Nguyên

- **Ngụy trang định dạng:** mọi ảnh thật imdb_wiki đều là JPEG chất lượng 95, lấy mẫu màu 4:2:0. Lưu ảnh AI thành JPEG ở kích thước gốc với đúng thông số đó (đã ghi trong `PREREGISTRATION.md`).
- **Hiệu chỉnh ArcFace từ các cặp cùng mã nm:** IMDB-WIKI có nhãn nhiễu. Một ảnh chụp chung có thể gắn với nhiều mã nm, và cùng một bức ảnh có thể xuất hiện dưới hai mã. Nên bỏ các cặp là cùng một ảnh (pHash trong `outputs/audit/aiface_real_phash.csv.gz`, Bảo gửi nếu cần) và cân nhắc lọc mặt không khớp trước khi chốt ngưỡng.
- **Detector công khai:** Palette và VQGAN là ảnh của ArtiFact, StableDiffusion1.5 và Inpainting là ảnh của DeepFakeFace. Nếu CNNDetection hoặc UnivFD từng được huấn luyện hay đánh giá trên các dataset đó, ghi chú lại khi báo kết quả theo generator.
- Chốt ngưỡng của hai detector công khai trên tập val của từng lượt chia, như mô hình của nhóm.

### Những điều không đổi

- Manifest được coi là cố định từ bây giờ. Nếu phải sửa (ví dụ phát hiện lỗi), Bảo sẽ báo nhóm trước và ghi lý do vào commit.
- Không dùng test để chọn ngưỡng, checkpoint hay cấu hình.
- Commit không có dòng ghi công AI. Dataset và kernel trên Kaggle luôn để private.

---

## 3. Việc còn lại

| Việc | Ai | Hạn |
|---|---|---|
| Duyệt và khóa `PREREGISTRATION.md` | Cả nhóm | 21:00 thứ Ba 01/12 |
| Test chéo trên DeepFakeFace (cần mô hình của Linh) | Bảo | Thứ Tư đến thứ Năm |
| Introduction và mục kiểm toán | Bảo | Thứ Bảy 05/12 |
| Đổi remote về `https://github.com/Johnlrr/FaceTrace.git` | Linh, Nguyên (Bảo đã đổi) | Trước lần pull tới |

Bằng chứng cho mọi con số ở trên: `results/audit/` và các bản ghi chạy Kaggle `runs/experiments/exp_0001` đến `exp_0006`.
