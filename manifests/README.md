# Quy ước manifest

Manifest là bảng liệt kê ảnh dùng trong thí nghiệm, mỗi dòng một ảnh. File chỉ chứa mã ảnh và metadata, không chứa ảnh, nên được commit. Code của cả ba mảng chỉ đọc ảnh qua manifest. Thí nghiệm v2 chỉ dùng `aiface_main.csv` và hai danh sách FFHQ; các manifest khác giữ lại cho kiểm toán và so sánh với v1.

## Các file

| File | Nội dung |
|---|---|
| `aiface_main.csv` | **Bộ dữ liệu chính của bài.** 14 generator, khoảng 2.000 ảnh mỗi generator, chia 6 nhóm (cột `fold_group`). Ảnh thật chỉ lấy từ imdb_wiki, số ảnh thật bằng số ảnh AI trong mỗi nhóm |
| `ffhq_prereg.csv`, `ffhq_dev.csv` | Hai danh sách FFHQ cố định của v2 (1.000 ảnh seed 0, 300 ảnh seed 2), rời nhau, không có cặp gần trùng giữa hai danh sách. Chỉ chứa tên file. Tạo bằng `scripts/data_ffhq_lists.py`. Không bao giờ dùng để huấn luyện |
| `aiface_balanced.csv` | Thiết kế cân bằng định dạng: cùng ảnh AI và cùng 6 nhóm với `aiface_main.csv`, ảnh thật trộn imdb_wiki (JPEG) và FFHQ (PNG). Chỉ dùng cho kiểm toán metadata; thí nghiệm v2 không dùng |
| `aiface_jpeg_only.csv` | Kiểm tra phụ của kiểm toán: 4 generator JPEG với ảnh thật imdb_wiki, mỗi generator một nhóm (4 nhóm). Thí nghiệm v2 không dùng |
| `aiface_pilot_v1.csv` | Gói pilot 32.000 ảnh của báo cáo v1, giữ cách chia cũ (cột `v1_split`). Chỉ dùng để so với v1 |
| `folds.csv` | Với mỗi lượt chia: nhóm nào làm train, val, test (6 nhóm) |

## Các cột

| Cột | Ý nghĩa |
|---|---|
| `image_id` | Mã ảnh duy nhất, dạng `<archive>/<đường dẫn trong archive>`, ví dụ `GANs__AttGAN/9033.png` |
| `package` | Ảnh nằm trong gói nào trên Kaggle: `raw` (archive gốc, nằm ở hai dataset `dinhbaobao/aiface-v2-raw` và `dinhbaobao/aiface-v2-raw-extra`) hoặc `pilot` (dataset `nguyentrann0703/aiface-pilot-32k-single-bin`, chỉ manifest pilot dùng) |
| `path` | Đường dẫn để đọc ảnh trong gói đó. Với `raw`: tên file archive và đường dẫn bên trong, cách nhau bởi `::`. Với `pilot`: đường dẫn bên trong file tar |
| `dataset` | `aiface`, `deepfakeface` hoặc `artifact` |
| `generator` | Tên generator, hoặc nguồn ảnh thật (`imdb_wiki`, `ffhq`). Ba công cụ thương mại (DALL-E 2, IF, Midjourney) gộp thành `commercial_tools` vì mỗi công cụ có dưới 1.000 ảnh |
| `source_generator` | Tên gốc trước khi gộp |
| `family` | `gan`, `diffusion` hoặc `real` |
| `label` | 0 là ảnh thật, 1 là ảnh AI |
| `true_format`, `extension`, `width`, `height`, `file_bytes`, `bytes_per_pixel`, `jpeg_quality`, `jpeg_subsampling`, `has_exif` | Metadata đo từ file gốc (`src/audit/metadata.py`). `true_format` lấy từ byte đầu file, `extension` lấy từ tên file |
| `identity` | Khóa danh tính: `imdb:nm...`, `wiki:<mã ảnh>`, `ffhq:<số>`. Để trống nếu nguồn không có thông tin danh tính |
| `person_cluster` | Chỉ có trong `aiface_main.csv`. Khóa dùng để chia nhóm và để bootstrap. Ảnh thật: khóa người sau khi gộp những người có chung một ảnh gần trùng (pHash ≤ 2 bit). Ảnh AI có `identity`: bằng `identity`. Ảnh AI khác: bằng `image_id`. Thêm bằng `scripts/data_add_person_cluster.py`, script này kiểm tra khóa tái tạo đúng `fold_group` của mọi ảnh thật |
| `fold_group` | Nhóm 1–6. Ảnh AI: theo generator (cả generator chung một nhóm). Ảnh thật: theo danh tính (mọi ảnh của một người chung một nhóm). Không người nào có mặt ở hai nhóm: ảnh thật của người đã có trong ảnh AI bị bỏ (168 ảnh); StableDiffusion1.5 và StableDiffusion_Inpainting dựng từ cùng ảnh wiki nên 131 ảnh Inpainting trùng người với SD1.5 cũng bị bỏ |
| `seen_in_v1_test` | `True` cho STARGAN và StableDiffusion_Inpainting, hai generator nhóm đã xem kết quả test ở v1. Báo cáo tách riêng |
| `design` | Chỉ có trong `aiface_main.csv`: cách lấy ảnh thật (`imdb_wiki_real`; sau này thêm thiết kế cân bằng định dạng khi có FFHQ) |
| `v1_split` | Chỉ có trong `aiface_pilot_v1.csv`: tập train/val/test của v1 |

## Ba thiết kế lấy mẫu

| File | Thiết kế | Ảnh thật | Ghi chú |
|---|---|---|---|
| `aiface_main.csv` | `imdb_wiki_real` | imdb_wiki (JPEG) | Thiết kế chính, 14 generator, 6 nhóm |
| `aiface_balanced.csv` | `format_balanced` | imdb_wiki (JPEG) và FFHQ (PNG) | Trong mỗi nhóm, số ảnh thật JPEG/PNG bằng số ảnh AI JPEG/PNG. Dựng khi có metadata FFHQ |
| `aiface_jpeg_only.csv` | `jpeg_only` | imdb_wiki (JPEG) | Chỉ 4 generator JPEG (STYLEGAN, VQGAN, DCFace, Palette), mỗi generator một nhóm, đánh số lại 1–4. Kiểm tra phụ |

FFHQ không tải từ SharePoint (89,2 GB) mà đọc từ dataset Kaggle `rahulbhalley/ffhq-1024x1024`, là bản FFHQ gốc 1024×1024: cùng 70.000 ảnh, cùng tổng dung lượng 89,2 GiB với thư mục `Real/FFHQ` của AI-Face. Ảnh FFHQ có `package` là `ffhq`, `path` dạng `images1024x1024/52497.png` (đệm 5 chữ số), giữ `image_id` và khóa danh tính theo cách đặt tên của AI-Face (`Real__FFHQ/52497.png`, `ffhq:52497`).

## Cách chia theo nhóm generator

Lượt chia `k` (1–6): nhóm `k` làm test, nhóm `k+1` làm val (nhóm 6 thì val là nhóm 1), bốn nhóm còn lại làm train. Mỗi generator làm test đúng một lần. Ảnh thật đi theo cùng quy tắc nên một người không bao giờ nằm ở hai tập.

```python
import pandas as pd
m = pd.read_csv("manifests/aiface_main.csv")
folds = pd.read_csv("manifests/folds.csv")
role = folds[folds.fold == 1].set_index("fold_group")["role"]
m["split"] = m["fold_group"].map(role)        # train / val / test cho lượt chia 1
```

## Đọc ảnh

```python
from src.audit.packages import PackageReader
reader = PackageReader(
    roots={"raw": "/kaggle/input", "pilot": "/kaggle/input", "ffhq": "/kaggle/input"},  # tìm theo tên trong mọi dataset đã gắn
    cache_dir="/kaggle/tmp/pilot",   # chỉ cho manifest pilot: tar gzip, giải nén tuần tự một lần (khoảng 20 giây)
)
data = reader.read(row.package, row.path)   # bytes gốc của file, chưa giải mã
```

**Đọc nhiều ảnh trên Kaggle: phải đọc theo thứ tự trong archive.** Ổ input của Kaggle đọc ngẫu nhiên rất chậm: đọc theo thứ tự manifest chỉ được khoảng 6 ảnh/giây. Dùng `reader.reading_order(manifest)` để sắp các dòng theo vị trí trong từng file zip, rồi chia việc theo từng archive cho nhiều process (xem `kaggle_jobs/data_read_check/run.py`).

- `manifests/aiface_main.csv`: gắn `dinhbaobao/aiface-v2-raw` và `dinhbaobao/aiface-v2-raw-extra`.
- `manifests/aiface_balanced.csv`: gắn thêm `rahulbhalley/ffhq-1024x1024` (dataset công khai).
- `manifests/aiface_pilot_v1.csv`: gắn `nguyentrann0703/aiface-pilot-32k-single-bin`.

Các dataset đều private; tài khoản chạy kernel phải được chia sẻ quyền đọc.

## Hiện trạng dữ liệu (30/11 chiều)

- Hai dataset `aiface-v2-raw` và `aiface-v2-raw-extra` có 16 nguồn AI và toàn bộ 238.955 ảnh thật imdb_wiki, tải từ link chính thức. Manifest chính chỉ dùng hai dataset này, không dùng gói pilot.
- 14 generator trong manifest chính (ba công cụ thương mại gộp làm một), chia 6 nhóm. Ảnh thật lấy bằng đúng số ảnh AI của từng nhóm (tỷ lệ 1:1 ở mọi tập).
- IMDB-WIKI có ảnh bị gán cho hai người (ảnh chụp chung, trang trùng). Những người có chung một ảnh gần như y hệt (pHash cách nhau tối đa 2 bit) được coi là một khi chia nhóm, để cùng một bức ảnh không nằm ở hai nhóm.
- StableDiffusion1.5 và StableDiffusion_Inpainting của AI-Face là vùng mặt cắt từ ảnh text2img và inpainting của DeepFakeFace (trùng 100% mã wiki, xem `results/audit/deepfakeface/`). Khi test chéo trên DeepFakeFace, hai nguồn này không còn là dữ liệu chưa gặp; chỉ nguồn `insight` là mới.
- Palette và taming_transformer_VQGAN của AI-Face là bản sao file của ArtiFact (đã thu về 200×200 và nén JPEG ngẫu nhiên), xem `results/audit/artifact/`. Hai nguồn này không mang lối tắt định dạng của AI-Face, và không độc lập với ArtiFact.
- Nhóm quyết định không dùng ProGAN (97,8 GB), StyleGAN2 (18,4 GB) và phần video deepfake vì quá nặng. FFHQ lấy từ bản trên Kaggle như trên.

Kết quả theo generator ghi vào `results/<mảng>/<thí nghiệm>/per_generator.csv` với các cột `fold, condition, detector, seed, generator, auroc, bacc, n_real, n_fake` (xem `PLAN.md`).
