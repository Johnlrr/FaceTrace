# Quy ước manifest

Manifest là bảng liệt kê ảnh dùng trong thí nghiệm, mỗi dòng một ảnh. File chỉ chứa mã ảnh và metadata, không chứa ảnh, nên được commit. Code của cả ba mảng (dữ liệu, mô hình, né tránh) chỉ đọc ảnh qua manifest.

## Các file

| File | Nội dung |
|---|---|
| `aiface_pilot_v1.csv` | Gói pilot 32.000 ảnh của báo cáo v1, giữ nguyên cách chia cũ (cột `split`). Dùng để so sánh với v1 và để dựng pipeline trước khi có dữ liệu đầy đủ |
| `aiface_main.csv` | Bộ dữ liệu chính của bài: mọi generator lấy được, khoảng 2.000 ảnh mỗi generator, chia theo nhóm generator (cột `fold_group`) |
| `folds.csv` | Với mỗi lượt chia: nhóm nào làm train, val, test |

## Các cột

| Cột | Ý nghĩa |
|---|---|
| `image_id` | Mã ảnh duy nhất, dạng `<archive>/<đường dẫn trong archive>`, ví dụ `GANs__AttGAN/9033.png` |
| `package` | Ảnh nằm trong gói nào trên Kaggle: `raw` (dataset `dinhbaobao/aiface-v2-raw`) hoặc `pilot` (dataset `nguyentrann0703/aiface-pilot-32k-single-bin`) |
| `path` | Đường dẫn để đọc ảnh trong gói đó. Với `raw`: tên file archive và đường dẫn bên trong, cách nhau bởi `::`. Với `pilot`: đường dẫn bên trong file tar |
| `dataset` | `aiface`, `deepfakeface` hoặc `artifact` |
| `generator` | Tên generator, hoặc nguồn ảnh thật (`imdb_wiki`, `ffhq`). Ba công cụ thương mại (DALL-E 2, IF, Midjourney) gộp thành `commercial_tools` vì mỗi công cụ có dưới 1.000 ảnh |
| `source_generator` | Tên gốc trước khi gộp |
| `family` | `gan`, `diffusion` hoặc `real` |
| `label` | 0 là ảnh thật, 1 là ảnh AI |
| `true_format`, `extension`, `width`, `height`, `file_bytes`, `bytes_per_pixel`, `jpeg_quality`, `jpeg_subsampling`, `has_exif` | Metadata đo từ file gốc (`src/audit/metadata.py`). `true_format` lấy từ byte đầu file, `extension` lấy từ tên file |
| `identity` | Khóa danh tính: `imdb:nm...`, `wiki:<mã ảnh>`, `ffhq:<số>`. Để trống nếu nguồn không có thông tin danh tính |
| `fold_group` | Nhóm 1–6. Ảnh AI: theo generator (cả generator chung một nhóm). Ảnh thật: theo danh tính (mọi ảnh của một người chung một nhóm). Không người nào có mặt ở hai nhóm: ảnh thật của người đã có trong ảnh AI bị bỏ (168 ảnh); StableDiffusion1.5 và StableDiffusion_Inpainting dựng từ cùng ảnh wiki nên 131 ảnh Inpainting trùng người với SD1.5 cũng bị bỏ |
| `seen_in_v1_test` | `True` cho STARGAN và StableDiffusion_Inpainting, hai generator nhóm đã xem kết quả test ở v1. Báo cáo tách riêng |
| `design` | Chỉ có trong `aiface_main.csv`: cách lấy ảnh thật (`imdb_wiki_real`; sau này thêm thiết kế cân bằng định dạng khi có FFHQ) |
| `v1_split` | Chỉ có trong `aiface_pilot_v1.csv`: tập train/val/test của v1 |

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
    roots={"raw": "/kaggle/input/aiface-v2-raw", "pilot": "/kaggle/input/aiface-pilot-32k-single-bin"},
    cache_dir="/kaggle/tmp/pilot",   # gói pilot là tar gzip: giải nén tuần tự một lần (khoảng 20 giây) rồi đọc từ đĩa
)
data = reader.read(row.package, row.path)   # bytes gốc của file, chưa giải mã
```

Kernel cần gắn cả hai dataset `dinhbaobao/aiface-v2-raw` và `nguyentrann0703/aiface-pilot-32k-single-bin`. Hai dataset đều private; tài khoản chạy kernel phải được chia sẻ quyền đọc.

## Hiện trạng dữ liệu (30/11)

- Dataset `aiface-v2-raw` có 11 nguồn tải được từ link chính thức: DCFace, Palette, StableDiffusion1.5, StableDiffusion_Inpainting, latent_diffusion, ba công cụ thương mại, AttGAN, MMD_GAN, MSG_STYLE_GAN.
- Gói pilot bổ sung STARGAN, stylegan3, VQGAN (2.000 ảnh mỗi nguồn) và 16.000 ảnh thật imdb_wiki.
- StableDiffusion1.5 và StableDiffusion_Inpainting của AI-Face là vùng mặt cắt từ ảnh text2img và inpainting của DeepFakeFace (trùng 100% mã wiki, xem `results/audit/deepfakeface/`). Khi test chéo trên DeepFakeFace, hai nguồn này không còn là dữ liệu chưa gặp; chỉ nguồn `insight` là mới.
- Palette và taming_transformer_VQGAN của AI-Face là bản sao file của ArtiFact (đã thu về 200×200 và nén JPEG ngẫu nhiên), xem `results/audit/artifact/`. Hai nguồn này không mang lối tắt định dạng của AI-Face, và không độc lập với ArtiFact.
- Còn thiếu ProGAN, STGAN, STYLEGAN, StyleGAN2 và toàn bộ thư mục ảnh thật (imdb_wiki đầy đủ, FFHQ) vì SharePoint từ chối tải thư mục quá lớn. Khi tải được, chạy lại `scripts/data_build_manifest.py`.

Kết quả theo generator ghi vào `results/<mảng>/<thí nghiệm>/per_generator.csv` với các cột `fold, condition, detector, seed, generator, auroc, bacc, n_real, n_fake` (xem `PLAN.md`).
