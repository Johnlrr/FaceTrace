# DeepFakeFace: kiểm toán metadata

Nguồn: kernel `dinhbaobao/facetrace-deepfakeface-package` (`kaggle_jobs/data_deepfakeface/`), bản ghi `runs/experiments/exp_0001`. Bảng từng ảnh nằm ở `outputs/audit/deepfakeface_files.csv.gz` (không commit). Bốn file zip gốc nằm trong output của kernel, các kernel khác gắn qua `kernel_sources`.

| File | Nội dung |
|---|---|
| `deepfakeface_by_source.csv` | Định dạng, kích thước, dung lượng, chất lượng JPEG, EXIF theo từng nguồn (120.000 ảnh, 0 lỗi đọc) |
| `metadata_baselines.csv` | Bốn baseline metadata, mỗi nguồn AI làm test một lần (`scripts/data_external_baselines.py`) |
| `overlap_with_aiface.csv` | Số ảnh AI-Face có mã wiki trùng với một người trong DeepFakeFace |

Ghi chú kiểm tra:
- Ba nguồn AI đều là JPEG 512×512, chất lượng ước lượng 74,8. Ảnh thật wiki có kích thước khác nhau, 96,5% JPEG.
- Mọi ảnh StableDiffusion1.5 và StableDiffusion_Inpainting trong manifest AI-Face có mã wiki trùng với DeepFakeFace (2.000/2.000 và 1.869/1.869). Một cặp đã so bằng mắt: ảnh StableDiffusion1.5 của AI-Face là vùng mặt cắt từ ảnh text2img cùng mã của DeepFakeFace (`outputs/audit/aiface_vs_deepfakeface_example.png`, không commit). pHash không bắt được vì ảnh đã bị cắt và thu nhỏ.
- 1.703 ảnh thật imdb_wiki trong manifest chính có mã wiki trùng với một người trong DeepFakeFace.
