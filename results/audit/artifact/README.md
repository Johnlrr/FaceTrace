# ArtiFact: kiểm toán metadata (đối chứng âm)

Nguồn: kernel `dinhbaobao/facetrace-artifact-audit` (`kaggle_jobs/data_artifact/`), gắn dataset `awsaf49/artifact-dataset`. Bản ghi chạy: `runs/experiments/exp_0002`. Bảng từng ảnh nằm ở `outputs/audit/artifact_files.csv.gz` (không commit).

| File | Nội dung |
|---|---|
| `artifact_by_source.csv` | Định dạng, kích thước, chất lượng JPEG theo nguồn. 33 nguồn, 171.232 ảnh (2.000 ảnh mỗi nguồn; palette và taming_transformer đọc toàn bộ), 0 lỗi đọc |
| `artifact_baselines.csv` | Bốn baseline metadata; nguồn chia 3 nhóm theo hash tên nguồn, mỗi nhóm làm test một lần |

Ghi chú kiểm tra:
- Mọi nguồn đều là JPEG 200×200, chất lượng ngẫu nhiên.
- AUROC test theo nguồn: đuôi file và cây kích thước đều 0,500; dung lượng trung vị 0,480 (0,311–0,692); cây toàn bộ metadata trung vị 0,458 (0,342–0,729).
- Palette và taming_transformer_VQGAN của AI-Face trùng với ArtiFact: 2.000/2.000 và 2.000/2.000 ảnh có pHash cách 0 bit, 4.000/4.000 cặp cùng dung lượng file và cùng chất lượng JPEG (`results/audit/dedup_aiface_artifact/`).

Bản ghi: `runs/experiments/exp_0002` (kết quả trùng từng byte với lần chạy thử `runs/smoke/smoke_0005`).
