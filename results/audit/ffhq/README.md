# FFHQ: ảnh thật PNG cho thiết kế cân bằng định dạng

Nguồn: dataset Kaggle `rahulbhalley/ffhq-1024x1024` (bản FFHQ gốc), thay cho thư mục `Real/FFHQ` của AI-Face (89,2 GB, nhóm quyết định không tải). Kernel `dinhbaobao/facetrace-ffhq-audit` (`kaggle_jobs/data_ffhq/`), bản ghi `runs/experiments/exp_0003`. Bảng từng ảnh: `outputs/audit/ffhq_file_metadata.csv.gz` (không commit).

Ghi chú kiểm tra:
- 70.000/70.000 ảnh trong annotation của AI-Face tìm thấy trong bản Kaggle, 0 lỗi đọc. Mọi ảnh là PNG 1024×1024, dung lượng trung vị 1,31 MiB.
- Tổng dung lượng 70.000 file là 95.767.891.218 byte (89,19 GiB), khớp với thư mục `Real/FFHQ` 89,2 GB của AI-Face. Chưa so được từng byte vì không có bản của AI-Face.
- Trong thiết kế cân bằng, kiểm tra trùng bằng pHash (≤2 bit) ra một cặp VQGAN–FFHQ khác nhóm (`img047699.jpg` và `24575.png`). So bằng mắt: hai người khác nhau, là ghép nhầm của pHash, không phải ảnh trùng.
