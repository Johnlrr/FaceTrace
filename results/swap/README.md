# Kết quả chính thức của phép thử hoán đổi

Mọi file ở đây được tính từ lần chấm chính thức duy nhất: kernel `dinhbaobao/facetrace-score` version 1, `scores.csv` có sha256 `019645d7f2fadb9f5f531324a7c9a18806794126bdaecd7ba7ae4a9a6243539e`. Code là code ở commit khóa bước hai `ddbcd7c`.

## File chuẩn để trích vào bài

| File | Nội dung | Người tạo |
|---|---|---|
| `swap_cells.csv` | Bảng ghép 160 ô × 14 cột: AUROC kèm khoảng tin cậy, APCER, BPCER, ngưỡng | Bảo, tạo bằng `scripts/operating_merge.py` |
| `stats_cells.csv`, `swap_quantities.csv`, `intervention_quantities.csv` | Thống kê chính: AUROC từng ô, các đại lượng hoán đổi, can thiệp, nhãn kết luận | Linh (PR #9) |
| `*_sensitivity.csv` | Dòng độ nhạy: bỏ SD Inpainting và các ảnh trùng pilot v1 | Linh (PR #9) |
| `operating_cells.csv`, `thresholds.csv`, `score_shifts.csv`, `validation_report.json` | Điểm vận hành: ngưỡng, APCER và BPCER, độ dịch điểm | Nguyên (PR #10) |

Đầu Local là phần khám phá, nằm ở `results/local/stats/` (Nguyên, PR #10).

## Bản trùng, không dùng để trích

- `presentation_operating/`: bản điểm vận hành Linh chạy kèm phần dựng hình. So với bản của Nguyên, `operating_cells.csv` trùng từng byte; hai file còn lại lệch tối đa 4e-15, do làm tròn số thực.
- `figures/swap_cells.csv`: trùng từng byte với `swap_cells.csv` (sha256 `74cf5c39…`).

## Đối chiếu độc lập

Bảo chạy lại trên máy local từ cùng `scores.csv`:
- thống kê chính, điểm vận hành và bảng ghép: trùng hoàn toàn;
- đầu Local, chấm lại từ `local.npy` của `exp_0009`: cùng mọi nhãn kết luận, số lệch tối đa 1,7e-5 do thư viện BLAS khác nhau.
