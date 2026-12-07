# Macro số liệu cho phần hoán đổi và can thiệp

Từ gốc repo:

```powershell
& .\.venv\Scripts\python.exe scripts/swap_macros.py
& .\.venv\Scripts\python.exe scripts/swap_macros.py --check
```

Lệnh đầu sinh `paper/numbers/swap.tex` và `swap_provenance.json`. `paper/main.tex` đã nạp file TeX này. Lệnh `--check` không ghi file: mã thoát 0 khi khớp, 1 khi output thiếu/cũ, 2 khi đầu vào không hợp lệ. Có thể dùng `--root <repo>` và `--out-dir <dir>` để kiểm tra một bản sao độc lập.

Script chỉ định dạng số từ sáu CSV chuẩn ở `results/swap/` và `stats_report.json`. Nó kiểm tra hash, chế độ chính thức, nguồn điểm đã ghim, bootstrap 2.000/seed 2026, nguồn ảnh và nhóm của từng ô, số nhóm và các khoảng đã lưu. Không đọc bản trùng trong `presentation_operating/` hoặc `figures/swap_cells.csv`, không chấm/fit, không bootstrap và không tính lại nhãn kết luận.

Hash chuẩn hóa LF của chính `stats_report.json` cũng được ghim, bao gồm phạm vi khoảng tin cậy, dữ liệu đã loại, manifest và code nguồn của lần chạy được duyệt. Thay đổi metadata này bị từ chối ngay cả khi giữ nguyên các CSV. Cần đối chiếu bằng chứng của lần chạy trước khi sửa hash đã ghim, không tự chấp nhận một báo cáo khác.

## Cách đặt tên

Tất cả tên bắt đầu bằng `\swap` và chỉ có chữ ASCII, không trùng tiền tố `\Bao` hoặc `\op`.

| Thành phần | Token |
|---|---|
| Đầu | `Orig`, `Fourier`, `Link`, `Balanced` |
| Yếu tố | `Jpeg`, `Size` |
| Ảnh thật | `Ffhq`, `Imdb` |
| Nhóm riêng | `GroupOne`, `GroupTwo`, `GroupThree`, `GroupFour` |
| Trung bình các nhóm | Bỏ token nhóm; dùng nguyên dòng `fold_group=0` đã lưu |
| Độ nhạy | Thêm `Sensitivity` ngay sau `swap`; không có nhóm bốn |

### AUROC từng ô

Tên gồm `swap` + đầu + yếu tố + ảnh thật + nhóm + đại lượng + ô. Đại lượng là `Auroc`, `NReal`, `NFake`; ô là `Bench`, `Rev`, `SameR`, `SameF`. Thêm `CI` sau tên AUROC để lấy khoảng 95% của ô đó. Không có khoảng 90% cho ô vì CSV gốc không lưu khoảng này.

Ví dụ: `\swapOrigJpegFfhqGroupOneAurocBench{}`, `\swapOrigJpegFfhqGroupOneAurocBenchCI{}`, `\swapOrigJpegFfhqGroupOneNRealBench{}`. Cùng mẫu này cho ba đầu kích thước trong Bảng 2.

### Các hiệu đã tính bằng bootstrap ghép cặp

Tên gồm `swap` + đầu + yếu tố + ảnh thật + nhóm (nếu có) + đại lượng:

| Cột `quantity` | Token |
|---|---|
| `swap_gap` | `SwapGap` |
| `real_side` | `RealSide` |
| `real_side_yF`, `real_side_yR` | `RealSideAtFake`, `RealSideAtReal` |
| `fake_side_xR`, `fake_side_xF` | `FakeSideAtReal`, `FakeSideAtFake` |

Thêm `CI` cho khoảng 95% hoặc `NinetyCI` cho khoảng 90%. Các dòng trung bình còn có `PositiveGroups`, `NegativeGroups`, `GroupCount`, lấy từ số đếm đã lưu.

Ví dụ: `\swapOrigJpegFfhqSwapGap{}`, `\swapOrigJpegFfhqSwapGapCI{}`, `\swapFourierSizeFfhqGroupOneSwapGap{}`, `\swapSensitivityFourierSizeFfhqSwapGapNinetyCI{}`. Khoảng của trung bình/hiệu được sao chép trực tiếp từ bootstrap ghép cặp; không lấy trung bình hoặc trừ các cận của khoảng từng ô.

### Can thiệp

Dùng `swapIntervention` + ảnh thật + nhóm (nếu có) + `Reduction` hoặc `Retention`, cùng các hậu tố khoảng và số nhóm ở trên. Bản độ nhạy bắt đầu bằng `swapSensitivityIntervention`.

Ví dụ: `\swapInterventionFfhqReduction{}`, `\swapInterventionFfhqReductionCI{}`, `\swapInterventionFfhqRetentionNinetyCI{}`.

## Định dạng và đối chiếu

- Giá trị và cận khoảng có ba chữ số thập phân, dùng `Decimal` với `ROUND_HALF_EVEN`; `-0.000` thành `0.000`. AUROC giữ thang 0–1, không tự chuyển thành phần trăm.
- Số ảnh là số nguyên, dùng dấu phân cách TeX như `1{,}000`.
- `swap_provenance.json` ghi hash từng nguồn, mỗi dòng CSV và selector gốc, cột nguồn của từng macro, giá trị chưa làm tròn và chuỗi đã định dạng. Nhãn `decision` chỉ giữ trong provenance để tác giả đối chiếu, không được tạo thành câu kết luận.
- Hash chuẩn hóa CRLF thành LF để cùng một checkout Git trên Windows và Linux sinh output giống nhau. `.gitattributes` giữ LF cho các file số liệu sinh tự động trong `paper/numbers/`.
- Nếu nguồn thiếu, trùng khóa, sai số nhóm, khoảng không hợp lệ hoặc hash không khớp, generator dừng trước khi ghi output. Không sửa file số liệu chính thức để làm cho bước kiểm tra qua.

Nội dung nghiên cứu và cách lựa chọn số liệu để trình bày do tác giả viết. Generator không sửa các mục bài hoặc đoạn Fourier đã bàn giao.

Để sinh các hàng AUROC từ `figures/table2.csv` bằng chính các macro này, xem [INTERVENTION_ROWS.md](INTERVENTION_ROWS.md).
