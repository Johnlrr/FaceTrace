# Đối chiếu phần hoán đổi và can thiệp

Linh đã kiểm tra lại nội dung phần hoán đổi và can thiệp. Tài liệu này ghi nguồn đối chiếu cho `paper/sections/swap.tex` và `intervention.tex`; Hình 1 được vẽ bằng code từ thiết kế đã khóa. Bảng 2 rút gọn báo khoảng hoán đổi có dấu của ba đầu, một dòng mỗi nguồn; toàn bộ AUROC bốn ô và khoảng 95% nằm trong phụ lục S1–S4.

## Nguồn và phạm vi

Không chạy lại mô hình, bootstrap hoặc quy tắc phân loại. Số liệu đến từ lần chấm chính thức có sha256 `019645d7f2fadb9f5f531324a7c9a18806794126bdaecd7ba7ae4a9a6243539e`. Các macro `swap...` ánh xạ về nguồn trong `paper/numbers/swap_provenance.json`; các macro Fourier `Bao...` theo `bao_provenance.json`. Các khoảng được chép nguyên mức 95%/90% đã lưu, không trừ hoặc lấy trung bình cận khoảng của từng ô.

| Phát biểu cần duyệt | Nguồn đối chiếu | Giới hạn cần giữ |
|---|---|---|
| Hai yếu tố, bốn ô; hàng thật, cột giả; ảnh giữ cố định | `PREREGISTRATION.md` mục 3, 6.1–6.2; `CELL_VARIANTS` trong `src/swaptest/operating.py` | Bản 244 của IMDB-WIKI giữ JPEG gốc; không nhận mọi biến thể kích thước là PNG |
| Khoảng hoán đổi và hiệu phía ảnh thật | Mục 6.2; `swap_quantities.csv`, cột quantity tương ứng | Đổi hai lớp không cho phép phân chia hiệu năng thành phần do lối tắt; hiệu phía thật giữ giả cố định |
| Đầu gốc đạt hướng dương cho JPEG/kích thước, FFHQ và kiểm tra lặp IMDB-WIKI | `swap_quantities.csv`: orig_head, swap_gap/real_side, fold_group 0 và 1–4 | Mức 0,05 áp lên ước lượng điểm, không đòi cận dưới vượt 0,05; bốn nhóm không độc lập |
| Fourier là đối chứng độ nhạy JPEG | Cùng bảng: fourier/jpeg/ffhq, swap_gap | Không suy từ đây rằng Fourier là đối chứng đạt yêu cầu cho mọi yếu tố |
| Fourier kích thước/FFHQ: chênh lệch ròng nhỏ nhưng hiệu phía thật theo chiều ngược | Đoạn Bảo giữ nguyên; bảng chính và `swap_quantities_sensitivity.csv` | Hai nhãn đều thành inconclusive sau phép lọc kết hợp. Không viết không phụ thuộc kiểu lưu |
| Đầu tạo liên hệ và đầu cân bằng chỉ khác trọng số hai bản | Đăng ký mục 3.3, 5, 7; `paper/sections/setup.tex` | Cùng ảnh, hai biến thể, cùng chuẩn hóa; tổng trọng số mỗi ảnh là một |
| Can thiệp giảm độ nhạy và giữ khả năng phát hiện theo tiêu chí đã khóa | `intervention_quantities.csv`, cả hai nguồn thật, fold_group 0; mục 7.2 | Giảm độ nhạy dùng khoảng 95%; giữ khả năng dùng cận dưới khoảng 90% và biên −0,02. T trung bình FFHQ có hai nhóm âm |
| Chưa chứng minh loại bỏ phụ thuộc | `swap_quantities.csv`: balanced_head/size/ffhq, swap_gap; khoảng 90% | Cần toàn bộ khoảng trong (−0,05; +0,05), không chỉ mức giảm so với đầu liên kết |
| Phép lọc giữ nhãn đầu gốc/can thiệp nhưng đổi nhãn Fourier | Hai CSV chính và hai CSV sensitivity tương ứng | Bỏ Inpainting và ảnh trùng pilot cùng lúc; không tách nguyên nhân. Các giá trị chi tiết vẫn có trong CSV và macro |
| Bảng 2 thể hiện khoảng hoán đổi của đủ ba đầu theo bốn nguồn giả FFHQ | `swap_quantities.csv`; trường `gap_rows` trong `intervention_rows_provenance.json` | G là hiệu AUROC có dấu đã lưu, không phải AUROC của một ô; không tính mới hoặc chọn một ô thuận lợi |
| Phụ lục S1–S4 giữ toàn bộ ô và khoảng của hiệu | `figures/table2.csv`, `stats_cells.csv`, `swap_quantities.csv`; `paper/supplement.tex` | S1/S2 có 96 bộ AUROC/95% CI; S3/S4 có 30 bộ G/95% CI, gồm các trung bình đã lưu. Khoảng của hiệu là khoảng ghép cặp, không trừ cận của hai ô |

Không thêm tài liệu tham khảo mới. Đoạn Fourier của Bảo giữ nguyên nội dung; TODO điểm vận hành của Nguyên vẫn còn trong `swap.tex`. Không sửa số liệu, phương pháp hoặc phần đăng ký đã khóa. Chỉ đổi một cụm trong thảo luận từ `backbone/layer` thành `backbone and layer` để tránh tràn dòng, không đổi ý.

## Kiểm tra bản tích hợp

- Kiểm tra sự liên kết giữa phần Linh với mở bài/thảo luận của Bảo và phần điểm vận hành của Nguyên khi ghép đủ bài.
- Kiểm tra khai báo công cụ hỗ trợ trong `sections/disclosure.tex` theo hướng dẫn hội nghị trước khi nộp.
- Bảng gọn và rút các câu lặp đã giảm khoảng 0,62 trang trong lần ghép thử PR #16. Sau khi Bảo tích hợp và rút phần còn lại, đã kiểm tra lại `main` tại `e944bb2`: 8 trang nội dung, tài liệu tham khảo ở trang 9 và phụ lục ở trang 10–12. PDF không có TODO hiển thị, tràn dòng hoặc tham chiếu thiếu; trường Author rỗng. Qua 67 test của macro/hàng bảng/sơ đồ.
- Chốt bộ bảng báo kèm ở đăng ký mục 6.2, 7.2 và 8: `stats_cells.csv`/`swap_cells.csv` cho đủ ô và cả hai nguồn thật; `swap_quantities.csv` cùng bản sensitivity cho từng nhóm, trung bình và hiệu phía thật/giả của mọi đầu; `intervention_quantities.csv` cùng bản sensitivity cho bốn giá trị, trung bình và dấu của giảm độ nhạy/giữ khả năng; `score_shifts.csv` cho độ dịch điểm. Các bảng S1–S4 của Bảng 2 đã được nạp trực tiếp sau tài liệu tham khảo bằng `sections/appendix.tex`, caption dẫn đúng phụ lục trong cùng PDF. Không còn phụ thuộc upload OSF cho các bảng này; `supplement.tex` và PDF độc lập chỉ giữ để tham khảo.
- Rà ẩn danh PDF/link và đối chiếu trích dẫn của toàn bài theo checklist chung. Không coi kiểm tra kỹ thuật là phê duyệt khoa học hoặc phê duyệt chính sách.
