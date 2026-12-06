# Duyệt bản nháp phần hoán đổi và can thiệp

Bản nháp này được soạn theo yêu cầu ngày 06/12/2026 để tác giả duyệt cuối. Chưa phải bản được tác giả phê duyệt để nộp. Nội dung nằm trong `paper/sections/swap.tex` và `intervention.tex`; Hình 1 được vẽ bằng code từ thiết kế đã khóa, Bảng 2 nạp các hàng AUROC đã kiểm tra.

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
| Bảng 2 thể hiện đủ ba đầu và bốn ô theo nguồn giả trên FFHQ | `figures/table2.csv`, đối chiếu `stats_cells.csv`; `intervention_rows_provenance.json` | Đây là khoảng từng ô, không phải khoảng của hiệu. IMDB-WIKI là kiểm tra lặp riêng, có bảng đủ trong repo |

Không thêm tài liệu tham khảo mới. Đoạn Fourier của Bảo giữ nguyên nội dung; TODO điểm vận hành của Nguyên vẫn còn trong `swap.tex`. Không sửa số liệu, phương pháp hoặc phần đăng ký đã khóa. Chỉ đổi một cụm trong thảo luận từ `backbone/layer` thành `backbone and layer` để tránh tràn dòng, không đổi ý.

## Các bước duyệt còn lại

- Tác giả đọc từng phát biểu, công thức, caption và cách chọn số trình bày; đánh giá sự liên kết với mở bài/thảo luận của Bảo.
- Giải quyết giới hạn dùng GenAI của WISTP trước khi nộp. Yêu cầu soạn bản nháp không thay đổi quy định hội nghị. `sections/disclosure.tex` đã ghi cả hỗ trợ soạn thảo; không ghi rằng tác giả tự viết toàn bộ hay chỉ dùng AI cho sửa tiếng.
- Ghép phần điểm vận hành, mô hình đe dọa và bài liên quan của Nguyên; đo lại tổng số trang. Hiện nội dung chính kết thúc ở trang 8 nhưng các phần đó vẫn còn TODO, nên chưa chốt đạt giới hạn bản cuối.
- Chốt bộ bảng gửi kèm để đáp ứng báo kèm ở đăng ký mục 6.2, 7.2 và 8: `stats_cells.csv`/`swap_cells.csv` cho đủ ô và cả hai nguồn thật; `swap_quantities.csv` cùng bản sensitivity cho từng nhóm, trung bình và hiệu phía thật/giả của mọi đầu; `intervention_quantities.csv` cùng bản sensitivity cho bốn giá trị, trung bình và dấu của giảm độ nhạy/giữ khả năng; `score_shifts.csv` cho độ dịch điểm. PDF có Hình 2, Bảng 2 FFHQ và bốn giá trị can thiệp FFHQ; các bảng đầy đủ cần được đính kèm dưới hình thức ẩn danh trước khi nộp. Bộ file có trong repo không tự bảo đảm reviewer đã truy cập được.
- Rà ẩn danh PDF/link và đối chiếu trích dẫn của toàn bài theo checklist chung. Không coi kiểm tra kỹ thuật là phê duyệt khoa học hoặc phê duyệt chính sách.
