# Hàng AUROC cho Bảng 2

Chạy từ gốc repo:

```powershell
& .\.venv\Scripts\python.exe scripts/swap_macros.py --check
& .\.venv\Scripts\python.exe scripts/intervention_rows.py
& .\.venv\Scripts\python.exe scripts/intervention_rows.py --check
```

Script sinh hai file hàng LaTeX trong `paper/numbers/`: `intervention_ffhq_rows.tex` và `intervention_imdb_wiki_rows.tex`. Mỗi file giữ đủ bốn nguồn ảnh giả × bốn ô, theo thứ tự benchmark, reversed, same_R, same_F. Ba cột số theo thứ tự đầu gốc, đầu liên kết kích thước và đầu cân bằng. Mỗi ô hiển thị AUROC và khoảng 95% đã lưu trên hai dòng, thông qua macro `\swap...` có sẵn.

Hai file đầy đủ dùng trong `paper/sections/appendix.tex` của bản tích hợp và bản phụ lục độc lập `paper/supplement.tex`. Script không sửa nội dung các mục bài, không tạo caption hoặc kết luận. Hai nguồn ảnh thật tách riêng; không có hàng trung bình mới, phép lọc mới, hoặc khoảng 90%. Các điểm vận hành do Nguyên phụ trách không nằm trong hai file này.

Ví dụ nạp một file (đường dẫn tính từ `paper/`):

```tex
% main.tex đã nạp numbers/swap.tex.
\begingroup
\footnotesize
\setlength{\tabcolsep}{3pt}
\begin{tabular}{@{}llrrr@{}}
\toprule
Source & Cell & orig\_head & link\_head & balanced\_head \\
\midrule
\input numbers/intervention_ffhq_rows.tex
\bottomrule
\end{tabular}
\endgroup
```

Đổi tên file thành `intervention_imdb_wiki_rows` để nạp nguồn còn lại. Tên cột trong ví dụ chỉ giúp nhận diện cột; tác giả tự chốt tên hiển thị, chú thích khoảng 95%, nhãn nguồn ảnh thật và phần số liệu nào sẽ đưa vào bài theo thiết kế đã khóa. Có thể dùng ví dụ để xem toàn bộ dữ liệu trước khi ghép, không coi kích thước của bảng này là ngân sách của Bảng 2 cuối cùng.

Giữ cú pháp `\input numbers/<tên>.tex` không có ngoặc nhọn trong `tabular`, như ví dụ. Bản LaTeX hiện tại thêm xử lý sau lệnh `\input{...}`, có thể khiến `\bottomrule` kế tiếp báo `Misplaced \noalign`.

## Kiểm tra nguồn

- Hash chuẩn hóa LF của `results/swap/figures/table2.csv` được ghim theo output đã bàn giao trong `render_report.json`. Mọi thay đổi của bảng làm generator dừng; không tự nới kiểm tra để nhận bảng khác.
- Mỗi giá trị AUROC, cận khoảng 95% và số ảnh được đối chiếu chính xác bằng Decimal với hàng kích thước tương ứng trong nguồn chuẩn `stats_cells.csv`. Không dùng `figures/swap_cells.csv` hoặc `presentation_operating/` để trích số.
- Generator tái sử dụng toàn bộ kiểm tra của `scripts/swap_macros.py`, đồng thời yêu cầu `swap.tex` và `swap_provenance.json` đang có khớp generator. Nếu macro cũ, kiểm tra nguồn rồi sinh lại macro trước.
- `intervention_rows_provenance.json` lưu selector, cột và giá trị nguồn, macro được tham chiếu, chuỗi hiển thị, hash các đầu vào và hash code. Có 32 bản ghi, mỗi bản ghi gồm ba đầu mô hình.
- `--check` không ghi file: trả 0 khi output khớp, 1 khi thiếu/cũ, 2 khi đầu vào không hợp lệ. Có thể dùng `--root <repo>` và `--out-dir <dir>`; LF và CRLF có cùng kết quả.

Quy ước macro: [SWAP_MACROS.md](SWAP_MACROS.md).

## Bảng chính rút gọn

`intervention_ffhq_compact_rows.tex` và bản `imdb_wiki` báo **khoảng hoán đổi kích thước có dấu**, không phải AUROC của một ô: `G = A(R,F) − A(F,R)`. Mỗi nguồn giả có một dòng và đủ ba đầu; đây là đại lượng chính đã lưu ở `swap_quantities.csv`, không tính lại hiệu hoặc chọn một ô. Bảng chính dùng FFHQ, bản IMDB-WIKI vẫn được sinh để đối chiếu.

```tex
\begingroup
\footnotesize
\setlength{\tabcolsep}{3pt}
\begin{tabular}{@{}lrrr@{}}
\toprule
Held-out fake source & Original & Linked & Balanced \\
\midrule
\input numbers/intervention_ffhq_compact_rows.tex
\bottomrule
\end{tabular}
\endgroup
```

`intervention_ffhq_gap_ci_rows.tex` và bản `imdb_wiki` giữ thêm khoảng 95% ghép cặp của G và dòng trung bình đã lưu (không lấy trung bình các cận). Trường `gap_rows` trong provenance có 10 bản ghi: bốn nhóm và trung bình của mỗi nguồn thật, mỗi bản ghi đủ ba đầu. Trường `rows` và hai file AUROC đầy đủ giữ nguyên để tương thích.

Trong bản tích hợp ngày 07/12, `main.tex` nạp `sections/appendix.tex` sau tài liệu tham khảo, chứa đủ bảng S1–S4: hai bảng AUROC bốn ô và hai bảng khoảng hoán đổi có khoảng 95%. Caption Bảng 2 dẫn trực tiếp đến phụ lục trong cùng PDF, không còn cần link OSF cho các bảng này. Biên dịch từ `paper/` bằng `latexmk -pdf main.tex` để lấy toàn bộ bản thảo và phụ lục.

Bản độc lập `paper/supplement.tex`, PDF ở `results/swap/figures/table2_supplement.pdf` và manifest đi kèm chỉ giữ để tham khảo lần chuẩn bị phụ lục; không dùng PDF này thay cho phần phụ lục trong bản nộp. Nếu cần dựng lại bản độc lập, chạy `latexmk -pdf supplement.tex` và cập nhật PDF/manifest tương ứng. Các bảng S1/S2 là toàn bộ ô AUROC, S3/S4 là khoảng hoán đổi và khoảng 95% ghép cặp, lần lượt cho FFHQ/IMDB-WIKI.
