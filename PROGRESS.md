# Tiến độ FaceTrace v2 (Bảo cập nhật)

## Cập nhật thứ Năm 10/12/2026: bản v11 sẵn sàng nộp lại (bài chính và phụ lục riêng)

**Tình hình chung.** Chủ tịch WISTP xác nhận bộ kiểm tra của EDAS chặt hơn CFP và mở thêm một mục để nộp phụ lục riêng. Từ tối 09/12 đến trưa 10/12, mình chạy thêm thí nghiệm và sửa bài theo ba vòng hội đồng phản biện mô phỏng. Hội đồng gồm hai reviewer qua Codex (`gpt-6.2-astra`) và một reviewer Opus. Bản v11 đã sẵn sàng nhưng **chưa nộp lại lên EDAS**; hạn là 18:59 ngày 10/12 giờ Việt Nam.

### File để nộp

| File | Đường dẫn | Ghi chú |
|---|---|---|
| Bài chính | `.work/paper_tools/submit_v11_main.pdf` (bản dựng `paper/main_noapp.pdf`) | 19 trang: thân bài và khai báo GenAI hết ở trang 16 |
| Phụ lục | `.work/paper_tools/submit_v11_appendix.pdf` (cắt từ `paper/main.pdf`) | 14 trang; số bảng, số hình và tham chiếu khớp với bài chính |

Kiểm tra của cả hai file: không có tham chiếu hỏng, không có `??`, không có font Type 3. Commit của bài là `172c2c2`.

### Kết quả phản biện mô phỏng

| Vòng | Astra (bảo mật ML) | Astra (sinh trắc học) | Opus (thống kê) |
|---|---|---|---|
| Bản đã nộp (09/12) | Weak Accept | Weak Accept | Weak Accept |
| v9 (sáng 10/12) | Weak Accept, 65% | Weak Accept, 65% | Weak Accept, 50% |
| v10 (trưa 10/12) | **Accept, 78%** | Weak Accept, 68% | **Accept (sát ngưỡng), 60%** |

Góp ý vòng v10 đã sửa trong v11, đều bằng câu chữ. Astra sinh trắc học giữ Weak Accept, vì sau cổng tiếp nhận phần tăng thêm không đạt mức 10 điểm mà reviewer này đặt ra. Đây là kết quả thật của thí nghiệm.

### Thí nghiệm và phân tích mới

Tất cả đều post hoc và ghi trước khi tính trong `docs/ADDENDUM_20261210.md`.

- **Detector 7B trên cùng một tập ảnh thật** (`scripts/sp_matched_analysis.py`). Ngưỡng được đặt lại để từ chối nhầm đúng 5% ảnh thật đã qua cùng đường xử lý. Ở ngưỡng đó, đường 112 px + JPEG 75 vẫn làm tỷ lệ lọt ảnh SDXL-Turbo tăng 32,3 điểm với ảnh thật IMDB-WIKI và 33,7 điểm với FFHQ. Vậy 7B mất khả năng phân tách chứ không chỉ lệch ngưỡng. Nguyên nhân chính là nén JPEG, không phải thu nhỏ. Bài đã bỏ các câu "has no such link", "một phần ba do ngưỡng" và "gấp 11 lần".
- **Bảng 4 (mới): 7B theo tập ảnh giả và mức hiểu biết của kẻ tấn công.** Một lần nộp cộng thêm 11,6–57,9 điểm nếu kẻ tấn công được dùng đủ 18 đường. Nếu cổng chỉ nhận 8 đường nhẹ, mức cộng còn 0–32,0 điểm.
- **Ngưỡng gốc của 7B (xác suất 0,5).** SDXL-Turbo tăng từ 1,3% lên 38,2%, StyleGAN3 từ 14,8% lên 71,4%. Ở ngưỡng này, 7B từ chối nhầm 12,6% ảnh thật chưa qua xử lý.
- **Chi phí thăm dò** (`scripts/sp_probe_budget.py`). Với 25 ảnh thăm dò (450 lượt gửi, chỉ nhận về chấp nhận/từ chối), tỷ lệ lọt SDXL-Turbo là 42,5%.
- **Phòng thủ trên chính 7B** (`scripts/sp_defense_analysis.py`).
  - Ngưỡng tách theo kích thước file: mỗi tấn công giảm chưa tới 1 điểm.
  - Chuẩn hóa đầu vào: tỷ lệ lọt qua ít nhất một trong 18 đường giảm 8,4 điểm, tỷ lệ từ chối nhầm ảnh thật ở đường tệ nhất giảm 5,2 điểm. Đổi lại, 7B bỏ sót nhiều ảnh giả chưa qua xử lý hơn: AI-Face tăng từ 26,9% lên 37,0%.
- **Cổng tiếp nhận mô phỏng** (`scripts/sp_intake_analysis.py`). Cổng nhận file từ 200 px và chất lượng từ 75, rồi nén lại JPEG 90 ở 224 px. Kẻ tấn công thăm dò qua chính cổng này. Phần tăng thêm khi nộp một lần còn 2,5 điểm với SDXL-Turbo, 0 với PixArt, và tối đa 3,7 điểm trên mọi tập ảnh giả. Bài đã thu hẹp kết luận: tấn công 7B cần cổng chịu nhận file đã xuống cấp, và cổng lý tưởng hóa không phát hiện được file được phóng to để ngụy trang.
- **Phương sai khi huấn luyện lại head** (`scripts/refit_variance.py`, 200 lượt trên Kaggle CPU). Mức giảm của phép can thiệp dương ở cả 4 nhóm trong mọi lượt. Các lần huấn luyện trên tập đã lấy mẫu lại cho mức giảm nhỏ hơn: [0,144; 0,171], so với 0,202.
- **Câu chữ.** Tóm tắt, mở đầu, đóng góp và kết luận không còn quy nhân quả quá mức. Bảng 2 (kiểm toán metadata) và panel (a) của Hình 4 chuyển sang phụ lục. Mục 8 được rút gọn. Phần lớn góp ý trong bản review câu chữ của reviewer bên ngoài đã được áp dụng.

### Kernel Kaggle đã chạy (đều private)

| Kernel | Nội dung |
|---|---|
| `dinhbaobao/facetrace-explore-val7b` | Ảnh thật validation trên mọi đường, phục vụ phòng thủ trên 7B |
| `boinhbo/facetrace-explore-defense7b` | Chuẩn hóa đầu vào trên 7B. 1.000 ảnh FFHQ lỗi vì thiết kế không có biến thể "file gốc"; đã ghi sai lệch vào addendum mục 6 |
| `dinhbaobao/facetrace-explore-intake7b-a`, `boinhbo/facetrace-explore-intake7b-b` | Cổng tiếp nhận mô phỏng |
| `dinhbaobao/facetrace-refit-{0,1}`, `boinhbo/facetrace-refit-{2,3}` | Huấn luyện lại 200 lượt |

### Việc còn lại

| Việc | Ghi chú |
|---|---|
| Nộp lại lên EDAS trước 18:59 ngày 10/12 | Thay file bài chính bằng bản v11 và tải phụ lục vào mục mới |
| Kiểm tra ngày hết hạn embargo của OSF `fb4kx` | Phải sau 09/02/2027 |
| Chuẩn bị gói code ẩn danh để phát hành | Đã cam kết trong bài |
| Rebuttal | Mở sau 26/01/2027 |

## Cập nhật thứ Tư 09/12/2026: đã nộp bài lên EDAS

**Tình hình chung.** Bài đầy đủ đã nộp lên EDAS lúc 13:54 ngày 09/12 (giờ Việt Nam), trước hạn 23:59 AoE ngày 09/12 (18:59 ngày 10/12 giờ Việt Nam). Bài số #58 (mã EDAS 1571390673), hạng mục **Full paper**, trạng thái "Active (has manuscript)". Vẫn nộp lại được đến hạn nếu cần.

### Bản đã nộp

| Mục | Nội dung |
|---|---|
| Tiêu đề | Faces or Files? Storage Format as an Attack Surface for AI-Generated Face Detectors |
| File | `paper/main_noapp.pdf`, 19 trang (thân bài và khai báo GenAI hết ở trang 16, tài liệu tham khảo trang 16–19), commit `4587f78` |
| Tóm tắt trên EDAS | Trùng tóm tắt trong bài (200 từ) |
| Tác giả | Không đổi: Đinh Bảo, Nguyễn Thị Khánh Linh, Trần Tất Nguyên. EDAS đã tự gửi email báo thay đổi cho cả ba |

**Vì sao nộp bản không phụ lục.** Bộ kiểm tra tự động của EDAS chỉ trừ phần tài liệu tham khảo, nên tính cả 12 trang phụ lục vào giới hạn 16 trang và từ chối bản đầy đủ 31 trang, dù CFP ghi giới hạn không tính phụ lục. Bản đầy đủ vẫn ở `paper/main.pdf`. Bản không phụ lục dựng từ cùng nguồn bằng công tắc `\withapp` trong `main.tex`; mọi câu nhắc tới phụ lục được bỏ đi khi tắt phụ lục:

```bash
cd paper && latexmk -pdf -jobname=main_noapp -usepretex='\def\noappendix{}' main.tex
```

Nếu muốn reviewer thấy phụ lục, cần email chủ tịch chương trình xin nộp bản đầy đủ.

### Định dạng đã kiểm tra trước khi nộp

Lớp `llncs`, không chỉnh lề; khổ US Letter; tác giả và metadata PDF ẩn danh; chỉ có link OSF view-only ẩn danh; mọi font đã nhúng, không còn font Type 3 (Hình 2 trước đó bị Type 3 vì script lưu hình ngoài thiết lập font, đã sửa); không còn dấu `??`; dựng lại từ bản đã commit trong thư mục sạch cho ra file trùng từng byte.

### Những gì đã thay đổi từ 07/12 đến 09/12

- **Định vị bài:** từ "khuôn mặt hay cái file?" sang "kiểu lưu của file là một mặt tấn công": hai tấn công (lọt ảnh giả và làm mất uy tín ảnh thật), bốn mức hiểu biết của kẻ tấn công, ngưỡng vận hành cố định.
- **Phân tích khám phá thêm** (khai báo trước khi trích trong các phụ lục giao thức ngày 07, 08 và 09/12; phần nào làm sau khi xem kết quả đều ghi "post hoc"): bảy hệ thống gồm ba detector công bố (NPR, UnivFD, DINOv3-Linear 7B), hai generator ngoài benchmark (SDXL-Turbo, PixArt-Σ), 18 đường xử lý, phép thử chỉnh sửa gần như không đổi ảnh, đường chưa thấy, các cách phòng thủ (chuẩn hóa đầu vào, huấn luyện trên 18 đường, đổi trọng số).
- **Kết quả chính được nhấn mạnh:** một lần lưu lại theo đường chọn trên các hệ khác đã làm head DINOv3 từ chối 67,9% ảnh thật (gốc 5,4%); một đường chọn nhờ dò detector 7B bằng ảnh giả khác cho 53,6% ảnh giả SDXL-Turbo lọt qua trong một lần gửi (gốc 4,9%), và đặt lại ngưỡng lý tưởng cho đúng kiểu lưu vẫn để lọt 36,9%.
- **Phản biện mô phỏng:** ba vòng gần nhất đều cho Weak Accept ở mọi reviewer (hai qua Codex, một Opus hoặc Gemini); ước tính khả năng được nhận 60–65%. Điểm yếu reviewer nêu nhiều nhất: tính mới ở mức vừa so với BIAS-ID và Grommelt, phòng thủ chỉ thử trên head tuyến tính, và cách mô tả "hai cơ chế" trên detector 7B mạnh hơn bằng chứng.
- **Công bố có trách nhiệm:** Bảo đã email tác giả ba detector công bố ngày 08/12; phần Ethics có cam kết phát hành code, cách cài đặt các đường xử lý, mã ảnh và các fold (không phát hành ảnh).

### Việc còn lại

| Việc | Ghi chú |
|---|---|
| Kiểm tra ngày hết hạn embargo của bản đăng ký OSF `fb4kx` | Nếu embargo hết trước khi phản biện xong, OSF sẽ công khai tên tác giả |
| Quyết định có xin chủ tịch chương trình cho nộp bản có phụ lục không | Phụ lục chứa khoảng tin cậy đầy đủ và bảng trạng thái từng phân tích |
| Chuẩn bị gói code ẩn danh để phát hành | Đã cam kết trong bài |
| Rebuttal | Mở sau 26/01/2027; thông báo kết quả 09/02/2027 |

## Cập nhật Chủ nhật 06/12/2026: thí nghiệm đã xong, chuyển sang viết bài

**Tình hình chung.** Mọi lần chạy chính thức đã xong và đã được đối chiếu độc lập trước hạn dừng thí nghiệm (23:59 ngày 06/12). Từ giờ chỉ còn viết bài. Gửi bản nháp cho mentor tối thứ Hai 07/12; nộp EDAS trước 12:00 thứ Tư 09/12.

### Các mốc đã qua

| Thời điểm | Việc | Bằng chứng |
|---|---|---|
| 16:26 thứ Sáu 04/12 | Khóa bước một của `PREREGISTRATION.md` | Commit `6a161f8` |
| 21:25 thứ Sáu 04/12 | Đăng ký OSF (embargo) | Mã `fb4kx`, mục 11 của `PREREGISTRATION.md` |
| Tối thứ Sáu 04/12 (trước đăng ký OSF) | Trích đặc trưng toàn bộ: 122.290 cặp (ảnh, bản xử lý) trên RTX Pro 6000, mất 120 giây; mọi kiểm tra kỹ thuật đạt | `runs/experiments/exp_0007` |
| Thứ Bảy 05/12 | Trích bản JPEG của STARGAN cho chạy thử trên lượt 5 | `runs/experiments/exp_0008` |
| Thứ Bảy 05/12 | Trích đặc trưng patch cho đầu Local; Nguyên chọn cách gộp `topk32` chỉ trên dữ liệu phát triển | `runs/experiments/exp_0009`, mục 12 |
| 22:51 thứ Bảy 05/12 | **Khóa bước hai** | Commit `ddbcd7c`, mục 9 và mục 11 |
| Tối thứ Bảy 05/12 | **Chấm chính thức một lần:** 24 lần fit đều hội tụ; 1.241.568 dòng điểm, không thiếu, không trùng | `runs/experiments/exp_0010`, kernel `dinhbaobao/facetrace-score` version 1 |
| 23:41 thứ Bảy 05/12 | Linh chạy thống kê chính thức (bootstrap 2.000 lần, seed 2026) và dòng độ nhạy (PR #9) | `results/swap/`, `runs/experiments/linh_stats_official_20261205_01` |
| Rạng sáng Chủ nhật 06/12 | Nguyên chạy điểm vận hành chính thức, chấm và thống kê đầu Local (PR #10) | `results/swap/operating_cells.csv`, `results/local/`, `runs/experiments/exp_local_0001` |
| Chủ nhật 06/12 | Bảo ghép `results/swap/swap_cells.csv` (160 ô × 14 cột) | `results/swap/README.md` |

Thay đổi sau khi khóa được ghi ở mục 12 của `PREREGISTRATION.md`, gồm việc PR #7 được merge sát giờ khóa. PR này chỉ thêm file mới, không đổi script phân tích nào.

### Đối chiếu độc lập (Bảo chạy lại trên máy local)

- **Thống kê chính và dòng độ nhạy:** sáu bảng trùng hoàn toàn với bản của Linh.
- **Điểm vận hành:** trùng với bản của Nguyên; chênh tối đa 4e-15, do làm tròn số thực.
- **Bảng ghép `swap_cells.csv`:** trùng từng byte với bản của Linh.
- **Đầu Local:** cùng mọi nhãn kết luận; số chênh tối đa 1,7e-5, do thư viện BLAS khác nhau.
- **Bảng 1:** `scripts/data_table1.py` tái tạo đúng `results/audit/table1_metadata_baselines.csv` từ sáu file kiểm toán. Số ảnh thật và ảnh giả theo từng lượt và generator khớp với manifest đã đăng ký.

### Dùng file kết quả nào

Xem `results/swap/README.md`. Tóm tắt:
- **Trích vào bài:** `results/swap/swap_cells.csv`, `stats_cells.csv`, `swap_quantities.csv`, `intervention_quantities.csv`, các file `*_sensitivity.csv`, `operating_cells.csv`, `thresholds.csv`, `score_shifts.csv`. Đầu Local (khám phá) ở `results/local/stats/`.
- **Bản trùng, không trích:** `results/swap/presentation_operating/` và `results/swap/figures/swap_cells.csv`.
- **Hình 2 và Bảng 2 đã dựng:** `results/swap/figures/`.
- Điểm theo từng ảnh (`scores.csv`, `scores_local.csv`) chỉ nằm trong output Kaggle, không commit.

### Khung bài

- `paper/` là khung LNCS ẩn danh, biên dịch được (`cd paper && latexmk -pdf main.tex`).
- Mỗi mục một file trong `paper/sections/`; đầu file ghi người phụ trách và số trang.
- Số liệu đưa vào qua macro sinh tự động trong `paper/numbers/`, không gõ tay.
- Việc của Linh và Nguyên ghi ở `paper/TODO.md`.

### Việc còn lại

**Bản nháp phần Bảo đã soạn trong phiên 06/12; chờ tác giả duyệt.** Đã điền tiêu đề, tóm tắt, mở bài, thiết lập và chỉ số, kiểm toán/Bảng 1, thảo luận (kể cả Local), giới hạn, kết luận và khai báo GenAI. Số liệu sinh bằng `scripts/paper_bao_numbers.py`; `paper/numbers/bao_provenance.json` ghi nguồn và hash cho từng macro. Không thay đổi thí nghiệm hay đăng ký trước. Phần của Linh/Nguyên vẫn để nguyên. Hỗ trợ soạn nội dung bằng GenAI được ghi đúng trong khai báo; tính tương thích với chính sách WISTP cần được Bảo xử lý trước khi nộp. Danh sách duyệt chi tiết và nguồn đối chiếu nằm ở `paper/TODO.md`.

**Sau phản hồi kiểm duyệt cùng ngày:** Bảo đã đối chiếu từng câu có số liệu/khẳng định với kết quả gốc. Đã thu hẹp nhận định giữ nguyên nhãn về đầu gốc và can thiệp; bổ sung đoạn kết quả Fourier kích thước/FFHQ vào `swap.tex` để Linh tích hợp (khoảng hoán đổi ròng nhỏ, hiệu phía ảnh thật ngược chiều; cả hai thành chưa kết luận ở dòng độ nhạy). Đã rút gọn khai báo GenAI, cắt các đoạn lặp và đổi trích dẫn Karras sang CVPR 2019. Các phần còn lại của Linh/Nguyên chưa được điền; vẫn chờ link OSF ẩn danh.

**Bảo, cần làm tiếp:**

| Việc | Ghi chú |
|---|---|
| Kiểm tra EDAS: tài khoản tác giả, WISTP có cần đăng ký tóm tắt trước không | Lịch công khai chỉ ghi hạn bài; trang EDAS chưa truy cập được bằng công cụ web, tài khoản chưa xác minh |
| Lấy link OSF view-only ẩn danh cho `fb4kx` | Dùng trong mục thiết lập |
| Duyệt `intro.tex`, `setup.tex`, `audit.tex` và Bảng 1 | Bản nháp đã có; bảng gồm năm thiết lập, bốn baseline, trung vị AUROC theo nguồn |
| Duyệt tiêu đề, tóm tắt, khai báo dùng GenAI và mọi trích dẫn | Bản nháp đã có; không xem việc tác giả duyệt là ngoại lệ cho chính sách hội nghị |
| Duyệt đoạn Local khám phá trong thảo luận | Đã báo kết quả và khoảng tin cậy, không áp quy tắc xác nhận |

**Bảo, làm được một phần:**
- Thảo luận, giới hạn, kết luận: bản nháp đã có, cần đọc lại sau khi Linh xong mục hoán đổi.
- Phần chỉ số đánh giá trong thiết lập: đã có định nghĩa, cần thống nhất cách trình bày với Nguyên.

**Bảo, bị chặn:**

| Việc | Chờ |
|---|---|
| Ghép toàn bộ bản nháp | Linh và Nguyên (xem dưới) |
| Gửi mentor tối thứ Hai 07/12 | Bản nháp ghép xong |
| Cắt về 16 trang (bài đầy đủ) | Bản nháp ghép xong |
| Tích hợp góp ý mentor (thứ Ba 08/12) | Mentor |
| Rà ẩn danh lần cuối, nộp EDAS trước 12:00 thứ Tư 09/12 | Nguyên rà ẩn danh và các việc trên |

**Linh:**
- Hình 1: sơ đồ phép thử hoán đổi; chưa có file.
- Script sinh `paper/numbers/swap.tex`.
- Viết `swap.tex` (thiết kế và kết quả hoán đổi) và `intervention.tex` (Bảng 2).

**Nguyên:**
- Hướng dẫn tái lập `docs/REPRODUCE.md`; chưa có.
- Script sinh `paper/numbers/operating.tex`.
- Viết `threat.tex`, `related.tex` và phần điểm vận hành trong `swap.tex`.
- Rà ẩn danh toàn bài.

**Đề nghị mốc nội bộ:** Linh và Nguyên đẩy các mục của mình trước trưa thứ Hai 07/12 để kịp ghép và gửi mentor tối cùng ngày.

---


## Bản thứ Sáu 04/12/2026: đổi hướng bài

**Hướng mới.** Bài hỏi: khi detector DINOv3 đóng băng nhận ra ảnh từ một generator chưa gặp, nó nhận ra khuôn mặt hay nhận ra kiểu lưu của file? Thiết kế đầy đủ ở `EXPERIMENTAL_DESIGN.md` (đọc mục 6–8), phần khóa ở `PREREGISTRATION.md`, phân công và lịch mới ở `PLAN.md`. Bảo chịu trách nhiệm và đã chốt các giá trị ngày 04/12; Linh và mentor đọc lại sau, mọi thay đổi sau khóa ghi vào bảng cuối `PREREGISTRATION.md`.

Tóm tắt thí nghiệm:
- **Phép thử hoán đổi:** bốn nguồn ảnh giả vốn là PNG 244 px (commercial_tools, stylegan3, StableDiffusion1.5, StableDiffusion_Inpainting), mỗi nguồn chấm bằng detector của lượt mà nó là test. Ảnh thật chính là 1.000 ảnh FFHQ. Hai yếu tố, mỗi yếu tố bốn ô: PNG hay JPEG 95 ở 244 px; 244 hay 112 px. Đo AUROC khi đổi lớp nào nhận kiểu lưu nào.
- **Can thiệp khi huấn luyện:** hai đầu học trên cùng ảnh (bản 244 và bản 112), chỉ khác trọng số: một đầu tạo liên hệ "ảnh nhỏ là ảnh giả" (0,9/0,1), một đầu cân bằng (0,5/0,5).
- Khoảng 122.000 lượt ảnh qua DINOv3, 24 lần fit. Không còn tăng cường ngẫu nhiên, nhiều seed, CLIP-L hay phép chiếu.

**Đã xong hôm nay:**
- Cột `person_cluster` trong `manifests/aiface_main.csv`: khóa người sau khi gộp ảnh gần trùng, tái tạo đúng `fold_group` của cả 23.678 ảnh thật. **Bootstrap theo cột này, không theo `identity`.** Các cột khác không đổi.
- `manifests/ffhq_prereg.csv` (1.000 ảnh) và `manifests/ffhq_dev.csv` (300 ảnh). Chỉ được thử pipeline trên `ffhq_dev.csv`.
- Đọc lại bài liên quan: Grommelt có can thiệp kích thước, BIAS-ID đã có bảng hai lớp cho JPEG, "Real Images, Fake Verdicts" không trùng thiết kế. Phần nhận đóng góp đã thu hẹp (mục 1.4 và 5 của tài liệu thiết kế).

**Những gì trong bản 30/11 dưới đây không còn dùng:**
- `aiface_balanced.csv` và `aiface_jpeg_only.csv` không dùng cho thí nghiệm v2 (vẫn dùng cho kiểm toán).
- Đoạn "File đăng ký trước" (năm phép so sánh) đã bị thay.
- Mục "Riêng cho Linh" về chuẩn hóa và chọn kích thước, chất lượng nén; mục "Riêng cho Nguyên" về ngụy trang định dạng, ArcFace và detector công khai.
- Bảng "Việc còn lại" ở cuối; việc mới ở `PLAN.md`.
- File kết quả `per_generator.csv`: thay bằng `scores.csv` và `results/swap/swap_cells.csv` (`PLAN.md`).

**Vẫn đúng:** dữ liệu trên Kaggle, cách đọc ảnh theo `reading_order`, quy ước cột manifest, các con số kiểm toán.

**Gửi Linh và Nguyên:** kéo `main` mới nhất, đọc `PLAN.md` (phần việc của mình và các mốc 04–06/12). Trước khi khóa bước hai (trưa 05/12), không tính điểm detector trên test, val của lượt 1–4 và 6, hay `ffhq_prereg.csv`.

---

## Bản ngày thứ Hai 30/11/2026

Mọi thứ dưới đây đã nằm trên `main` từ 30/11. Phần 1 tóm tắt những gì đã xong. Phần 2 là lời nhắn cho Linh và Nguyên: dùng dữ liệu thế nào, cần chú ý gì. Xem phần 04/12 ở trên để biết những gì không còn dùng.

---

## 1. Đã làm được gì

### Dữ liệu trên Kaggle

| Dataset | Nội dung | Quyền |
|---|---|---|
| `dinhbaobao/aiface-v2-raw` | 9 archive AI-Face (DCFace, Palette, SD1.5, SD Inpainting, latent_diffusion, công cụ thương mại, AttGAN, MMD_GAN, MSG_STYLE_GAN) và 2 file annotation | Private |
| `dinhbaobao/aiface-v2-raw-extra` | STARGAN, STGAN, STYLEGAN, stylegan3, VQGAN và toàn bộ 238.955 ảnh thật imdb_wiki | Private |
| `rahulbhalley/ffhq-1024x1024` | Bản FFHQ gốc, dùng thay cho thư mục `Real/FFHQ` 89 GB của AI-Face (cùng 70.000 ảnh, cùng tổng dung lượng) | Công khai |
| `dinhbaobao/facetrace-code` | Code và manifest đã commit, cho kernel chạy offline | Private |

Archive được giữ nguyên dạng zip (đổi đuôi thành `.zip.bin` để Kaggle không tự giải nén). Code đọc thẳng ảnh bên trong zip.

Nhóm đã quyết định bỏ ProGAN (97,8 GB), StyleGAN2 (18,4 GB) và phần video deepfake vì quá nặng. Bài dùng **14 generator** (ba công cụ thương mại gộp làm một) và **hai nguồn ảnh thật** (imdb_wiki, FFHQ). Như vậy bài ở giữa cấp Đầy đủ và cấp Trung bình theo mục 5 của proposal.

### Ba manifest

| File | Thiết kế | Số ảnh | Dùng cho |
|---|---|---|---|
| `manifests/aiface_main.csv` | Ảnh thật chỉ lấy từ imdb_wiki | 47.356 | **Mọi thí nghiệm chính** |
| `manifests/aiface_balanced.csv` | Cân bằng định dạng: ảnh thật trộn imdb_wiki (JPEG) và FFHQ (PNG) | 47.356 | Cách gỡ lối tắt thứ hai (Hình 1) |
| `manifests/aiface_jpeg_only.csv` | Chỉ 4 generator JPEG | 16.000 | Kiểm tra phụ |

Cả ba file đều đã được đọc và giải mã đủ trên Kaggle: 0 lỗi đọc, metadata khớp 100% (`runs/experiments/exp_0005`, `exp_0006`).

Sáu nhóm generator trong manifest chính và thiết kế cân bằng:

| Nhóm | Generator |
|---|---|
| 1 | STYLEGAN, STGAN, công cụ thương mại |
| 2 | latent_diffusion, stylegan3, VQGAN |
| 3 | AttGAN, StableDiffusion1.5 |
| 4 | MMD_GAN, StableDiffusion_Inpainting |
| 5 | DCFace, MSG_STYLE_GAN |
| 6 | Palette, STARGAN |

Lượt chia `k`: nhóm `k` làm test, nhóm `k+1` làm val (nhóm 6 thì val là nhóm 1), bốn nhóm còn lại làm train (`manifests/folds.csv`).

Đã kiểm tra:
- Mỗi nhóm có số ảnh thật bằng số ảnh AI, nên mọi tập của mọi lượt chia đều theo tỷ lệ 1:1.
- Không người nào nằm ở hai nhóm. Hai lỗi rò rỉ đã sửa:
  - StableDiffusion1.5 và StableDiffusion_Inpainting dùng chung ảnh gốc của 131 người, nên đã bỏ 131 ảnh Inpainting của những người đó.
  - IMDB-WIKI có ảnh bị gán cho hai người (ảnh chụp chung, trang trùng). Những người có chung một ảnh được tính là một người khi chia nhóm.
- Kiểm tra trùng bằng perceptual hash (ngưỡng 2 bit): không có cặp ảnh trùng nào nằm ở hai nhóm khác nhau.

### Kiểm toán metadata (`results/audit/`)

Mỗi nguồn ảnh trong AI-Face có đúng **một định dạng và một kích thước** (936.267 file đã đọc, xem `aiface_metadata_by_source.csv`):

| Nguồn | Định dạng và kích thước |
|---|---|
| Ảnh thật imdb_wiki | JPEG 244×244, chất lượng 95, 4:2:0 |
| Ảnh thật FFHQ | PNG 1024×1024 |
| STYLEGAN | JPEG 1024×1024, chất lượng 98, 4:4:4 |
| DCFace | JPEG 112×112, chất lượng 95 |
| Palette, VQGAN | JPEG 200×200, chất lượng ngẫu nhiên |
| SD1.5, SD Inpainting, công cụ thương mại, stylegan3 | PNG 244×244 |
| latent_diffusion, AttGAN, STARGAN | PNG 256×256 |
| MMD_GAN, MSG_STYLE_GAN, STGAN | PNG 160×160, không nén |

Bốn baseline chỉ dùng metadata, AUROC trung vị trên các generator test (`table1_metadata_baselines.csv`):

| Thiết lập | Đuôi file | Dung lượng | Cây kích thước | Cây toàn bộ metadata |
|---|---|---|---|---|
| AI-Face, ảnh thật imdb_wiki | 1,0 | 1,0 | 1,0 | 1,0 |
| AI-Face, cân bằng định dạng | 0,5 | 0,81 | 1,0 | 1,0 |
| AI-Face, chỉ JPEG | 0,5 | 0,06 | 1,0 | 1,0 |
| DeepFakeFace | 0,5 | 0,71 | 1,0 | 1,0 |
| ArtiFact (đối chứng âm) | 0,5 | 0,48 | 0,5 | 0,46 |

- Tái lập v1 ra đúng số cũ, kể cả nghịch lý dung lượng: AttGAN gần 1,0, Palette khoảng 0,08 (`metadata_baselines_pilot_v1.csv`).
- Cân bằng định dạng gỡ hẳn lối tắt định dạng, nhưng **lối tắt kích thước vẫn còn**. Proposal kỳ vọng thiết kế cân bằng về gần 0,5, nhưng điều đó chỉ đúng với định dạng.

### Các dataset dùng lại ảnh của nhau (đã xác nhận)

- **StableDiffusion1.5 và StableDiffusion_Inpainting của AI-Face** là vùng mặt cắt từ ảnh của DeepFakeFace: trùng 100% mã wiki, đã so bằng mắt (`results/audit/deepfakeface/`).
- **Palette và VQGAN của AI-Face** là bản sao file của ArtiFact: 4.000/4.000 ảnh trùng, cùng dung lượng và cùng chất lượng JPEG (`results/audit/artifact/`).

### File đăng ký trước

`PREREGISTRATION.md` là **bản nháp**, định nghĩa cách đo năm phép so sánh chính theo mục 6.6 của proposal. Mục "Cần nhóm quyết định trước khi khóa" liệt kê các chi tiết proposal không ghi; tôi đã điền giá trị đề xuất.

---

## 2. Gửi Linh và Nguyên

### Việc cần làm trước tiên

1. **Đổi remote rồi kéo `main` mới nhất về nhánh của mình.** GitHub đã chuyển repo sang địa chỉ mới:
   `git remote set-url origin https://github.com/Johnlrr/FaceTrace.git && git pull origin main`.
2. **Đọc `manifests/README.md`**: ý nghĩa từng cột, ba thiết kế, cách chia nhóm, cách đọc ảnh.
3. **Quyền đọc dataset trên Kaggle:** các dataset `dinhbaobao/*` là private và đã được chia sẻ cho tài khoản Kaggle của hai bạn. Nếu kernel vẫn báo không tìm thấy dataset, nhắn Bảo. FFHQ là dataset công khai, gắn trực tiếp được.
4. **Duyệt `PREREGISTRATION.md` trước 21:00 thứ Ba 01/12.** Linh điền kích thước và chất lượng nén đã chọn, Nguyên điền ngưỡng ArcFace. Ai thấy giá trị đề xuất nào chưa ổn thì nói trong nhóm trước giờ khóa.

### Cách đọc ảnh trong kernel

Gắn các dataset sau vào `dataset_sources` trong `kernel.yaml`:

| Manifest | Dataset cần gắn |
|---|---|
| `aiface_main.csv`, `aiface_jpeg_only.csv` | `dinhbaobao/aiface-v2-raw`, `dinhbaobao/aiface-v2-raw-extra`, `dinhbaobao/facetrace-code` |
| `aiface_balanced.csv` | Như trên, thêm `rahulbhalley/ffhq-1024x1024` |

```python
from src.audit.packages import PackageReader

reader = PackageReader({"raw": "/kaggle/input", "ffhq": "/kaggle/input"})
ordered = reader.reading_order(manifest)        # sắp theo vị trí trong từng file zip
data = reader.read(row.package, row.path)       # bytes gốc của file
```

- **Phải đọc theo `reading_order`.** Ổ input của Kaggle đọc ngẫu nhiên rất chậm. Đọc theo thứ tự manifest chỉ được khoảng 6 ảnh/giây và kernel bị dừng vì quá giờ. Đọc theo thứ tự trong zip, chia mỗi archive cho một process, được khoảng 42 ảnh/giây trên 4 CPU.
- Mẫu có sẵn: `kaggle_jobs/data_read_check/run.py`. Chép phần chia việc theo `archive_file` sang job trích đặc trưng.
- Mỗi process mở một `PackageReader` riêng. Không chia sẻ một reader giữa các process.
- Ảnh FFHQ và STYLEGAN là 1024×1024, nặng hơn hẳn các nguồn khác. Thiết kế cân bằng có 15.678 ảnh FFHQ (khoảng 20 GB khi đọc). Ước lượng thời gian trước khi chạy.

### Quy ước manifest khác một chút so với `PLAN.md`

- Cột định dạng tên là `true_format` (đọc từ byte đầu file), không phải `format`. Đuôi file nằm ở cột `extension`.
- Có thêm cột `package` (`raw`, `ffhq` hoặc `pilot`) để biết đọc ảnh ở đâu, và cột `design` cho biết ảnh thuộc thiết kế nào.
- Cột `seen_in_v1_test` đánh dấu STARGAN và StableDiffusion_Inpainting, hai generator nhóm đã xem kết quả test ở v1. Bài báo cáo thêm một lần bỏ hai generator này (phân tích độ nhạy).
- Kết quả vẫn ghi theo `PLAN.md`: `results/<mảng>/<thí nghiệm>/per_generator.csv` với các cột `fold, condition, detector, seed, generator, auroc, bacc, n_real, n_fake`.

### Riêng cho Linh

- **Kích thước ảnh rất khác nhau giữa các nguồn:** từ 112 (DCFace) đến 1024 (STYLEGAN, FFHQ). Chuẩn hóa bằng cách đồng bộ kích thước là bắt buộc. Phép thử rò rỉ nên kiểm tra cả lịch sử resize, không chỉ lịch sử nén.
- **Thiết kế cân bằng không gỡ được lối tắt kích thước** (cây kích thước vẫn đạt 1,0). Khi so sánh hai cách gỡ lối tắt trong Hình 1, cần lưu ý: cách cân bằng chỉ gỡ định dạng, cách chuẩn hóa gỡ cả hai.
- Khi chọn kích thước và chất lượng nén, chỉ dùng train và val, không dùng test.
- Thống kê theo generator: 14 generator, mỗi generator làm test đúng một lần qua 6 lượt chia.
- Test chéo trên DeepFakeFace: **chỉ nguồn `insight` là thật sự chưa gặp**, vì text2img và inpainting chính là nguồn của SD1.5 và SD Inpainting trong AI-Face. 1.703 ảnh thật imdb_wiki trong manifest chính cũng trùng người với DeepFakeFace. Khi có mô hình, Bảo sẽ dựng tập test chéo đã loại trùng.

### Riêng cho Nguyên

- **Ngụy trang định dạng:** mọi ảnh thật imdb_wiki đều là JPEG chất lượng 95, lấy mẫu màu 4:2:0. Lưu ảnh AI thành JPEG ở kích thước gốc với đúng thông số đó (đã ghi trong `PREREGISTRATION.md`).
- **Hiệu chỉnh ArcFace từ các cặp cùng mã nm:** IMDB-WIKI có nhãn nhiễu. Một ảnh chụp chung có thể gắn với nhiều mã nm, và cùng một bức ảnh có thể xuất hiện dưới hai mã. Nên bỏ các cặp là cùng một ảnh (pHash trong `outputs/audit/aiface_real_phash.csv.gz`, Bảo gửi nếu cần) và cân nhắc lọc mặt không khớp trước khi chốt ngưỡng.
- **Detector công khai:** Palette và VQGAN là ảnh của ArtiFact, StableDiffusion1.5 và Inpainting là ảnh của DeepFakeFace. Nếu CNNDetection hoặc UnivFD từng được huấn luyện hay đánh giá trên các dataset đó, ghi chú lại khi báo kết quả theo generator.
- Chốt ngưỡng của hai detector công khai trên tập val của từng lượt chia, như mô hình của nhóm.

### Những điều không đổi

- Manifest được coi là cố định từ bây giờ. Nếu phải sửa (ví dụ phát hiện lỗi), Bảo sẽ báo nhóm trước và ghi lý do vào commit.
- Không dùng test để chọn ngưỡng, checkpoint hay cấu hình.
- Commit không có dòng ghi công AI. Dataset và kernel trên Kaggle luôn để private.

---

## 3. Việc còn lại (bản 30/11, đã cũ; xem cập nhật 06/12 ở đầu file)

| Việc | Ai | Hạn |
|---|---|---|
| Duyệt và khóa `PREREGISTRATION.md` | Cả nhóm | 21:00 thứ Ba 01/12 |
| Test chéo trên DeepFakeFace (cần mô hình của Linh) | Bảo | Thứ Tư đến thứ Năm |
| Introduction và mục kiểm toán | Bảo | Thứ Bảy 05/12 |
| Đổi remote về `https://github.com/Johnlrr/FaceTrace.git` | Linh, Nguyên (Bảo đã đổi) | Trước lần pull tới |

Bằng chứng cho mọi con số ở trên: `results/audit/` và các bản ghi chạy Kaggle `runs/experiments/exp_0001` đến `exp_0006`.
