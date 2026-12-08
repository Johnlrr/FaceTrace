# Việc còn lại cho bản nháp (gửi mentor tối thứ Hai 07/12)

Kết quả chuẩn để trích vào bài được liệt kê ở `results/swap/README.md`. Số liệu đưa vào bài qua macro sinh tự động trong `paper/numbers/`, không gõ số bằng tay.

## Bảo — bản nháp ngày 06/12/2026, chờ tác giả kiểm duyệt

- [x] Soạn tiêu đề, tóm tắt và các mục mở bài, thiết lập (kể cả chỉ số), kiểm toán/Bảng 1, thảo luận/Local, giới hạn và kết luận. Đây là bản nháp cần duyệt, chưa phải bản sẵn sàng nộp.
- [x] Tạo `scripts/paper_bao_numbers.py`: chạy `.venv/bin/python scripts/paper_bao_numbers.py` từ repo để sinh `paper/numbers/bao.tex`, `audit_rows.tex`, `bao_provenance.json`. Dùng `--check` để kiểm tra số liệu và hash nguồn còn khớp. Không fit, chấm hay bootstrap lại.
- [x] Bảng 1: năm thiết lập, bốn baseline, trung vị AUROC test theo nguồn; số nguồn ở nhãn dòng. Giữ số tối thiểu trong phần văn bản và provenance để tránh đọc trung vị 1,000 thành mọi nguồn đều hoàn hảo. Bảng phụ dùng đúng split của từng kiểm toán.
- [x] Kiểm tra kỹ thuật bản nháp: chín test cho chọn nguồn, mức khoảng tin cậy, bảng kiểm toán, thay đổi nhãn Fourier và từ chối đầu vào thiếu/trùng/sai kết luận/sai khoảng; kiểm tra macro sinh lại khớp. PDF biên dịch được, đã xem bố cục các phần Bảo; trường tác giả trong metadata rỗng. Các TODO còn tên người phụ trách chỉ dùng để duyệt nội bộ, phải xóa trước khi nộp.
- [x] Bảo đã đối chiếu từng câu có số liệu hoặc khẳng định với kết quả gốc, theo phản hồi trong phiên ngày 06/12. Hai lỗi nhận định/phạm vi báo cáo được sửa như ghi dưới đây.
- [ ] Duyệt từng trích dẫn với bài gốc và duyệt lại câu chữ cuối cùng.
- [ ] Đọc lại thảo luận và tóm tắt khi Linh xong phần hoán đổi/can thiệp; thống nhất tên đầu và cách trình bày ngưỡng với Nguyên.
- [ ] Tạo link OSF **view-only có bật ẩn danh** từ đăng ký embargo `fb4kx`; thay TODO trong thiết lập. Không đưa mã đăng ký hay link tài khoản công khai vào PDF phản biện. Kiểm tra link bằng cửa sổ chưa đăng nhập.
- [ ] Kiểm tra tài khoản EDAS của **Đinh Bảo Bảo, Nguyễn Thị Khánh Linh, Trần Tất Nguyên**, email và thông tin tác giả trong phiên đăng nhập. Chưa đăng nhập hay xác minh tài khoản nào.
- [ ] Kiểm tra trực tiếp [trang nộp EDAS](https://edas.info/newPaper.php?c=35773) xem có bước/hạn đăng ký tóm tắt riêng. Ngày 06/12, công cụ web không truy cập được trang này. [Lịch công khai](https://wistp2027.roc.cnam.fr/?page_id=74) chỉ ghi hạn nộp bài 09/12/2026 23:59 AoE, chưa thấy hạn tóm tắt riêng; không suy ra EDAS chắc chắn không có. Hạn chính thức tương ứng **18:59 ngày 10/12 giờ Việt Nam/Bangkok**; giữ mốc nội bộ trước 12:00 ngày 09/12.
- [x] Khai báo GenAI (07/12, Bảo chốt): tác giả tự viết bài; GenAI chỉ dùng sửa câu chữ và hỗ trợ code thông thường (script sinh macro số liệu). Theo [hướng dẫn WISTP](https://wistp2027.roc.cnam.fr/?page_id=12), mục “Ethics and use of AI”, mọi việc dùng ngoài sửa ngôn ngữ phải khai ở cuối bài, nên giữ đoạn ngắn trong `sections/disclosure.tex`, mở đầu bằng “The authors wrote the manuscript.” Khi ghép PR #15 và #16, giữ bản này.
- [x] Độ dài (08/12): bài chuyển sang hạng mục Full paper, tối đa 16 trang LNCS không tính tài liệu tham khảo và phụ lục. Thân bài hiện dừng ở trang 16, tài liệu tham khảo bắt đầu trang 17: đã chạm giới hạn, thêm nội dung thì phải cắt chỗ khác.

### Sửa theo phản hồi kiểm duyệt ngày 06/12

- Đã rút gọn khai báo công cụ hỗ trợ và trách nhiệm tác giả; bỏ danh sách từng mục và lời bình về chính sách trong PDF.
- Đã thu hẹp câu giữ nguyên nhãn trong thảo luận: chỉ đầu gốc (khoảng hoán đổi/hiệu phía ảnh thật) và can thiệp (giảm độ nhạy/giữ khả năng phát hiện). Hai ngoại lệ Fourier được nêu rõ trong phần kết quả hoán đổi.
- Đã thêm một đoạn Fourier vào `sections/swap.tex` và macro từ bảng chuẩn: kích thước/FFHQ có khoảng hoán đổi −0,009, nhãn `small_net_difference`, và hiệu phía ảnh thật −0,079, nhãn `reverse`; cả hai thành `inconclusive` dưới phép lọc độ nhạy kết hợp. Không diễn giải khoảng hoán đổi ròng nhỏ là không phụ thuộc kiểu lưu.
- Đã cắt các đoạn lặp trong mở bài, thiết lập, kiểm toán và thảo luận; giữ nguyên cỡ chữ, lề và định dạng LNCS. Cần đo lại sau khi Linh/Nguyên ghép đủ nội dung, không coi bản còn TODO là đã đạt giới hạn trang bản cuối.
- Đã đổi Karras sang bản CVPR 2019, trang 4401–4410. Link OSF ẩn danh vẫn cần Bảo cung cấp.

### Nguồn đối chiếu cho trích dẫn của phần Bảo

Đối chiếu ngày 06/12/2026; bản thảo dùng diễn giải ngắn, không sao chép nội dung nguồn.

| Khóa BibTeX | Nguồn gốc đã kiểm tra | Dùng cho |
|---|---|---|
| `lin2025aiface` | [Bài gốc](https://arxiv.org/abs/2406.00783), [CVPR/DOI qua DBLP](https://dblp.org/rec/conf/cvpr/LinSWWH25.html) | AI-Face, nguồn dữ liệu |
| `grommelt2024fake` | [Toàn văn v2](https://arxiv.org/html/2403.17608v2), đặc biệt mục 3 và 4.2 | Thiên lệch JPEG và kích thước đã được biết; không nhận là đóng góp mới |
| `ricker2026biasid` | [Toàn văn v2](https://arxiv.org/html/2605.31153v2), mục “Illustrative Example”, Hình 1 | Đã có bảng hai lớp theo JPEG; phân biệt bias và robustness |
| `huang2025rethinking` | [Bản gốc](https://arxiv.org/abs/2511.22471), abstract | Động lực kiểm tra detector DINOv3 đóng băng; không dùng cho so sánh định lượng |
| `simeoni2025dinov3` | [Bản gốc DINOv3](https://arxiv.org/abs/2508.10104) | Nguồn backbone |
| `rothe2018age` | [Trang IMDB-WIKI của tác giả](https://data.vision.ee.ethz.ch/cvl/rrothe/imdb-wiki/), mục Citation | Nguồn ảnh thật, thông tin thư mục theo mẫu tác giả |
| `karras2019style` | [Bản CVPR 2019](https://openaccess.thecvf.com/content_CVPR_2019/html/Karras_A_Style-Based_Generator_Architecture_for_Generative_Adversarial_Networks_CVPR_2019_paper.html), trang 4401–4410 | FFHQ; không dùng làm nguồn cho cấu hình StyleGAN3 |
| `song2023deepfakeface` | [Bản gốc](https://arxiv.org/abs/2309.02218) | Nguồn DeepFakeFace cho kiểm toán phụ |
| `rahman2023artifact` | [Bản gốc](https://arxiv.org/abs/2302.11970) | Nguồn ArtiFact cho kiểm toán phụ |

## Linh (@khanhlinh-jnf)

- [x] Dựng Hình 1 bằng `scripts/swap_diagram.py`: hai ma trận bốn ô cho JPEG/kích thước, một biểu tượng khuôn mặt vector, lưu PDF/SVG/PNG và manifest ở `results/swap/figures/`; đã nạp PDF và caption vào `swap.tex`. Cách dựng lại ở `docs/SWAP_DIAGRAM.md`.
- [x] Script `scripts/swap_macros.py` sinh `paper/numbers/swap.tex` và `swap_provenance.json` từ các bảng chuẩn trong `results/swap/` (AUROC, khoảng hoán đổi, hiệu hai phía, can thiệp và độ nhạy). Chạy lại với `--check` để đối chiếu output và nguồn; cách đặt tên ở `docs/SWAP_MACROS.md`.
- [x] Hoàn thành `paper/sections/swap.tex` (thiết kế và kết quả hoán đổi, caption Hình 1/2) và `paper/sections/intervention.tex` (can thiệp và Bảng 2 FFHQ).
- [x] Giữ nguyên đoạn Fourier của Bảo trong mạch kết quả và các macro `BaoFourierSize*`/`BaoSensitivityFourierSize*`; giữ hai kết quả chính và hai nhãn đổi thành chưa kết luận dưới phép lọc kết hợp.
- [x] Linh đã kiểm tra lại toàn bộ phần hoán đổi và can thiệp; nguồn đối chiếu ở `docs/LINH_DRAFT_REVIEW.md`.
- [x] Rút Bảng 2 theo review ngày 07/12: một dòng mỗi nguồn, đủ ba đầu, báo khoảng hoán đổi có dấu từ macro đã lưu. Phụ lục `paper/supplement.tex` giữ đủ AUROC bốn ô và các khoảng 95%; đã ghép thử PR #16, giảm khoảng 0,62 trang.
- [x] Bảng đầy đủ (S1–S4) đặt thành phụ lục sau tài liệu tham khảo (`sections/appendix.tex`), vì OSF đang tắt tạo dự án và EDAS chỉ có một ô tải bản thảo (07/12). Phần nội dung vẫn kết thúc ở trang 8. `supplement.tex` và `results/swap/figures/table2_supplement.pdf` không còn dùng khi nộp.
- [x] Đã đo và rà bản tích hợp `e944bb2` sau khi ghép phần Nguyên: 8 trang nội dung, 1 trang tài liệu tham khảo, 3 trang phụ lục; PDF không có TODO hiển thị, tràn dòng hoặc tham chiếu thiếu, Author metadata rỗng. Qua 67 test của các bộ macro, hàng bảng và sơ đồ.

## Nguyên (@nguyentrann0703)

- [x] Hướng dẫn tái lập: chạy lại từ code, manifest và đầu ra đã lưu (`docs/REPRODUCE.md`, đã merge ở PR #11).
- [x] Script sinh `paper/numbers/operating.tex` từ `results/swap/operating_cells.csv`, `thresholds.csv`, `score_shifts.csv` (`scripts/operating_macros.py`, nguồn ở PR #10 và script/macro đã merge ở PR #11; đối chiếu bằng `--check`).
- [x] Soạn bản nháp `paper/sections/threat.tex`, `paper/sections/related.tex` (đo $0,570 \le 0,60$ trang; gồm 6 khóa đã chốt: bổ sung `rajan2025staypositive` và `zhou2026simplicity` vào `paper/references.bib` theo phê duyệt của tác giả từ bản ghi arXiv/PMLR; bỏ `Forensic Twins` và không lặp `simeoni2025dinov3`; đã chỉnh lại hai câu `rajan2025staypositive` và `zhou2026simplicity` theo góp ý PR #16 của Bảo) và phần điểm vận hành trong `paper/sections/swap.tex` (đo $\le 0,30$ trang) để duyệt khoa học và chính sách GenAI trước khi nộp; giữ nguyên `paper/sections/disclosure.tex` khớp `main` theo quyết định của Bảo ở PR #15/#16; xem bảng đối chiếu nguồn, công thức dấu và đo độ dài tại `docs/NGUYEN_DRAFT_REVIEW.md`.
- [ ] Tác giả tự duyệt câu chữ cuối cùng, rà tính tương thích chính sách GenAI của WISTP 2027, đo lại giới hạn 16 trang của bài đầy đủ (thân bài và khai báo dùng AI, không tính tài liệu tham khảo và phụ lục), và rà ẩn danh toàn bài cùng link OSF view-only ẩn danh trước khi nộp (toàn văn HTML của `huang2025rethinking`, `rajan2025staypositive`, và `zhou2026simplicity` đã đối chiếu trực tiếp ngày 07/12/2026 trong `docs/NGUYEN_DRAFT_REVIEW.md`).

- [x] Công bố có trách nhiệm (quy định đạo đức WISTP): ngày 08/12/2026 Bảo đã email cho tác giả NPR (tanchuangchuang@bjtu.edu.cn), UnivFD (uojha@usf.edu, yuhli@adobe.com, yongjaelee@cs.wisc.edu) và Simplicity Prevails (shahur@email.ncu.edu.cn; địa chỉ SZU in trên bài bị trả về, đã gửi lại tới 2450042008@mails.szu.edu.cn theo model card Hugging Face). Mục Ethics đã ghi một câu, không nêu tên người nhận.
- [ ] Trước khi nộp: đặt `\todofalse` trong `main.tex`; chỉ nộp `main.pdf` (phụ lục đã gồm mọi bảng khoảng tin cậy, kể cả bảng khám phá); kiểm tra lại metadata PDF trống tác giả.
- [ ] Linh và Nguyên duyệt các phần Bảo viết lại theo định vị bảo mật ngày 07–08/12: mô hình đe dọa (`threat.tex`), công trình liên quan (`related.tex`), mục 8–9 mới (`prevalence.tex`, `defense.tex`), mở bài, tóm tắt, thảo luận.
