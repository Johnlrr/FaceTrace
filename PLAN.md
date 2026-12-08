# Kế hoạch làm việc FaceTrace v2 cho WISTP 2027 (bài đầy đủ 16 trang)

> Ngày 07/12/2026 nhóm chuyển từ bài ngắn 8 trang sang bài đầy đủ: tối đa 16 trang LNCS, không tính tài liệu tham khảo và phụ lục. Nộp ở hạng mục full paper. Các mốc "8 trang" trong lịch bên dưới là kế hoạch cũ.

Thiết kế nghiên cứu nằm trong `EXPERIMENTAL_DESIGN.md`; những gì đã khóa nằm trong `PREREGISTRATION.md`. File này chỉ trả lời ba câu hỏi: ai làm gì, làm theo thứ tự nào, và bàn giao cho nhau lúc nào. Cách dùng GPU Kaggle xem `AGENTS.md`.

> **Cập nhật 04/12/2026.** Ngày 04/12 nhóm đổi hướng sang câu hỏi "khuôn mặt hay cái file?" (phép thử hoán đổi kiểu lưu giữa hai lớp, và can thiệp vào liên hệ kích thước–nhãn khi huấn luyện). Phân công ba nhánh mô hình, bộ biến đổi né tránh, ArcFace và hai detector công khai của bản 29/11 không còn dùng; bản cũ xem trong lịch sử Git (commit `4ad21d0`).

## Tóm tắt nhanh

- Tỷ trọng công việc dự kiến tính trên cả triển khai, thí nghiệm và viết bài. Mỗi người làm trên nhánh riêng tách từ `main`. Bảo điều phối và trực tiếp chạy thí nghiệm chính.

  | Người | Tỷ trọng | Nhánh | Mảng phụ trách | Phần trong bài |
  |---|---:|---|---|---|
  | **Bảo** | **40%** | `bao` | Dữ liệu, xử lý ảnh, trích đặc trưng, fit và chấm trên Kaggle, khóa bước hai, tích hợp kết quả | Bảng 1, mở bài, kiểm toán, thiết lập, bản nháp tích hợp và nộp bài |
  | **Linh** | **30%** | `linh` | AUROC, bootstrap ghép cặp, khoảng hoán đổi, hiệu phía ảnh thật, phân tích can thiệp và độ nhạy | Hình 1, Hình 2 và Bảng 2 phần AUROC, mục hoán đổi và can thiệp |
  | **Nguyên** | **30%** | `nguyen` | Ngưỡng và điểm vận hành, kiểm tra độ đầy đủ của điểm số, script ghép kết quả và hướng dẫn tái lập | Điểm vận hành trong hình và bảng, mô hình đe dọa, bài liên quan, rà ẩn danh |

- Các mốc chung:

  | Thời điểm | Mốc |
  |---|---|
  | 16:26 thứ Sáu 04/12 | Bảo đã khóa bước một của `PREREGISTRATION.md` |
  | Sau khóa bước một, trước lần chấm chính thức | Bảo nộp một đăng ký OSF cho các phân tích chính của v2 nếu nhóm chọn dùng OSF |
  | Trưa thứ Bảy 05/12 | Khóa bước hai (mã commit script, kiểm tra kỹ thuật), rồi chấm điểm một lần |
  | 23:59 Chủ nhật 06/12 | Dừng thí nghiệm |
  | Tối thứ Hai 07/12 | Gửi bản nháp cho mentor |
  | 12:00 thứ Tư 09/12 | Nộp bài lên EDAS |

- Khối lượng: khoảng 122.000 lượt ảnh qua DINOv3 và 24 lần fit hồi quy logistic (`EXPERIMENTAL_DESIGN.md` mục 13). GPU: Kaggle RTX Pro 6000, mỗi tài khoản 30 giờ mỗi tuần.

## Đăng ký OSF (tùy chọn)

Bảo có thể nộp ngay sau khóa bước một, song song với chạy thử và trích đặc trưng. Mốc cuối để đăng ký trước là **trước khi tính điểm chính thức cho các phân tích v2 được đăng ký**. Hai bước khóa nội bộ vẫn theo `PREREGISTRATION.md`.

- Dùng mẫu **Secondary Data Preregistration** và chọn **embargo** để giữ ẩn danh khi phản biện. Nộp một hồ sơ cho phép thử hoán đổi và can thiệp khi huấn luyện. [Hướng dẫn OSF](https://help.osf.io/article/330-create-a-preregistration)
- Đính kèm bản protocol đã khóa, đã rà ẩn danh. Ghi rõ phần kiểm toán metadata đã xong, kết quả pilot v1 nhóm từng xem và số ảnh dùng lại. Giữ ảnh khuôn mặt, manifest có khóa định danh và điểm từng ảnh trong hạ tầng của nhóm.
- Lưu thời điểm nộp và mã đăng ký OSF trong hồ sơ nội bộ cùng commit khóa bước một. Nếu nộp sau khi đã chấm, ghi rõ phần nào đã chạy và thời điểm nộp thực tế.

## Quy trình làm việc với Git

Mỗi người chỉ làm trên nhánh của mình. Xong mỗi phần việc (không để quá một ngày), đưa vào `main` theo đúng thứ tự:

```bash
# một lần lúc bắt đầu
git checkout main && git pull
git checkout -b bao              # hoặc linh / nguyen
git push -u origin bao

# mỗi khi xong một phần việc
git add <file của mình> && git commit -m "audit: metadata table for AI-Face"
git pull origin main             # kéo main mới nhất về nhánh của mình (merge)
#   có conflict thì sửa, chạy lại test, rồi: git add <file> && git commit
git push                         # đẩy nhánh của mình
git checkout main && git pull && git merge bao && git push   # đưa vào main
git checkout bao                 # quay lại nhánh của mình làm tiếp
```

Phân quyền theo đầu ra để các phần việc có thể tiến hành song song.

| Người | Phạm vi phụ trách |
|---|---|
| Bảo | `src/audit/`, `src/models/`, `src/swaptest/variants.py`, `src/swaptest/heads.py`, `scripts/data_*.py`, `scripts/model_*.py`, `kaggle_jobs/data_*/`, `kaggle_jobs/model_*/`, `manifests/`, `results/audit/`, `paper/sections/intro.tex`, `paper/sections/audit.tex`, `paper/sections/setup.tex` |
| Linh | `src/swaptest/stats.py`, script thống kê và sinh Hình 1, Hình 2, Bảng 2, kết quả thống kê trong `results/swap/`, `paper/sections/swap.tex`, `paper/sections/intervention.tex` |
| Nguyên | `src/swaptest/operating.py`, `scripts/operating_*.py`, `results/operating/`, `src/swaptest/local.py`, `scripts/local_*.py`, `results/local/`, script kiểm tra điểm và ghép bảng, hướng dẫn tái lập, `paper/sections/threat.tex`, `paper/sections/related.tex` |

- File dùng chung (`requirements.txt`, `paper/main.tex`, `paper/references.bib`, `AGENTS.md`, `PLAN.md`, `EXPERIMENTAL_DESIGN.md`) được merge sớm. Báo nhóm trước khi sửa. Việc điền và sửa `PREREGISTRATION.md` theo thủ tục khóa trong chính tài liệu đó.
- Khi phần việc trên đường chạy chính đến hạn mà còn thiếu, Bảo báo nhóm rồi tiếp quản phần cần thiết trên nhánh `bao` và chạy kiểm tra theo cùng đặc tả. Quyền tiếp quản tuân theo quy tắc khóa và ghi nhận thay đổi trong `PREREGISTRATION.md`.
- Commit message không ghi AI là đồng tác giả (xem `AGENTS.md`).

## Quy ước dữ liệu chung

**Manifest ảnh:** `manifests/aiface_main.csv` (ý nghĩa từng cột ở `manifests/README.md`). Hai cột mới cần biết:
- `person_cluster`: khóa để lấy mẫu lại khi bootstrap. Không bootstrap theo `identity`.
- Hai danh sách FFHQ: `manifests/ffhq_prereg.csv` (1.000 ảnh, chỉ chấm sau khi khóa bước hai) và `manifests/ffhq_dev.csv` (300 ảnh, dùng để thử pipeline). Không bao giờ dùng FFHQ để huấn luyện.

**Tên các bản xử lý** (dùng chung trong code và file kết quả):

| Tên | Nghĩa |
|---|---|
| `orig` | File gốc |
| `png244` | Ảnh 244 px lưu PNG (với nguồn vốn là 244 px thì là file gốc) |
| `jpeg244` | Bản `png244` lưu JPEG chất lượng 95, 4:2:0, baseline |
| `png112` | Bản 244 px resize về 112 px, lưu PNG |

**Điểm theo từng ảnh** (`scores.csv`, nằm trong output Kaggle, không commit): `image_id, variant, head, fold, logit`. Đầu là `orig_head`, `fourier`, `link_head` (đầu tạo liên hệ), `balanced_head`.

**Kết quả theo ô** (`results/swap/swap_cells.csv`, commit): `head, factor, cell, fake_source, real_source, fold_group, auroc, ci_low, ci_high, apcer, bpcer, threshold, n_real, n_fake`. `factor` là `jpeg` hoặc `size`; `cell` là `same_R`, `same_F`, `benchmark`, `reversed`.

Linh và Nguyên xuất kết quả thống kê và điểm vận hành riêng. Script ghép kiểm tra khóa theo đầu, yếu tố, ô, nguồn và nhóm, rồi ghi `swap_cells.csv` từ hai đầu ra này. Bảo chạy script ghép trong lần tổng hợp chính. Script báo cáo sinh số liệu từ các đầu ra thống kê và vận hành, kể cả các đại lượng tính qua nhiều ô.

## Việc của từng người

Quy tắc chung: trước khi khóa bước hai, không ai tính điểm, AUROC, APCER hay BPCER trên test, trên val của lượt 1–4 và 6, hay trên `ffhq_prereg.csv`. Thử pipeline chỉ trên val của lượt 5 (nhóm 6) và `ffhq_dev.csv`.

### Bảo (40%) — dữ liệu, đường chạy và tích hợp

| Khi nào | Việc | Đầu ra |
|---|---|---|
| T6 04/12 (đã xong) | Cột `person_cluster`, hai danh sách FFHQ, sha256 trong `PREREGISTRATION.md` | Manifest đã commit |
| T6 04/12 tối | Chốt giao diện `scores.csv` và mẫu giả lập để cả nhóm dùng. Viết `variants.py` và chạy thử kernel RTX offline trên 1–2% dữ liệu. Trích CLS lớp cuối DINOv3 và Phổ Fourier theo `reading_order`. | Mẫu đầu vào dùng chung và kết quả chạy thử |
| T7 05/12 sáng | Trích đặc trưng toàn bộ. Hoàn tất `heads.py` và script chấm điểm cho bốn đầu trên sáu lượt theo mục 5 của `PREREGISTRATION.md`. Kiểm tra kỹ thuật trên lượt phát triển. | Cache đặc trưng, code chấm và bằng chứng kiểm tra |
| T7 05/12 trưa | Khi kiểm tra đạt và các script liên quan đã được ghi nhận, duyệt khóa bước hai. Sau khóa, chạy chấm chính thức và ghi `scores.csv`. | **Khóa bước hai**, mã lần chạy và `scores.csv` |
| CN 06/12 | Chạy script đã chốt để tổng hợp bảng kết quả. Đối chiếu Bảng 1 với đầu ra kiểm toán và tích hợp hình, bảng vào bản nháp. | `swap_cells.csv`, Bảng 1 và bản nháp tích hợp |

### Linh (30%) — thống kê và kết quả chính

| Khi nào | Việc | Đầu ra |
|---|---|---|
| T6 04/12 tối – T7 05/12 sáng | Viết `stats.py` theo mục 6–8 của `PREREGISTRATION.md`. Tính AUROC, bootstrap ghép cặp, khoảng hoán đổi, hiệu phía ảnh thật, kết quả can thiệp và dòng độ nhạy. Dùng `person_cluster` cho các ảnh trong manifest AI-Face và thử trước trên điểm giả lập. | Script thống kê đã kiểm tra, sẵn sàng để khóa bước hai |
| T7 05/12 sau khóa – CN 06/12 | Tạo kết quả thống kê từ `scores.csv`. Rà kết quả từng nhóm và các quy tắc kết luận. Sinh Hình 1 và phần AUROC của Hình 2, Bảng 2 theo kế hoạch báo cáo. | Bảng thống kê riêng, đại lượng so sánh và hình, bảng |

### Nguyên (30%) — điểm vận hành và khả năng tái lập

| Khi nào | Việc | Đầu ra |
|---|---|---|
| T6 04/12 – T7 05/12 sáng | Viết `operating.py` để tính ngưỡng theo mục 5 của `PREREGISTRATION.md`, APCER, BPCER, độ dịch điểm và số ảnh đổi quyết định. Kiểm tra tính duy nhất và độ đầy đủ của điểm theo ảnh, bản xử lý, đầu và lượt. Thử script ghép trên bảng giả lập và đối chiếu chỉ số trên tập phát triển. | Script điểm vận hành, kiểm tra đầu vào và ghép bảng, sẵn sàng để khóa bước hai |
| T7 05/12 sau khóa – CN 06/12 | Xuất bảng điểm vận hành riêng. Đối chiếu bảng đã ghép với các đầu ra thành phần. Viết hướng dẫn chạy lại từ code, manifest và đầu ra đã lưu. | Bảng điểm vận hành, kết quả đối chiếu và hướng dẫn tái lập |

**Đầu Local (khám phá, thêm ngày 05/12).** Đặc tả và quy tắc nằm ở mục 12 của `PREREGISTRATION.md`; phần dưới là cách làm.

| Khi nào | Việc | Đầu ra |
|---|---|---|
| T7 05/12 | Dùng đặc trưng patch đã gộp sẵn do Bảo trích (`local.npy`: trung bình, max, top-8, top-32, attention của CLS lên patch; dòng khớp `index.csv.gz`). Nghiên cứu và chọn cách attention pooling: dùng attention của CLS như đã trích, hoặc một lớp attention học được. Nếu cần patch token đầy đủ thì báo Bảo để trích thêm. Fit đầu Local trên file gốc theo cùng quy ước với đầu gốc (`src/swaptest/heads.py`). | `src/swaptest/local.py`, `scripts/local_*.py` |
| T7 05/12 | Chọn cách gộp **chỉ trên dữ liệu phát triển** theo tiêu chí ở mục 12: AUROC trung bình ba ô cùng kiểu trên `ffhq_dev` với STARGAN, ở lượt 5. Không nhìn khoảng hoán đổi khi chọn. Ghi cách đã chọn và bảng so sánh vào mục 12 trước khi chấm lượt 1–4. | `results/local/pooling_selection.csv`, dòng ghi trong mục 12 |
| Sau khi ghi lựa chọn | Chấm một lần trên các ô của phép thử hoán đổi, ghi `scores_local.csv`. Linh chạy cùng script thống kê với đầu `local_head`. Kết quả được báo trong bài dù theo chiều nào. | `scores_local.csv`, bảng thống kê Local |

## Các điểm bàn giao

| Mốc | Đầu ra | Cách phối hợp |
|---|---|---|
| Tối T6 04/12 | Giao diện điểm theo ảnh và mẫu giả lập | Linh và Nguyên bắt đầu từ schema trong kế hoạch. Bảo triển khai kernel song song. |
| Trưa T7 05/12 | Kết quả kiểm tra, thời gian chạy và mã commit cần để khóa bước hai | Bảo tập hợp và tự chạy các kiểm tra cần thiết. Nếu một phần code còn thiếu, Bảo tiếp quản phần đó. Khóa bước hai khi đủ bằng chứng. |
| Sau khóa bước hai | `scores.csv` từ lần chấm chính thức | Bảo chạy và chia sẻ đầu ra. Linh và Nguyên dùng cùng bản điểm đã kiểm tra để sinh hai bảng thành phần. |
| Trước 23:59 CN 06/12 | `swap_cells.csv` và hình, bảng trên `main` | Bảo chạy ghép và tích hợp đầu ra. Nếu thiếu thời gian, áp dụng thứ tự ưu tiên ở mục 14 của tài liệu thiết kế. |

## Viết bài (thứ Bảy 05/12 – thứ Tư 09/12)

| Ngày | Bảo | Linh | Nguyên |
|---|---|---|---|
| T7 05/12 | Dựng `paper/main.tex`, viết mở bài, kiểm toán và thiết lập | Viết phần phương pháp hoán đổi và can thiệp | Viết mô hình đe dọa và bài liên quan |
| CN 06/12 | Tích hợp các mục và đầu ra vào bản nháp | Viết phần kết quả hoán đổi và can thiệp, sinh macro cho số liệu chính | Tích hợp phần điểm vận hành, sinh macro và chuẩn bị hướng dẫn tái lập |
| T2 07/12 | Viết thảo luận, giới hạn, kết luận và **gửi mentor tối** | Đọc chéo phần phương pháp và rà số liệu trong bản nháp | Đọc chéo phần thiết lập, rà tài liệu tham khảo và link ẩn danh |
| T3 08/12 | Tích hợp góp ý mentor, kiểm tra đủ nội dung trong 8 trang và khai báo dùng AI | Đối chiếu số liệu bản cuối với đầu ra đã khóa | Rà ẩn danh, tài liệu tham khảo và hướng dẫn tái lập bản cuối |
| T4 09/12 | **Nộp lên EDAS trước 12:00** | | |

Tác giả tự viết bài và tự kiểm tra từng trích dẫn. Theo CFP của WISTP, AI chỉ được dùng để sửa ngôn ngữ và hỗ trợ code. Phần bài liên quan phải dùng mô tả đã kiểm tra lại ở mục 5 của `EXPERIMENTAL_DESIGN.md` (Grommelt có can thiệp kích thước; BIAS-ID đã có bảng hai lớp cho JPEG).

## Việc chuẩn bị chung (tối 29/11)

- Mỗi người thêm token Kaggle của mình: `.venv/bin/python -m tools.kaggle accounts add <user> --token-file <file>`.
- Trên web Kaggle, tham gia competition `generalist-gaming-agent` và chấp nhận luật. Thiếu bước này thì không dùng được RTX Pro 6000.
- Dataset Kaggle để private, chia sẻ cho tài khoản của hai người còn lại.
- Đọc `AGENTS.md` mục "Chuẩn bị input offline", và chạy thử `kaggle_jobs/rtx_probe/` trên tài khoản của mình.
- Việc chuẩn bị này đã làm từ 29/11; chỉ cần lặp lại nếu đổi tài khoản.
