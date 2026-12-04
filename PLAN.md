# Kế hoạch làm việc FaceTrace v2 cho WISTP 2027 (bài ngắn 8 trang)

Thiết kế nghiên cứu nằm trong `EXPERIMENTAL_DESIGN.md`; những gì đã khóa nằm trong `PREREGISTRATION.md`. File này chỉ trả lời ba câu hỏi: ai làm gì, làm theo thứ tự nào, và bàn giao cho nhau lúc nào. Cách dùng GPU Kaggle xem `AGENTS.md`.

> **Cập nhật 04/12/2026.** Ngày 04/12 nhóm đổi hướng sang câu hỏi "khuôn mặt hay cái file?" (phép thử hoán đổi kiểu lưu giữa hai lớp, và can thiệp vào liên hệ kích thước–nhãn khi huấn luyện). Phân công ba nhánh mô hình, bộ biến đổi né tránh, ArcFace và hai detector công khai của bản 29/11 không còn dùng; bản cũ xem trong lịch sử Git (commit `4ad21d0`).

## Tóm tắt nhanh

- Ba người làm ba mảng song song, mỗi người một nhánh riêng tách từ `main`:

  | Người | Nhánh | Mảng phụ trách | Phần trong bài |
  |---|---|---|---|
  | **Bảo** | `bao` | Dữ liệu, các bản xử lý ảnh (PNG/JPEG 244, 244/112), thống kê bootstrap, bảng kiểm toán | Bảng 1, mở bài, mục kiểm toán, mục thiết lập |
  | **Linh** | `linh` | Trích đặc trưng DINOv3 và Phổ Fourier trên RTX, ba đầu hồi quy logistic, script chấm điểm | Hình 2, Bảng 2, mục phép thử hoán đổi và mục can thiệp |
  | **Nguyên** | `nguyen` | Ngưỡng, APCER và BPCER ở các ô, độ dịch điểm và số ảnh đổi quyết định, mô hình đe dọa | Phần điểm vận hành trong Hình 2 và Bảng 2, mục mô hình đe dọa, bài liên quan |

- Các mốc chung:

  | Thời điểm | Mốc |
  |---|---|
  | Tối thứ Sáu 04/12 | Khóa bước một của `PREREGISTRATION.md` |
  | Trưa thứ Bảy 05/12 | Khóa bước hai (mã commit script, kiểm tra kỹ thuật), rồi chấm điểm một lần |
  | 23:59 Chủ nhật 06/12 | Dừng thí nghiệm |
  | Tối thứ Hai 07/12 | Gửi bản nháp cho mentor |
  | 12:00 thứ Tư 09/12 | Nộp bài lên EDAS |

- Khối lượng: khoảng 122.000 lượt ảnh qua DINOv3 và 24 lần fit hồi quy logistic (`EXPERIMENTAL_DESIGN.md` mục 13). GPU: Kaggle RTX Pro 6000, mỗi tài khoản 30 giờ mỗi tuần.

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

Để ít conflict nhất, **mỗi người chỉ sửa thư mục của mình**:

| Người | Được sửa | Không sửa |
|---|---|---|
| Bảo | `src/audit/`, `src/swaptest/variants.py`, `src/swaptest/stats.py`, `scripts/data_*.py`, `kaggle_jobs/data_*/`, `manifests/`, `results/audit/`, `paper/sections/intro.tex`, `paper/sections/audit.tex`, `paper/sections/setup.tex` | Code của Linh và Nguyên |
| Linh | `src/models/`, `src/swaptest/heads.py`, `scripts/model_*.py`, `kaggle_jobs/model_*/`, `results/swap/`, `paper/sections/swap.tex`, `paper/sections/intervention.tex` | Code của Bảo và Nguyên |
| Nguyên | `src/swaptest/operating.py`, `scripts/operating_*.py`, `results/operating/`, `paper/sections/threat.tex`, `paper/sections/related.tex` | Code của Bảo và Linh |

- File dùng chung (`requirements.txt`, `paper/main.tex`, `paper/references.bib`, `AGENTS.md`, `PLAN.md`, `EXPERIMENTAL_DESIGN.md`): sửa nhỏ, merge sớm, báo trong nhóm chat trước khi sửa. `PREREGISTRATION.md` sau khi khóa chỉ được thêm dòng vào bảng "Thay đổi sau khi khóa".
- Cần đổi code của người khác thì nhắn người đó sửa, không tự sửa.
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

Script sinh bảng và hình của bài chỉ đọc `swap_cells.csv` và `scores.csv`. Mọi con số trong bài sinh tự động, không chép tay.

## Việc của từng người

Quy tắc chung: trước khi khóa bước hai, không ai tính điểm, AUROC, APCER hay BPCER trên test, trên val của lượt 1–4 và 6, hay trên `ffhq_prereg.csv`. Thử pipeline chỉ trên val của lượt 5 (nhóm 6) và `ffhq_dev.csv`.

### Bảo: dữ liệu, các bản xử lý, thống kê

| Khi nào | Việc | Bàn giao |
|---|---|---|
| T6 04/12 (đã xong) | Cột `person_cluster`, hai danh sách FFHQ, sha256 trong `PREREGISTRATION.md` | Manifest đã commit |
| T6 04/12 tối | `src/swaptest/variants.py`: sinh `png244`, `jpeg244`, `png112` theo đặc tả mục 3 của `PREREGISTRATION.md`; kiểm tra bảng lượng tử và kích thước. **Khóa bước một** | **22:00: `variants.py`** cho Linh |
| T7 05/12 sáng | `src/swaptest/stats.py`: AUROC, bootstrap ghép cặp theo `person_cluster`, khoảng hoán đổi, hiệu phía ảnh thật, quy tắc kết luận mục 6.3 và 7.2. Thử trên dữ liệu giả lập | Script thống kê |
| T7 05/12 trưa | Điền bước hai của `PREREGISTRATION.md` cùng Linh, khóa | **Khóa bước hai** |
| CN 06/12 | Chạy thống kê một lần trên `scores.csv`, sinh `swap_cells.csv`, Bảng 1 | `results/swap/` |

### Linh: đặc trưng, ba đầu, chấm điểm

| Khi nào | Việc | Bàn giao |
|---|---|---|
| T6 04/12 tối | Kernel RTX offline: đọc manifest theo `reading_order`, gọi `variants.py`, trích CLS lớp cuối DINOv3 và Phổ Fourier. Chạy thử 1–2% để đo thời gian | Đường chạy RTX |
| T7 05/12 sáng | Trích đặc trưng toàn bộ (mục 13 của tài liệu thiết kế). Kiểm tra kỹ thuật trên lượt 5 và `ffhq_dev.csv` | Đặc trưng trên Kaggle |
| T7 05/12 | `src/swaptest/heads.py`: fit bốn đầu cho sáu lượt (C = 1, trọng số theo mục 5 của `PREREGISTRATION.md`), chốt ngưỡng trên val. Script chấm điểm ghi `scores.csv` | **Sau khóa bước hai: `scores.csv`** cho Bảo và Nguyên |
| CN 06/12 | Hình 2, Bảng 2 từ `swap_cells.csv` | Hình, bảng |

### Nguyên: điểm vận hành và mô hình đe dọa

| Khi nào | Việc | Bàn giao |
|---|---|---|
| T6 04/12 – T7 05/12 | `src/swaptest/operating.py`: APCER, BPCER ở ngưỡng đã chốt cho từng ô; độ dịch điểm trên ảnh thật và ảnh giả; số ảnh đổi quyết định theo từng chiều. Thử trên `ffhq_dev.csv` và val của lượt 5 | Script điểm vận hành |
| CN 06/12 | Chạy một lần trên `scores.csv`, ghi vào `swap_cells.csv` | Cột `apcer`, `bpcer`, `threshold` |
| T6–CN | Bản nháp mục mô hình đe dọa (`EXPERIMENTAL_DESIGN.md` mục 6.3) và bài liên quan (mục 5) | Hai mục bài |

## Các điểm bàn giao

| Mốc | Từ | Đến | Nội dung | Nếu trễ |
|---|---|---|---|---|
| 22:00 T6 04/12 | Bảo | Linh | `variants.py` | Linh viết tạm theo đặc tả và đối chiếu sau |
| Trưa T7 05/12 | Linh | Bảo | Kết quả kiểm tra kỹ thuật, thời gian chạy, mã commit script | Lùi khóa bước hai, không chấm trước khi khóa |
| Sau khóa bước hai | Linh | Bảo, Nguyên | `scores.csv` | Bảo và Nguyên chạy thử trên dữ liệu của lượt 5 |
| 23:59 CN 06/12 | Cả ba | Cả nhóm | `swap_cells.csv` và mọi hình, bảng đã ở trên `main` | Phần nào thiếu thì ghi vào giới hạn; cắt theo thứ tự ở mục 14 của tài liệu thiết kế |

## Viết bài (thứ Bảy 05/12 – thứ Tư 09/12)

| Ngày | Bảo | Linh | Nguyên |
|---|---|---|---|
| T7 05/12 | Mở bài, mục kiểm toán, thiết lập; dựng `paper/main.tex` | (đang chạy thí nghiệm) | Mô hình đe dọa, bài liên quan |
| CN 06/12 | Đọc chéo bài của Nguyên | Mục phép thử hoán đổi, mục can thiệp | Đọc chéo bài của Bảo |
| T2 07/12 | Thảo luận, giới hạn, kết luận; **gửi mentor tối** | Đưa mọi con số vào macro sinh từ file kết quả | Đọc chéo bài của Linh |
| T3 08/12 | Sửa theo góp ý mentor; kiểm tra ẩn danh, đúng 8 trang, khai báo dùng AI | Rà lại số liệu trong bài | Rà lại tài liệu tham khảo |
| T4 09/12 | **Nộp lên EDAS trước 12:00** | | |

Tác giả tự viết bài và tự kiểm tra từng trích dẫn. Theo CFP của WISTP, AI chỉ được dùng để sửa ngôn ngữ và hỗ trợ code. Phần bài liên quan phải dùng mô tả đã kiểm tra lại ở mục 5 của `EXPERIMENTAL_DESIGN.md` (Grommelt có can thiệp kích thước; BIAS-ID đã có bảng hai lớp cho JPEG).

## Việc chuẩn bị chung (tối 29/11)

- Mỗi người thêm token Kaggle của mình: `.venv/bin/python -m tools.kaggle accounts add <user> --token-file <file>`.
- Trên web Kaggle, tham gia competition `generalist-gaming-agent` và chấp nhận luật. Thiếu bước này thì không dùng được RTX Pro 6000.
- Dataset Kaggle để private, chia sẻ cho tài khoản của hai người còn lại.
- Đọc `AGENTS.md` mục "Chuẩn bị input offline", và chạy thử `kaggle_jobs/rtx_probe/` trên tài khoản của mình.
- Việc chuẩn bị này đã làm từ 29/11; chỉ cần lặp lại nếu đổi tài khoản.
