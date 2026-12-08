# Đăng ký trước: FaceTrace v2 — khuôn mặt hay cái file?

> **Trạng thái: bước một đã khóa lúc 16:26 ngày 04/12/2026 (giờ Việt Nam), commit `6a161f8`. Bước hai đã khóa lúc 22:51 ngày 05/12/2026, commit `ddbcd7c`.**
>
> Bản này thay cho bản nháp ba kiểm định (kiểm định ảnh thật, kiểm định ngụy trang, kiểm định phép chiếu), xem commit `4ad21d0`. Bản đó chưa từng được khóa và không còn hiệu lực. Lý do đổi nằm ở mục 15 và 19 của tài liệu thiết kế.

Thiết kế đầy đủ và lý do của từng lựa chọn nằm ở `EXPERIMENTAL_DESIGN.md` (dưới đây gọi là **tài liệu thiết kế**). File này chỉ ghi lại những gì được khóa: câu hỏi, dữ liệu, phép xử lý, detector, đại lượng và quy tắc kết luận, để không ai phải chọn cách đo sau khi đã thấy kết quả. Nếu hai file khác nhau ở một điểm đã khóa, file này là chuẩn.

## Cách khóa

| Bước | Thời điểm (đề xuất) | Khóa những gì |
|---|---|---|
| Một | Tối 04/12/2026 | Mục 1–8 và 10 của file này |
| Hai | Trưa 05/12/2026 | Mục 9: mã commit và đường dẫn script, phiên bản thư viện, kết quả kiểm tra kỹ thuật |

Thủ tục cho mỗi bước:
1. Người chịu trách nhiệm (Bảo) duyệt. Ở bước một, các quyết định nằm ở mục "Quyết định trước khi khóa bước một".
2. Commit file này cùng tài liệu thiết kế và code liên quan. Sau đó ghi giờ khóa (giờ Việt Nam) và mã commit vừa tạo vào bảng ở mục 11, trong một commit tiếp theo.
3. Sau khi khóa, không sửa phần đã khóa. Mọi thay đổi ghi vào mục 12, kèm lý do và thời điểm; phần bị đổi chuyển thành khám phá.

**Không tính điểm, AUROC, APCER hay BPCER của bất kỳ detector nào trên ảnh test, ảnh val của lượt 1–4 và 6, hay tập FFHQ đăng ký trước cho đến khi khóa bước hai.**

## Quyết định trước khi khóa bước một (04/12/2026)

Bảo chịu trách nhiệm thiết kế và quyết các điểm dưới đây ngày 04/12. Linh và mentor sẽ đọc lại sau; nếu họ đổi điểm nào sau khi khóa, thay đổi được ghi ở mục 12.

1. **Hướng nghiên cứu:** "khuôn mặt hay cái file?", thay cho thiết kế 02/12.
2. **Lịch:** khóa bước một tối 04/12, bước hai trưa 05/12, dừng thí nghiệm 23:59 ngày 06/12.
3. **Giá trị:** giữ nguyên như đã ghi ở các mục dưới:
   - C = 1 cố định cho mọi hồi quy logistic;
   - JPEG chất lượng 95, 4:2:0, baseline cho yếu tố JPEG; 112 px cho yếu tố kích thước;
   - trọng số 0,9/0,1 cho đầu tạo liên hệ;
   - ngưỡng 0,05 AUROC cho khoảng hoán đổi; biên ±0,05 cho "chênh lệch ròng nhỏ"; biên −0,02 cho giữ khả năng phát hiện, xét trên cận dưới khoảng 95% một phía; ít nhất 3/4 nhóm cùng dấu;
   - bootstrap 2.000 lần, seed 2026.
4. **Lý do chọn 0,05 AUROC** (theo độ chính xác đo): nguồn ảnh giả nhỏ nhất là commercial_tools với 809 ảnh, ảnh thật là 1.000 ảnh FFHQ. Theo công thức Hanley–McNeil, sai số chuẩn của một AUROC là khoảng 0,0078 khi AUROC bằng 0,90 và 0,0117 khi AUROC bằng 0,75. Nửa độ rộng khoảng 95% tương ứng là khoảng 0,015 và 0,023. Ngưỡng 0,05 lớn gấp khoảng 2–3 lần mức dao động mẫu này, nên một khoảng hoán đổi đạt ngưỡng ở một nhóm khó là do dao động mẫu. Các nguồn khác có 1.869–2.000 ảnh nên dao động nhỏ hơn.
5. **Đã xong:** cột `person_cluster` trong manifest và hai danh sách FFHQ (mục 2).

---

## 1. Câu hỏi nghiên cứu

> Khi detector ảnh khuôn mặt dựa trên DINOv3 đóng băng nhận ra ảnh từ một generator chưa gặp, nó nhận ra dấu vết sinh ảnh trên khuôn mặt, hay nhận ra kiểu lưu của cái file?

| Câu hỏi | Nội dung | Loại phân tích |
|---|---|---|
| 1 | Khi giữ generator ngoài tập huấn luyện, những liên hệ nào giữa kiểu lưu và nhãn vẫn đi theo sang tập đánh giá? | Đã xong (kiểm toán metadata, tài liệu thiết kế mục 4). Không kiểm định thêm |
| 2 | Trên cùng ảnh từ generator chưa gặp, AUROC của detector học từ file gốc thay đổi bao nhiêu khi hoán đổi lớp nào bị nén JPEG hoặc bị thu nhỏ, và còn bao nhiêu khi hai lớp qua cùng phép xử lý? | **Phép thử hoán đổi** (mục 6) |
| 3 | Nếu chỉ đổi liên hệ kích thước–nhãn khi huấn luyện, detector có bớt phụ thuộc vào phép hoán đổi mà vẫn giữ được AUROC ở các ô cùng kích thước không? | **Can thiệp khi huấn luyện** (mục 7) |

Chỉ các quy tắc ở mục 6.3 và 7.2 là kết luận xác nhận. Mọi phân tích khác là mô tả: báo ước lượng kèm khoảng tin cậy, không kết luận.

## 2. Dữ liệu

**Thiết kế chính:** `manifests/aiface_main.csv`, 47.356 ảnh. sha256 `4ffd695db2a7c3390dfb63ac9e9f0b5cfb27dd403af1cf9f9745be5469b0637d` (sau khi thêm cột `person_cluster`; bản trước là `0a69557b…`, các cột khác giữ nguyên từng ký tự). Cột `person_cluster` tái tạo đúng `fold_group` của cả 23.678 ảnh thật: 8.095 khóa người gộp thành 7.973 cụm, 107 cụm gộp từ hai khóa trở lên. Ảnh thật chỉ lấy từ imdb_wiki, mỗi nhóm có số ảnh thật bằng số ảnh AI.

| Nhóm | Generator | Ảnh AI | Ảnh thật |
|---|---|---|---|
| 1 | STGAN, STYLEGAN, commercial_tools | 3.809 | 3.809 |
| 2 | latent_diffusion, stylegan3, VQGAN | 6.000 | 6.000 |
| 3 | AttGAN, StableDiffusion1.5 | 4.000 | 4.000 |
| 4 | MMD_GAN, StableDiffusion_Inpainting | 2.869 | 2.869 |
| 5 | DCFace, MSG_STYLE_GAN | 3.000 | 3.000 |
| 6 | Palette, STARGAN | 4.000 | 4.000 |

**Sáu lượt chia:** `manifests/folds.csv` (sha256 `7526735315b1068908b4b5f7b0365ab8f7de8994f442e3b623c6dd1405fa6053`). Ở lượt k, nhóm k làm test, nhóm k+1 làm val (lượt 6 lấy nhóm 1 làm val), bốn nhóm còn lại làm train.

**Lượt phát triển:** lượt 5 (test là nhóm 5, val là nhóm 6).

**Nguồn ảnh giả của phép thử sạch:** bốn nguồn vốn là PNG 244 px.

| Nhóm | Nguồn | Số ảnh | Chấm bằng đầu của lượt |
|---|---|---|---|
| 1 | commercial_tools | 809 | 1 |
| 2 | stylegan3 | 2.000 | 2 |
| 3 | StableDiffusion1.5 | 2.000 | 3 |
| 4 | StableDiffusion_Inpainting | 1.869 | 4 |

**Ảnh thật của phép thử:**
- FFHQ đăng ký trước (bên dưới), chấm bằng đầu của cả bốn lượt 1–4;
- ảnh thật imdb_wiki thuộc nhóm test của lượt 1–4, chỉ cho yếu tố kích thước, làm kiểm tra lặp lại trên nguồn ảnh thật của benchmark (ảnh mang lịch sử nén JPEG).

**Ảnh FFHQ:** hai tập rời nhau, lấy từ 70.000 ảnh PNG 1024 (`rahulbhalley/ffhq-1024x1024`) bằng seed cố định. **Không bao giờ dùng FFHQ để huấn luyện detector.**

| Tập | Số ảnh | Seed | Dùng để | sha256 danh sách ảnh |
|---|---|---|---|---|
| Phát triển | 300 | 2 | Kiểm tra pipeline trước khi khóa bước hai | `manifests/ffhq_dev.csv`, `6842bf306550731ae8eba01ae3ec2c9548b7e3279ce4447776725fb108ecce84` |
| Đăng ký trước | 1.000 | 0 | Phép thử hoán đổi (mục 6). Chỉ chấm sau khi khóa bước hai | `manifests/ffhq_prereg.csv`, `342e291f30cef3084d313db5a1b69a10d47f4bd497132c8c1905af595440746e` |

Script lấy mẫu và kiểm tra hai tập không giao nhau và không có cặp gần trùng (pHash ≤ 2 bit) giữa hai tập: `scripts/data_ffhq_lists.py`. Tập đăng ký trước rút trước từ 70.000 tên file đã sắp xếp; tập phát triển rút từ 69.000 tên còn lại.

**Ảnh trùng pilot v1:** mọi ảnh có `image_id` xuất hiện trong `manifests/aiface_pilot_v1.csv` (sha256 `68d2d1c9ff787636f8ce41cb0b834e99df53aae1ce665503c6c0e5d7855c3378`), 4.451 ảnh.

**Khóa lấy mẫu lại:**
- ảnh thật imdb_wiki: cột `person_cluster`;
- StableDiffusion1.5 và StableDiffusion_Inpainting: cột `identity` (khóa ảnh nguồn Wikipedia);
- commercial_tools, stylegan3 và FFHQ: theo ảnh.

## 3. Phép xử lý ảnh

Mọi phép làm trên file, trước bước resize về 224 của model. Resize dùng Pillow, bicubic, có khử răng cưa. "Lưu JPEG 95" nghĩa là chất lượng 95, lấy mẫu màu 4:2:0, baseline. Ghi phiên bản Pillow và libjpeg khi chạy.

**3.1. Bản dùng cho yếu tố JPEG** (mọi ảnh 244 px):

| Nguồn | Bản PNG 244 | Bản JPEG 244 |
|---|---|---|
| FFHQ | Resize 1024 → 244, lưu PNG | Bản PNG 244 đó, lưu JPEG 95 |
| Bốn nguồn PNG 244 | File gốc | Giải mã file gốc, lưu JPEG 95 |

**3.2. Bản dùng cho yếu tố kích thước** (mọi bản 112 lưu PNG):

| Nguồn | Bản 244 | Bản 112 |
|---|---|---|
| FFHQ | Bản PNG 244 của 3.1 | Resize **chính bản PNG 244 đó** → 112, để ảnh thật và ảnh giả cùng đi qua bước 244 → 112 |
| imdb_wiki (test lượt 1–4) | File gốc (JPEG 244) | Giải mã, resize 244 → 112 |
| Bốn nguồn PNG 244 | File gốc | Resize 244 → 112 |

**3.3. Bản dùng cho huấn luyện can thiệp** (mọi ảnh train của mọi lượt, thật và giả):
- bản 244: nếu cạnh khác 244 thì resize về 244, lưu PNG; nếu đã 244 thì dùng file gốc;
- bản 112: resize về 112, lưu PNG.

## 4. Đặc trưng

- **DINOv3 ViT-B/16** (`facebook/dinov3-vitb16-pretrain-lvd1689m`), đóng băng. Ảnh resize thẳng về 224×224 (bicubic, không cắt), chuẩn hóa màu theo cấu hình của model. Lấy vector CLS ở đầu ra lớp cuối, phải khớp `last_hidden_state` của `src/models/dinov3.py`.
- **Phổ Fourier theo bán kính:** 192 số, theo `src/models/spectral.py`.
- Lưu float16.

## 5. Detector

**Quy ước chung:** hồi quy logistic, phạt L2, C = 1 (mặc định cố định, không chọn), bộ giải lbfgs; đặc trưng chuẩn hóa theo trung bình và độ lệch chuẩn như ghi trong bảng; ở hai đầu can thiệp, tổng trọng số của hai bản của mỗi ảnh gốc bằng 1. Mỗi lượt chia có một bộ đầu riêng. Không chọn cấu hình nào trên val.

| Đầu | Đặc trưng | Dữ liệu huấn luyện, trọng số mỗi ảnh | Chuẩn hóa đặc trưng | Vai trò |
|---|---|---|---|---|
| Đầu gốc | CLS DINOv3 | File gốc, trọng số 1 | Thống kê file gốc của train | Detector của câu hỏi 2; mốc của câu hỏi 3 |
| Phổ Fourier | 192 số | File gốc, trọng số 1 | Thống kê file gốc của train | Đối chứng độ nhạy của câu hỏi 2 |
| Đầu tạo liên hệ | CLS DINOv3 | Hai bản của 3.3. Ảnh thật: 0,9 cho bản 244, 0,1 cho bản 112. Ảnh giả: 0,1 cho bản 244, 0,9 cho bản 112 | Thống kê hai bản của train, trọng số như nhau | Câu hỏi 3 |
| Đầu cân bằng | CLS DINOv3 | Hai bản của 3.3, mỗi bản 0,5 | Như trên | Câu hỏi 3 |

**Ngưỡng** (chỉ cho phân tích mô tả): ở mỗi lượt, mỗi đầu, phân vị 95% của điểm "giả" trên ảnh thật val, sau đúng tiền xử lý mà đầu đó học (file gốc cho đầu gốc và Phổ Fourier, bản 244 của 3.3 cho hai đầu can thiệp). Điểm lớn hơn ngưỡng là "giả".

## 6. Câu hỏi 2: phép thử hoán đổi

### 6.1. Các ô

Mỗi ảnh giả chấm bằng đầu của lượt mà nhóm của nó là test. Mỗi ảnh thật FFHQ chấm bằng đầu của cả bốn lượt 1–4; ảnh thật imdb_wiki chấm bằng đầu của lượt mà nhóm của nó là test. Với mỗi nhóm k ∈ {1, 2, 3, 4}, AUROC tính giữa ảnh giả của nhóm k và ảnh thật của nguồn đang xét, cùng do đầu của lượt k chấm.

**Yếu tố JPEG** (ảnh thật FFHQ):

| Ô | Ảnh thật | Ảnh giả |
|---|---|---|
| Cùng kiểu, PNG | PNG 244 | PNG 244 |
| Cùng kiểu, JPEG | JPEG 244 | JPEG 244 |
| Theo chiều benchmark | JPEG 244 | PNG 244 |
| Ngược chiều benchmark | PNG 244 | JPEG 244 |

**Yếu tố kích thước** (ảnh thật FFHQ, và riêng một lần với ảnh thật imdb_wiki):

| Ô | Ảnh thật | Ảnh giả |
|---|---|---|
| Cùng kiểu, 244 | 244 | 244 |
| Cùng kiểu, 112 | 112 | 112 |
| Theo chiều benchmark | 244 | 112 |
| Ngược chiều benchmark | 112 | 244 |

### 6.2. Đại lượng

Gọi R là mức theo kiểu ảnh thật của benchmark (JPEG ở yếu tố JPEG, 244 ở yếu tố kích thước), F là mức theo kiểu ảnh giả (PNG, 112). A(x, y) là AUROC khi ảnh thật ở mức x, ảnh giả ở mức y.

- **Đại lượng chính — khoảng hoán đổi:** với mỗi đầu, mỗi yếu tố, mỗi nguồn ảnh thật và mỗi nhóm k: A(R, F) − A(F, R). Giá trị tổng là trung bình bốn nhóm. Đây là thay đổi AUROC khi xử lý ảnh, không phải "phần hiệu năng đến từ lối tắt".
- **Đại lượng phía ảnh thật:** A(R, y) − A(F, y), tính ở y = F và y = R, rồi lấy trung bình hai giá trị. Chỉ ảnh thật đổi bản; ảnh thật không có dấu vết sinh ảnh để mất.
- **Báo kèm:**
  - AUROC bốn ô theo từng nhóm;
  - đại lượng phía ảnh giả A(x, F) − A(x, R) ở x = R và x = F (gộp tác động của kiểu lưu với mất dấu vết sinh ảnh, chỉ mô tả);
  - độ dịch điểm trên ảnh thật: logit "giả" của bản ở mức F trừ logit của bản ở mức R, tính theo ảnh; báo trung bình, tỷ lệ ảnh có độ dịch dương và số ảnh đổi quyết định theo từng chiều ở ngưỡng đã chốt;
  - độ dịch điểm trên ảnh giả (logit bản R trừ logit bản F), chỉ mô tả.

### 6.3. Quy tắc kết luận

Áp cho đầu gốc, mỗi yếu tố, trên FFHQ (nguồn chính). Với yếu tố kích thước, chạy cùng quy tắc trên imdb_wiki làm kiểm tra lặp lại và báo nhánh đạt được, nhưng không phải kết luận chính. Xét theo thứ tự:
1. **dựa vào yếu tố này** nếu khoảng hoán đổi trung bình ≥ 0,05, cận dưới khoảng 95% > 0, và ít nhất 3/4 nhóm có khoảng hoán đổi dương;
2. **dựa vào yếu tố này theo chiều ngược** nếu trung bình ≤ −0,05, cận trên khoảng 95% < 0, và ít nhất 3/4 nhóm có khoảng hoán đổi âm;
3. nếu không, **chênh lệch ròng nhỏ** khi khoảng 90% nằm trọn trong (−0,05; +0,05);
4. còn lại là **chưa kết luận**.

**Phát biểu về phía ảnh thật:** chạy cùng quy tắc 1–4 cho đại lượng phía ảnh thật. Chỉ khi đại lượng này đạt nhánh 1 mới được viết rằng chỉ đổi kiểu lưu của ảnh thật đã làm AUROC đổi. Không quy "phần lớn khoảng hoán đổi" cho file.

**Đối chứng độ nhạy:** chạy cùng quy tắc cho Phổ Fourier. Nếu ở một yếu tố, Phổ Fourier không đạt nhánh 1 hoặc 2, thì kết luận "chênh lệch ròng nhỏ" của đầu gốc ở yếu tố đó chỉ được báo như mô tả.

**Cách viết:**
- 0,05 AUROC là mức chênh có ý nghĩa thực tế do nhóm chọn. Nhánh 1 dựa trên ước lượng điểm: viết "ước lượng X, khoảng 95% [a; b]", không viết "chắc chắn vượt 0,05";
- nhánh 1: "trên bốn generator PNG 244 chưa gặp, AUROC đổi X khi hoán đổi [yếu tố] giữa hai lớp". Không viết "detector học lối tắt từ dữ liệu train";
- nhánh 3: "trong phép thử này, chênh lệch ròng khi hoán đổi [yếu tố] nhỏ hơn 0,05 AUROC". Không viết "detector không dùng lối tắt";
- nếu imdb_wiki cho nhánh khác FFHQ ở yếu tố kích thước, báo cả hai và gắn khác biệt với lịch sử nén JPEG của imdb_wiki.

## 7. Câu hỏi 3: can thiệp khi huấn luyện

### 7.1. Đại lượng

Đánh giá đầu tạo liên hệ và đầu cân bằng trên bốn ô kích thước của 6.1, như đầu gốc. FFHQ là nguồn chính; imdb_wiki là kiểm tra lặp lại.
- **Đại lượng chính — mức giảm độ nhạy:** với mỗi nhóm, |khoảng hoán đổi kích thước của đầu tạo liên hệ| − |khoảng hoán đổi kích thước của đầu cân bằng|; trung bình bốn nhóm. Dấu của khoảng hoán đổi theo từng nhóm và từng đầu vẫn được báo.
- **Đại lượng giữ khả năng phát hiện:** trung bình AUROC hai ô cùng kiểu (244 và 112) của đầu cân bằng trừ của đầu tạo liên hệ, trung bình bốn nhóm.

### 7.2. Quy tắc kết luận

Trên FFHQ (imdb_wiki chạy cùng quy tắc, báo như kiểm tra lặp lại):
1. **bỏ liên hệ làm giảm độ nhạy** nếu mức giảm độ nhạy ≥ 0,05, cận dưới khoảng 95% > 0, và ít nhất 3/4 nhóm dương;
2. **gỡ được phụ thuộc** nếu đạt 1 và khoảng hoán đổi kích thước của đầu cân bằng đạt "chênh lệch ròng nhỏ" theo 6.3;
3. **giữ được khả năng phát hiện** nếu cận dưới khoảng 90% hai phía (tức khoảng 95% một phía) của đại lượng giữ khả năng phát hiện > −0,02. Nếu không đạt, chỉ báo mức giảm AUROC quan sát được kèm khoảng.

**Báo kèm:** đầu gốc so với đầu tạo liên hệ, đại lượng phía ảnh thật và phía ảnh giả cho ba đầu, độ dịch điểm trên ảnh thật cho ba đầu, kết quả từng nhóm.

**Cách viết:** phép can thiệp chỉ bỏ liên hệ ở kích thước đầu ra; lịch sử resize và nén trước đó của từng nguồn vẫn còn. Đầu tạo liên hệ dùng mức 0,9/0,1 định trước, không tái tạo đúng tỷ lệ ảnh giả nhỏ của benchmark (28–51% tùy lượt).

## 8. Thống kê chung

- **Bốn nhóm 1–4 là các đơn vị được lấy trung bình**, không phải bốn mẫu độc lập. Kết quả chính luôn gồm bốn giá trị, trung bình và số nhóm cùng dấu. "Ít nhất 3/4 nhóm cùng dấu" chỉ là tiêu chí nhất quán về dấu trên bốn nhóm cố định: các đầu dùng chung dữ liệu huấn luyện và bốn nhóm dùng chung ảnh FFHQ.
- **Không dùng kiểm định đổi dấu hay p-value để kết luận.** Các lượt chia dùng chung nhóm train, nên các nhóm không độc lập.
- **Khoảng tin cậy:** bootstrap 2.000 lần, seed 2026, khoảng phân vị 95% và 90%.
  - Lấy mẫu riêng trong từng lớp, theo các khóa ở mục 2.
  - Một bộ chỉ số dùng chung cho mọi ô, mọi yếu tố và mọi đầu. Trung bình bốn nhóm tính trong từng lần lấy mẫu.
  - Ảnh FFHQ được lấy mẫu lại một lần cho mỗi lần bootstrap và dùng chung cho cả bốn nhóm.
  - Khoảng này mô tả độ bất định do mẫu ảnh với các đầu đã fit, không gồm dao động do chọn generator hay chia nhóm.
- **Dòng độ nhạy:** mọi kết quả chính tính thêm một lần sau khi bỏ StableDiffusion_Inpainting (tức nhóm 4, kết quả còn ba nhóm, yêu cầu cùng dấu thành 3/3) và mọi ảnh còn lại trùng pilot v1 theo `image_id`. Các đầu không fit lại; lọc ở phần chấm điểm, rồi tính lại trung bình và bootstrap trên đúng ba nhóm. Dòng này đổi cùng lúc tập nguồn và tập ảnh, nên nếu kết luận đổi thì chỉ nói được kết quả nhạy với phép lọc kết hợp.
- **Phạm vi kết luận:** bốn generator PNG 244 với cách chia này, DINOv3 ViT-B/16 lớp cuối, hai yếu tố ở các mức đã chọn.
- Số liệu để 3 chữ số thập phân.

## 9. Bước hai (điền trưa 05/12, trước khi chấm)

| Mục | Giá trị |
|---|---|
| Mã commit và đường dẫn script xử lý ảnh | `src/swaptest/variants.py` (các bản `orig`, `png244`, `jpeg244`, `png112`; Pillow, bicubic; JPEG 95, 4:2:0, baseline; PNG `compress_level` 6). Bản dùng trong lần trích chính thức: commit `84ab1af`. Sau đó file chỉ thêm bản JPEG cho STARGAN dùng ở lượt phát triển (`f800c9f`); các bản đã khóa không đổi. Mọi script ở mục này lấy tại commit khóa bước hai (mục 11) |
| Mã commit và đường dẫn script trích đặc trưng | `kaggle_jobs/model_extract/run.py` và `kernel.yaml`, chạy ở commit `84ab1af`: kernel `dinhbaobao/facetrace-extract` version 1, bản ghi `runs/experiments/exp_0007`. DINOv3 dùng `src/models/dinov3.py`. Ảnh vào được resize thẳng 224 bicubic bằng Pillow rồi chuẩn hóa theo `image_mean`/`image_std` của model; bộ tiền xử lý mặc định của Hugging Face (bilinear) không được dùng. Phổ Fourier dùng `RadialFFT(224, 64)` trên cùng ảnh 224, giá trị trong [0, 1]. Đầu ra: 122.290 cặp, float16; sha256 `cls.npy` `4b2486fc865183a39f4a450db21fe36b9384122bdc4db800a492a5b28febfdab`, `fourier.npy` `96ffd64030e5057679b731c4148632e4e6e85214f7db428cb19374780643accc`, `index.csv.gz` `cfb10275964bb780edf5dab36cc582f83adf58c29a65e251d51d90a649a7a033` |
| Mã commit và đường dẫn script fit, chấm điểm và thống kê | Fit và chấm: `src/swaptest/heads.py`, `src/swaptest/scores.py`, `scripts/model_score.py`, job `kaggle_jobs/model_score/kernel.yaml` (đọc đặc trưng qua `kernel_sources`, ghim version 1 và kiểm tra sha256 ở trên). Hồi quy logistic: C = 1, lbfgs, **tol 1e-8**, max_iter 10.000. Thống kê: `src/swaptest/stats.py`, `scripts/stats_swap.py`. Điểm vận hành và ghép bảng: `src/swaptest/operating.py`, `scripts/operating_eval.py`, `scripts/operating_merge.py`. Kiểm tra khóa dùng chung: `src/swaptest/protocol.py`. Đầu Local (khám phá, mục 12): `src/swaptest/local.py`, `scripts/local_score.py`, đặc trưng ở `runs/experiments/exp_0009` (kernel `dinhbaobao/facetrace-extract-local` version 1; sha256 `local.npy` `ac2de92f9b7506e29d6f748f121a5039d6ca7f6426036a2125e190b086ed8180`, `index.csv.gz` `ca807dff0d9dfc6767866e128830786618427b26e39b83f8b013d9f02cce7fbb`), cách gộp `topk32` đã chọn ở mục 12. Tất cả lấy tại commit khóa bước hai (mục 11) |
| Phiên bản Pillow, libjpeg, torch, transformers; sha256 trọng số DINOv3 | Trích đặc trưng (Kaggle RTX Pro 6000): Python 3.13.16, Pillow 13.0.0, libjpeg 6.2, zlib 1.3, torch 2.11.0+cu130, transformers 5.20.2. DINOv3 `facebook/dinov3-vitb16-pretrain-lvd1689m`, revision `5931719e67bbdb9737e363e781fb0c67687896bc`, sha256 `model.safetensors` `9a21ac3df0c63839d62612dda6f454d816c25611cc7a52966ed5a5a94921dc8b`. Phiên bản numpy, scipy, scikit-learn của lần chấm được ghi trong `result.json` của lần chấm |
| Kiểm tra kỹ thuật trên lượt phát triển và FFHQ phát triển (tài liệu thiết kế mục 13): bản PNG của ảnh JPEG đúng điểm ảnh; bảng lượng tử và lấy mẫu màu của JPEG 95; kích thước 112 và 244; CLS khớp `src/models/dinov3.py`; lbfgs hội tụ với C = 1 | Bản PNG của ảnh JPEG đúng điểm ảnh: **đạt** (300/300 ảnh imdb_wiki nhóm 6, `exp_0008`). JPEG 95, 4:2:0, baseline: **đạt** (mọi bản `jpeg244`: 7.978 trong `exp_0007`, 2.000 STARGAN trong `exp_0008`). Kích thước 112 và 244, bản PNG đúng là PNG: **đạt**. CLS khớp `last_hidden_state`: **đạt** (chênh tối đa 0,00096). lbfgs hội tụ với C = 1: **đạt**, cả 24 lần fit, nhiều nhất 1.646 vòng (`runs/smoke/smoke_0009`). Điểm theo ảnh đủ và không trùng: **đạt**. Kết quả trên Kaggle và máy local khớp trong khoảng 0,0002 logit. Chạy thử phép hoán đổi trên lượt 5 (STARGAN, `ffhq_dev`) đi trọn quy trình; hai cách tính độc lập (`scripts/model_dev_swap.py` và `stats.py`) khớp ước lượng điểm trong 0,0001. Tổng hợp: `results/dev/step_two_checks.json` |
| Thời gian chạy đo được | Trích đặc trưng: 120 giây trên RTX Pro 6000 cho 122.290 cặp. Fit 24 đầu và chấm: khoảng 9 phút trên Kaggle CPU (4 nhân). Thống kê chính thức: khoảng 35 giây, cộng 25 giây cho dòng độ nhạy (đo trên điểm giả lập). Điểm vận hành: khoảng 2 phút |

## 10. Quy tắc dùng dữ liệu

- Mọi việc làm bằng tay chỉ được nhìn val của lượt 5 (nhóm 6) và tập FFHQ phát triển. Chạy thử phép thử hoán đổi trên lượt này dùng STARGAN (PNG 256) làm nguồn ảnh giả thử.
- Không ai xem điểm detector trên val hay test của lượt 1–4 và 6 trước khi khóa bước hai.
- Trích đặc trưng của mọi ảnh trước giờ khóa thì được, vì trích đặc trưng không cho ra điểm số.
- Chấm test, val của lượt 1–4 và 6, và tập FFHQ đăng ký trước chỉ làm sau khi khóa bước hai, mỗi đầu và mỗi ô đúng một lần, bằng script đã khóa.
- Phân tích mô tả (tài liệu thiết kế mục 10) chỉ chạy sau khi khóa bước hai, bằng cùng đầu ra điểm số.
- Không tập nào trong v2 được gọi là "test độc lập hoàn toàn" khi viết bài, vì 4.451 ảnh đã có mặt trong pilot v1, và thiết kế v2 được dựng sau khi xem kết quả kiểm toán và kết quả v1.

## 11. Ghi nhận khóa

| Bước | Giờ khóa (giờ Việt Nam) | Mã commit | Người duyệt |
|---|---|---|---|
| Một | 16:26 ngày 04/12/2026 | `6a161f8` | Bảo |
| Hai | 22:51 ngày 05/12/2026 | `ddbcd7c` | Bảo |

**Đăng ký OSF:** mã `fb4kx`, đăng ký lúc 21:25 ngày 04/12/2026 (giờ hiển thị trên OSF), mẫu Secondary Data Preregistration, có embargo. Bản đã nộp là `osf/protocol_anon.md` ở commit `61638f2`. Lúc nộp, đặc trưng đã được trích (`runs/experiments/exp_0007`), nhưng chưa có detector nào được fit hay chấm điểm.

## 12. Thay đổi sau khi khóa

| Thời điểm | Thay đổi | Lý do | Phần chuyển thành khám phá |
|---|---|---|---|
| 09:56 ngày 05/12/2026, trước khóa bước hai và trước mọi lần chấm chính thức | **Thêm đầu Local** (phân tích khám phá). Đặc trưng: patch token lớp cuối của DINOv3 (bỏ token CLS và register), gộp bằng một trong các cách: trung bình, max, top-k (k = 8, 32), attention pooling (cách làm do Nguyên chọn; mọi tham số học chỉ lấy từ train của từng lượt). Hồi quy logistic C = 1, lbfgs, học trên file gốc, chuẩn hóa như đầu gốc. Đánh giá trên các ô của phép thử hoán đổi (mục 6.1, cả hai yếu tố, FFHQ và imdb_wiki). **Chọn cách gộp chỉ trên dữ liệu phát triển** (val lượt 5 với STARGAN, `ffhq_dev`), theo tiêu chí định trước: AUROC trung bình của ba ô cùng kiểu khác nhau (PNG 244, JPEG 244, 112) trên `ffhq_dev`; nếu chênh không quá 0,005 AUROC thì lấy cách đơn giản hơn theo thứ tự trên. Không dùng khoảng hoán đổi để chọn. Cách được chọn ghi vào bảng này trước khi chấm Local trên lượt 1–4. Chấm một lần, điểm ghi riêng vào `scores_local.csv` (cùng cột với `scores.csv`, đầu `local_head`). **Báo trong bài (bài chính hoặc phụ lục) bất kể kết quả theo chiều nào**, không áp quy tắc kết luận của mục 6.3 | Trả lời câu hỏi "kết quả có chỉ đúng với token CLS không", và nối với nhánh Local của báo cáo v1. Quyết định đưa ra sau khi chạy thử phép hoán đổi trên lượt 5 với đầu gốc và Phổ Fourier (`results/dev/`); lúc đó chưa có số nào của Local | Toàn bộ đầu Local. Các phần đã khóa (mục 1–8, 10) và đăng ký OSF không đổi |
| 13:38 ngày 05/12/2026, trước khóa bước hai và trước mọi lần chấm Local trên lượt 1–4 | **Chọn cách gộp đầu Local:** `selected_pooling=topk32`. AUROC trung bình ba ô cùng kiểu (PNG 244, JPEG 244, 112) trên dữ liệu phát triển (`STARGAN`, val lượt 5, và `ffhq_dev`, không dùng khoảng hoán đổi): trung bình 0,889; max 0,885; top-k 8 0,886; top-k 32 0,900; attention theo token CLS 0,852 (`results/local/pooling_selection.csv`). Đã thử thêm hai attention pooling có học (MIL, tham số chỉ học trên train lượt 5 rồi đóng băng fit hồi quy logistic C = 1): tuyến tính 0,828 (seed 2026; seed 2027: 0,838) và có cổng 0,733 (seed 2026; seed 2027: 0,743) (`results/local/attention_dev_comparison.csv`). `topk32` dẫn đầu và hơn cách đơn giản gần nhất (trung bình) 0,012 (> 0,005), nên chọn `topk32` làm đầu `local_head`. | Thực hiện bước chọn cách gộp trên dữ liệu phát triển theo quy tắc Mục 12 và ghi nhận công khai trước khi chấm chính thức một lần trên lượt 1–4 (`scores_local.csv`). | Toàn bộ đầu Local vẫn là phân tích khám phá; các phần đã khóa (Mục 1–8, 10) và đăng ký OSF `fb4kx` không đổi |
| 22:55 ngày 05/12/2026, sau khóa bước hai, trước mọi lần chấm chính thức | Ghi nhận: PR #7 (commit `c58e484`, 22:50) được merge vào `main` ngay sau commit khóa `ddbcd7c`. PR này chỉ thêm file mới, gồm xuất điểm phát triển (`scripts/stats_dev_scores.py`, `kaggle_jobs/stats_dev/`), dựng hình và bảng từ bảng đã lưu (`scripts/stats_render.py`), và hàm `claim_output_directory` trong `src/swaptest/protocol.py`. Không file phân tích nào đã khóa ở mục 9 bị đổi. Lần chấm chính thức dùng code của nhánh `bao` tại commit ghi nhận khóa (chỉ thêm dòng mục 11 so với `ddbcd7c`) | Giữ đúng quy tắc "mọi script lấy tại commit khóa bước hai" | Không có. Hình và bảng dựng bằng `stats_render.py` chỉ là trình bày từ bảng kết quả đã lưu |
| 15:03 ngày 07/12/2026, sau mọi lần chấm chính thức, trước mọi lần chấm của các phân tích dưới đây | **Phân tích khám phá bổ sung cho bản bài dài** (quyết định của Bảo ngày 07/12): (1) dãy trọng số liên hệ kích thước–nhãn w ∈ {0,9; 0,7; 0,5; 0,3; 0,1}, đại lượng chính D = Ḡ(0,9) − Ḡ(0,1) trên FFHQ; (2) lặp lại trên CLIP ViT-L/14, DINOv2 ViT-L/14, DINOv3 ViT-L/16; (3) lưới 15 đường xử lý mới và tỷ lệ lỗi theo đường ở ngưỡng đã chốt; (4) phòng thủ 2 × 2: cân bằng JPEG × kích thước khi train và chuẩn hóa đầu vào (112 px, JPEG 90); (5) UnivFD và NPR chỉ suy luận; (6) 1.000 ảnh SDXL-Turbo làm nguồn ngoài; (7) số ảnh đổi quyết định từ điểm chính thức. Đặc tả đầy đủ, tham số cố định, cách đọc định trước và mốc cắt ở `docs/ADDENDUM_20261207.md` (cùng commit với dòng này) | Trả lời các câu hỏi phản biện: kết quả có chỉ đúng với DINOv3 ViT-B không; liên hệ lúc huấn luyện điều khiển độ lớn hay cả chiều của khoảng hoán đổi; hệ quả ở ngưỡng vận hành; phòng thủ có giá bao nhiêu; có đúng với detector đã công bố và generator ngoài AI-Face không | Toàn bộ các phân tích trong `docs/ADDENDUM_20261207.md`. Các phần đã khóa (mục 1–11), kết quả chính thức và đăng ký OSF `fb4kx` không đổi |
| 10:40 ngày 08/12/2026, sau mọi lần chấm của addendum 07/12, trước mọi lần tính các phân tích dưới đây | **Phân tích khám phá post hoc sau review ngày 08/12**: (1) so cặp Balanced − Linked và các cặp head phòng thủ; (2) nhóm cách lưu nhẹ; (3) tỉ lệ lọt theo số lần gửi với thứ tự không cần biết detector đích; (4) độ nhạy theo ngưỡng (phân vị 90%/99%, val gộp biến thể, `ffhq_dev`); (5) phòng thủ trên DINOv3 ViT-L/16 và chuẩn hóa ở 224 px; (6) SDXL-Turbo đã căn chỉnh và PixArt-Σ làm nguồn ngoài thứ hai. Đặc tả và tham số cố định ở `docs/ADDENDUM_20261208.md` (cùng commit với dòng này) | Trả lời các điểm của hai lượt review: so sánh có kiểm soát cho câu về cân lại trọng số, kẻ tấn công thực tế hơn, độ nhạy theo ngưỡng, phòng thủ chỉ trên một backbone, một generator ngoài chưa căn chỉnh | Toàn bộ các phân tích trong `docs/ADDENDUM_20261208.md`, đều là post hoc. Các phần đã khóa (mục 1–11), kết quả chính thức và đăng ký OSF `fb4kx` không đổi |
