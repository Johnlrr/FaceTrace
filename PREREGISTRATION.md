# Đăng ký trước: FaceTrace v2

> **Trạng thái: bản nháp của bước một, chưa khóa.**
>
> Bản này thay cho bản nháp "năm phép so sánh chính" (commit `08bd419`, sửa ở `da96b59`). Bản cũ chưa từng được khóa và không còn hiệu lực; nội dung của nó vẫn xem được trong lịch sử Git. Bảng so sánh với bản cũ và với `PROPOSAL.md` nằm ở mục 19.3 của tài liệu thiết kế.

Thiết kế đầy đủ và lý do của từng lựa chọn nằm ở `EXPERIMENTAL_DESIGN.md` (dưới đây gọi là **tài liệu thiết kế**). File này chỉ ghi lại những gì được khóa: câu hỏi, dữ liệu, cách đo và quy tắc kết luận, để không ai phải chọn cách đo sau khi đã thấy kết quả. Nếu hai file khác nhau ở một điểm đã khóa, file này là chuẩn.

## Cách khóa

Khóa hai bước (tài liệu thiết kế, mục 11):

| Bước | Thời điểm | Khóa những gì |
|---|---|---|
| Một | 02/12/2026 | Mục 1–9 và 11 của file này |
| Hai | Trưa 04/12/2026 (tối 03/12 nếu giữ ngày dừng 04/12) | Mục 10: tham số chuẩn hóa, kết quả mốc đi hay dừng, tinh chỉnh cuối của phương pháp, script chọn cấu hình và chấm điểm |

Thủ tục cho mỗi bước:
1. Nhóm duyệt. Ở bước một, giữ hoặc sửa từng điểm trong mục "Cần quyết trước khi khóa bước một", rồi xóa mục đó.
2. Commit file này cùng tài liệu thiết kế (hiện chưa được Git theo dõi) và code liên quan. Sau đó ghi giờ khóa (giờ Việt Nam) và mã commit vừa tạo vào bảng ở mục 12, trong một commit tiếp theo.
3. Sau khi khóa, không sửa phần đã khóa. Mọi thay đổi ghi vào mục 13, kèm lý do và thời điểm; phần bị đổi chuyển thành khám phá.

**Không tính điểm, AUROC, APCER hay BPCER của bất kỳ detector nào trên ảnh test hay trên tập FFHQ đăng ký trước cho đến khi khóa bước hai.**

## Cần quyết trước khi khóa bước một

**Quyết định của nhóm** (tài liệu thiết kế, mục 17):
1. **Định vị bài:** quy trình đánh giá làm xương sống, phương pháp là phần thứ hai. Linh và mentor quyết. Điểm này chỉ đổi cách viết bài, không đổi nội dung file này.
2. **Ngày dừng thí nghiệm:** 06/12 (đề xuất) hay giữ 04/12. Nếu giữ 04/12, khóa bước hai dời lên tối 03/12.
3. **Hướng phương pháp:** hướng ở mục 6, hay một trong hai hướng thay thế (tài liệu thiết kế, mục 8.1). Linh và mentor quyết. Nếu đổi hướng, viết lại mục 6 và kiểm định phương pháp ở mục 7.3.
4. **Lượt phát triển:** lượt 5.

**Chi tiết đã điền giá trị đề xuất, cần nhóm xác nhận:**
5. Tỷ lệ nén JPEG 2000 của chuỗi xử lý chưa gặp thứ hai: 20:1.
6. Quy tắc hòa khi chọn cấu hình: chênh dưới 0,001 AUROC thì chọn cấu hình đơn giản hơn.
7. Tiêu chí đạt của đối chứng dương: BPCER đổi ít nhất 5 điểm phần trăm, khoảng 95% không chứa 0.
8. Dòng độ nhạy bỏ mọi ảnh trùng pilot v1, kể cả ảnh chỉ từng nằm trong train v1.
9. Gộp top-k dùng k = 10.
10. Cách tính ngưỡng: phân vị 95% của điểm "giả" trên ảnh thật val; điểm lớn hơn ngưỡng là "giả".
11. Bootstrap 2.000 lần, seed 2026.
12. Ngưỡng ArcFace giữ danh tính và cỡ mẫu kiểm tra cho phép ngụy trang: _(Nguyên điền)_.

---

## 1. Câu hỏi nghiên cứu

> Khi dữ liệu huấn luyện để lộ nhãn qua kiểu lưu file, detector ảnh khuôn mặt dựa trên DINOv3 đóng băng có dựa vào kiểu lưu file không, kẻ tấn công lợi dụng được bao nhiêu, khi mọi file qua cùng một phép xử lý thì detector còn phát hiện được bao nhiêu trên generator chưa gặp, và có sửa được không?

| Bước | Câu hỏi | Loại phân tích |
|---|---|---|
| 1 | File có lộ nhãn không? | Đã xong (kiểm toán metadata, tài liệu thiết kế mục 4) |
| 2 | Detector nhìn điểm ảnh có dùng lối tắt không? | **Kiểm định ảnh thật** (mục 7.1), kèm probe FFHQ (mô tả) |
| 3 | Kẻ tấn công lợi dụng được bao nhiêu? | **Kiểm định ngụy trang** (mục 7.2) |
| 4 | Mọi file qua cùng một phép xử lý thì detector còn bao nhiêu? | Mô tả, kèm khoảng tin cậy (mục 9) |
| 5 | Xóa hướng xử lý có giúp không? | **Kiểm định phương pháp** (mục 7.3), kèm kiểm tra cơ chế và ablation (khám phá) |

Chỉ ba kiểm định ở mục 7 là kiểm định xác nhận. Mọi phân tích khác là mô tả hoặc khám phá: báo ước lượng kèm khoảng tin cậy, không tuyên bố có ý nghĩa thống kê.

## 2. Dữ liệu

**Thiết kế chính:** `manifests/aiface_main.csv`, 47.356 ảnh (sha256 `0a69557bb4440bbe2471a99cfd5fd520368a49d4413b77ea6ffc5653e4a1ec59`). Ảnh thật chỉ lấy từ imdb_wiki, mỗi nhóm có số ảnh thật bằng số ảnh AI.

| Nhóm | Generator | Ảnh AI | Ảnh thật |
|---|---|---|---|
| 1 | STGAN, STYLEGAN, commercial_tools | 3.809 | 3.809 |
| 2 | latent_diffusion, stylegan3, VQGAN | 6.000 | 6.000 |
| 3 | AttGAN, StableDiffusion1.5 | 4.000 | 4.000 |
| 4 | MMD_GAN, StableDiffusion_Inpainting | 2.869 | 2.869 |
| 5 | DCFace, MSG_STYLE_GAN | 3.000 | 3.000 |
| 6 | Palette, STARGAN | 4.000 | 4.000 |

**Sáu lượt chia:** `manifests/folds.csv` (sha256 `7526735315b1068908b4b5f7b0365ab8f7de8994f442e3b623c6dd1405fa6053`). Ở lượt k, nhóm k làm test, nhóm k+1 làm val (lượt 6 lấy nhóm 1 làm val), bốn nhóm còn lại làm train. Mỗi generator làm test đúng một lần.

**Lượt phát triển:** lượt 5 (test là nhóm 5, val là nhóm 6).

**Ảnh FFHQ:** ba tập rời nhau, lấy từ 70.000 ảnh PNG 1024 bằng seed cố định. Không bao giờ dùng FFHQ để huấn luyện detector.

| Tập | Số ảnh | Seed | Dùng để | sha256 danh sách ảnh |
|---|---|---|---|---|
| Phát triển | 300 | 2 | Thử phép đối chứng ảnh thật trước khi khóa | _(điền khi tạo)_ |
| Đối chứng đăng ký trước | 1.000 | 0 | Kiểm định ảnh thật (mục 7.1). Chỉ chấm sau khi khóa bước hai | _(điền khi tạo)_ |
| Probe | 3.000, chia theo ảnh thành phần fit, phần chọn tham số và phần báo cáo, mỗi phần 1.000 | 1 | Probe lịch sử xử lý (mục 9) | _(điền khi tạo)_ |

Script lấy mẫu và kiểm tra ba tập không giao nhau: _(điền đường dẫn khi tạo)_.

**Ảnh trùng pilot v1:** mọi ảnh có `image_id` xuất hiện trong `manifests/aiface_pilot_v1.csv` (sha256 `68d2d1c9ff787636f8ce41cb0b834e99df53aae1ce665503c6c0e5d7855c3378`). Có 4.451 ảnh như vậy:

| Vai trò ở v1 | Ảnh thật | Ảnh AI |
|---|---|---|
| Train | 805 | 660 |
| Val | 393 | 1.306 (AttGAN 647, Palette 659) |
| Test | 391 | 896 (STARGAN 696, StableDiffusion_Inpainting 200) |

**Khóa người:** cột `identity` của manifest. Có cho ảnh thật imdb_wiki, StableDiffusion1.5 và StableDiffusion_Inpainting.

## 3. Phép xử lý ảnh

Mọi phép dưới đây làm trên file, trước bước resize về 224 của model.

**3.1. Lưu kiểu ảnh thật:**
1. giải mã sang RGB;
2. nếu cạnh khác 244 px thì resize về 244×244 (Pillow, bicubic, có khử răng cưa);
3. lưu JPEG chất lượng 95, lấy mẫu màu 4:2:0, baseline.

Ghi lại phiên bản Pillow và libjpeg khi chạy, và so bảng lượng tử với ảnh imdb_wiki.

**3.2. Sáu kiểu file ảnh giả** (dùng cho FFHQ; resize như 3.1 khi kích thước khác):
- JPEG 112 px, chất lượng 95, 4:2:0;
- JPEG 1024 px, chất lượng 98, 4:4:4;
- JPEG 200 px, chất lượng chọn đều trong 65–99 với seed cố định, 4:2:0;
- PNG 244 px;
- PNG 256 px;
- PNG 160 px.

**3.3. Biến thể tăng cường:** mỗi ảnh huấn luyện sinh K = 4 biến thể, với 3 seed sinh biến thể (0, 1, 2).
- Với xác suất 0,5: resize về một kích thước chọn ngẫu nhiên trong {112, 160, 200, 244, 256, 512}, bicubic.
- Sau đó, với xác suất 0,7: lưu JPEG, chất lượng chọn trong {65, 75, 85, 95, 98}, lấy mẫu màu 4:2:0 hoặc 4:4:4. Còn lại lưu PNG.
- Tập này không chứa WebP, JPEG 2000, kích thước 180 hay 192, nội suy bilinear hay Lanczos.

**3.4. Bốn điều kiện test:**

| Điều kiện | Cách làm |
|---|---|
| Gốc | File như trong dữ liệu |
| Đồng nhất hóa | Mọi ảnh thật và giả: resize về s×s (bicubic, có khử răng cưa), lưu JPEG chất lượng q, 4:2:0. s và q chọn bằng probe (mục 9.1), ghi ở mục 10 |
| Xử lý chưa gặp | Mọi ảnh thật và giả, hai chuỗi, mỗi chuỗi một bản test riêng. Chuỗi một: resize về 180 bilinear, lưu WebP chất lượng 80. Chuỗi hai: resize về 192 Lanczos, lưu JPEG 2000 tỷ lệ nén 20:1 |
| Ngụy trang | Chỉ ảnh AI được lưu kiểu ảnh thật (3.1), ảnh thật giữ nguyên |

Điều kiện "xử lý chưa gặp" không bao giờ dùng để chọn bất cứ thứ gì. Nếu đến lúc khóa bước hai mà chuỗi hai không chạy được, ghi vào mục 10 trước khi chấm test; khi đó đại lượng chính của kiểm định phương pháp chỉ dùng chuỗi một.

**3.5. Chín phiên bản của mỗi ảnh FFHQ trong đối chứng ảnh thật:** bản gốc (PNG 1024); bản chỉ resize về 244 px, lưu PNG; bản lưu kiểu ảnh thật (3.1); sáu bản theo sáu kiểu file ảnh giả (3.2).

## 4. Đặc trưng

- **DINOv3 ViT-B/16** (`facebook/dinov3-vitb16-pretrain-lvd1689m`), đóng băng. Ảnh resize thẳng về 224×224 (bicubic, không cắt), chuẩn hóa màu theo cấu hình của model.
  - Ở đầu ra của khối 6, 9 và 12, sau LayerNorm cuối của backbone, bỏ token register, giữ 196 token patch. Mỗi lớp lấy: CLS, gộp trung bình, gộp lớn nhất và gộp top-k (trung bình của 10 giá trị lớn nhất theo từng chiều).
  - Lớp 12 phải khớp `last_hidden_state` của `src/models/dinov3.py`.
- **Phổ Fourier theo bán kính:** 192 số, theo `src/models/spectral.py`.
- **CLIP ViT-L/14** (`openai/clip-vit-large-patch14`), đóng băng, vector CLS cuối. Chỉ cho ảnh gốc, các điều kiện test và ảnh FFHQ, không cho biến thể tăng cường.
- Lưu float16.

## 5. Detector

**Quy ước chung:**
- Bộ phân loại là hồi quy logistic: chuẩn hóa L2, bộ giải lbfgs, đặc trưng chuẩn hóa theo thống kê của ảnh gốc trong tập train. Mỗi lượt chia có một detector riêng.
- **Chọn cấu hình** riêng cho từng lượt: cấu hình có AUROC trung bình cao nhất trên các generator của nhóm val của chính lượt đó, dưới điều kiện đồng nhất hóa. Chạy tự động bằng script đã khóa. Hòa (chênh dưới 0,001 AUROC) thì chọn cấu hình đơn giản hơn: ít lớp hơn, rồi k nhỏ hơn, rồi C nhỏ hơn.
- **Ngưỡng:** ở mỗi lượt, chốt trên ảnh thật val ở điều kiện gốc, sau đúng tiền xử lý của detector đó. Ngưỡng là phân vị 95% của điểm "giả"; ảnh có điểm lớn hơn ngưỡng bị coi là giả. Ngưỡng giữ nguyên cho mọi điều kiện test và cho ảnh FFHQ.

| Detector | Đặc trưng | Dữ liệu huấn luyện | Lưới chọn | Vai trò |
|---|---|---|---|---|
| Phổ Fourier | 192 số | File gốc | C | Đối chứng dương cho kiểm định ảnh thật; mô tả |
| DINOv3 cơ bản | CLS lớp 12 | File gốc | C | Detector của kiểm định ảnh thật và kiểm định ngụy trang |
| DINOv3 + tăng cường | CLS lớp 12 | File gốc và biến thể | C | Khám phá |
| DINOv3 + chuẩn hóa | CLS lớp 12 | File gốc qua chuẩn hóa (s, q). Chuẩn hóa cũng áp lên file test ở cả bốn điều kiện | C | Mô tả |
| Nhiều lớp + tăng cường | CLS nối gộp trung bình ở tập lớp {12}, {9, 12} hoặc {6, 9, 12} | File gốc và biến thể | Tập lớp × C | **Đối thủ trong kiểm định phương pháp** (chính là phương pháp với k = 0) |
| Phương pháp đề xuất | Như dòng trên, sau phép chiếu (mục 6) | File gốc và biến thể | Tập lớp × k × C | Kiểm định phương pháp |
| CLIP-L | CLS cuối | File gốc | C | Mô tả |
| Tham khảo: checkpoint công khai UnivFD, CNNDetection | Dùng nguyên | — | — | Chỉ tham khảo; ngưỡng chốt trên val như trên |
| Nếu kịp: nhiều lớp + phổ Fourier; DINOv3 ViT-L (`timm/vit_large_patch16_dinov3.lvd1689m`) | | | | Khám phá |

C ∈ {0,01; 0,1; 1}. Detector có tăng cường chạy với 3 seed sinh biến thể.

## 6. Phương pháp đề xuất

Đặc tả ở bước một:
1. **Chuẩn hóa:** `z = (f − μ) / σ`, với μ và σ tính trên ảnh gốc của tập train.
2. **Tìm hướng xử lý:** ở mỗi lượt, dùng ảnh của bốn nhóm train, cả thật lẫn giả, không dùng nhãn. Với mọi cặp (ảnh gốc, biến thể), tính hiệu `z(biến thể) − z(ảnh gốc)`. Xếp thành ma trận, chạy SVD **không trừ trung bình**, lấy k vector kỳ dị phải đầu làm các cột của U. k ∈ {8, 16, 32, 64}.
3. **Chiếu:** `P = I − U Uᵀ`, áp cho mọi đặc trưng đã chuẩn hóa (train, val, test, FFHQ).
4. **Bộ phân loại:** hồi quy logistic trên đặc trưng đã chiếu của ảnh gốc cộng biến thể; biến thể giữ nhãn của ảnh gốc.
5. **Chọn cấu hình, ngưỡng, seed:** như mục 5.

Trên lượt phát triển, trước khóa bước hai, nhóm chỉ được tinh chỉnh những chi tiết chưa ghi ở đây, ví dụ tìm U chung cho mọi lớp hay riêng từng lớp. Những gì đã ghi ở mục 3–6 không đổi. Mọi tinh chỉnh ghi vào mục 10.

**Mốc đi hay dừng** (chỉ dùng val của lượt phát triển, dưới điều kiện đồng nhất hóa): nếu phương pháp không hơn "nhiều lớp + tăng cường" ít nhất 0,01 AUROC trung bình, nhóm thôi dành thêm thời gian phát triển. Phương pháp vẫn chạy theo đặc tả đã khóa và vẫn được kiểm định; kết quả âm vẫn được báo.

## 7. Ba kiểm định xác nhận

Mỗi kiểm định trả lời một câu hỏi riêng, dùng mức 0,05 cho riêng câu hỏi đó. Không hiệu chỉnh đa kiểm định giữa ba câu hỏi. Kết quả nào cũng phải báo, kể cả âm hay chưa kết luận.

### 7.1. Kiểm định ảnh thật

- **Câu hỏi:** detector có thưởng kiểu lưu của ảnh thật không?
- **Detector:** DINOv3 cơ bản, 6 detector của 6 lượt, mỗi detector với ngưỡng của lượt đó.
- **Dữ liệu:** 1.000 ảnh FFHQ đăng ký trước, chín phiên bản mỗi ảnh (3.5).
- **Đại lượng:** với mỗi detector, BPCER của bản lưu kiểu ảnh thật trừ BPCER của bản gốc; lấy trung bình qua 6 detector.
- **Khoảng tin cậy:** bootstrap theo ảnh, ghép cặp, 2.000 lần, seed 2026, dùng chung một bộ chỉ số cho mọi phiên bản và mọi detector. Khoảng phân vị 95% và 90%.
- **Quy tắc kết luận,** xét theo thứ tự:
  1. **có hiệu ứng** nếu ước lượng ≤ −5 điểm phần trăm và cận trên của khoảng 95% < 0;
  2. nếu không, **không đáng kể** khi khoảng 90% nằm trọn trong (−5; +5) điểm phần trăm;
  3. còn lại là **chưa kết luận**.
- Nếu BPCER của bản gốc đã dưới 5%, nhánh 1 không thể xảy ra. Khi đó kết luận chỉ có thể là 2 hoặc 3, và thông tin chính đến từ sáu kiểu file ảnh giả.
- **Đối chứng dương:** chạy cùng phép thử cho detector phổ Fourier. Đối chứng dương đạt nếu ít nhất một phép so (bản lưu kiểu ảnh thật hoặc một trong sáu kiểu file ảnh giả, so với bản gốc) làm BPCER đổi ít nhất 5 điểm phần trăm, với khoảng 95% không chứa 0. Nếu không đạt, kết luận "không đáng kể" ở DINOv3 chỉ được báo như mô tả.
- **Báo kèm:**
  - hai phép so phụ: bản gốc so với bản chỉ resize (phần do kích thước), bản chỉ resize so với bản lưu kiểu ảnh thật (phần do nén JPEG);
  - BPCER của sáu kiểu file ảnh giả;
  - BPCER bản gốc;
  - số ảnh đổi quyết định theo từng chiều;
  - kết quả từng lượt;
  - độ dịch điểm trên thang logit.
- **Cách viết khi ra "không đáng kể":** "không thấy detector thưởng kiểu lưu JPEG 244 px trên FFHQ, ở các ngưỡng đã chốt". Không viết "detector không học lối tắt".
- **Giả thuyết ghi trước:** STYLEGAN có trong train ở lượt 2–5 nhưng không có ở lượt 1 và 6, nên kết quả hai nhóm lượt này có thể khác nhau.

### 7.2. Kiểm định ngụy trang

- **Câu hỏi:** chỉ lưu lại ảnh giả theo kiểu ảnh thật thì thêm bao nhiêu ảnh giả lọt qua?
- **Detector:** DINOv3 cơ bản.
- **Dữ liệu:** tập test của từng lượt; ảnh AI qua điều kiện ngụy trang (3.4), ảnh thật giữ nguyên.
- **Đại lượng:** với mỗi generator, APCER sau ngụy trang trừ APCER trên file gốc, ở ngưỡng đã chốt. Trung bình trong nhóm, rồi trung bình 6 nhóm.
- **Quy tắc kết luận:** **có hiệu ứng** nếu trung bình ≥ 5 điểm phần trăm **và** kiểm định đổi dấu (mục 8) cho p ≤ 0,05.
- **Báo kèm:**
  - 6 hiệu số và số nhóm cùng chiều;
  - APCER trước và sau;
  - BPCER thực đo trên test;
  - tách riêng generator gốc JPEG (DCFace, STYLEGAN, VQGAN, Palette, bị nén lần hai) và generator gốc PNG;
  - kiểm tra ArcFace trên một mẫu (ngưỡng và cỡ mẫu ở mục 10).
- Phép thử này không tách được "detector học lối tắt" khỏi "phép nén xóa dấu vết thật"; kiểm định ảnh thật mới tách được.

### 7.3. Kiểm định phương pháp

- **Câu hỏi:** xóa hướng xử lý có giúp hơn chỉ dùng đặc trưng nhiều lớp và tăng cường không?
- **So sánh:** phương pháp đề xuất so với "nhiều lớp + tăng cường". Mỗi bên tự chọn cấu hình theo mục 5.
- **Đại lượng:** hiệu AUROC dưới điều kiện xử lý chưa gặp, lấy trung bình hai chuỗi. Trung bình 3 seed, rồi trung bình trong nhóm, rồi trung bình 6 nhóm.
- **Quy tắc kết luận:** **phương pháp hơn** nếu trung bình ≥ 0,02 **và** kiểm định đổi dấu cho p ≤ 0,05. Nếu trung bình ≥ 0,02 nhưng p > 0,05, dùng câu viết sẵn ở mục 8.
- **Báo kèm:**
  - từng chuỗi riêng (nếu hai chuỗi ngược chiều, bài phải nói rõ kết quả phụ thuộc chuỗi xử lý);
  - 6 hiệu số và số nhóm cùng chiều;
  - APCER khi ngụy trang;
  - AUROC trên file gốc.
- So với "DINOv3 + tăng cường" chỉ là khám phá.

## 8. Thống kê chung

- **Đơn vị suy luận là 6 nhóm**, không phải 14 generator. Giá trị của một nhóm là trung bình các generator trong nhóm; giá trị tổng là trung bình 6 nhóm, báo kèm giá trị nhỏ nhất và lớn nhất.
- **So hai detector hay hai điều kiện:** kết quả chính là 6 hiệu số, trung bình của chúng và số nhóm cùng chiều. Kèm theo là kiểm định đổi dấu một phía trên 6 hiệu số (64 cách đổi dấu).
- **p của kiểm định đổi dấu là xấp xỉ.** Sáu lượt dùng chung nhóm train, nên các hiệu số không đổi dấu độc lập dưới giả thuyết không. Ghi rõ điều này trong bài.
- Các ngưỡng 5 điểm phần trăm và 0,02 AUROC là tiêu chí cho ước lượng điểm. "Chưa kết luận" không có nghĩa là không có hiệu ứng.
- **Câu viết sẵn** khi hiệu trung bình đạt ngưỡng nhưng p > 0,05: "k/6 nhóm cùng chiều, ước lượng X, chưa đủ bằng chứng để kết luận".
- **AUROC theo từng generator:** ảnh thật test của nhóm so với ảnh AI của generator đó. Khoảng 95% bằng bootstrap 2.000 lần, seed 2026, lấy mẫu riêng trong từng lớp:
  - ảnh thật lấy mẫu lại theo khóa người;
  - ảnh AI của StableDiffusion1.5 và StableDiffusion_Inpainting theo khóa người, các generator khác theo ảnh;
  - khi so hai detector hay hai điều kiện, dùng chung một bộ chỉ số lấy mẫu.
- **APCER** theo từng generator ở ngưỡng đã chốt; luôn báo kèm AUROC.
- **Dòng độ nhạy:** mọi kết quả chính tính thêm một lần sau khi bỏ khỏi phần chấm điểm nhóm 6, StableDiffusion_Inpainting và mọi ảnh còn lại trùng pilot v1 (2.628 ảnh).
- **Phạm vi kết luận:** 14 generator này với cách chia này, không phải mọi generator mới.
- Số liệu để 3 chữ số thập phân.

## 9. Phân tích mô tả và khám phá (định trước, không kiểm định)

**9.1. Probe lịch sử xử lý trên FFHQ** (tập probe, tài liệu thiết kế mục 8.5):
- Lớp A: bản lưu kiểu ảnh thật. Lớp B: mỗi ảnh một kiểu file ảnh giả, sáu kiểu chọn đều.
- Mỗi kiểu file một probe riêng: hồi quy logistic (C = 1), A so với B của đúng kiểu đó, dùng bản A của chính các ảnh ấy. Fit trên phần fit.
- **Độ tách** = max(AUROC, 1 − AUROC), kèm khoảng tin cậy bootstrap theo ảnh.
- **Chọn (s, q) cho đồng nhất hóa:**
  - dùng đặc trưng của DINOv3 cơ bản, đo trên phần chọn tham số;
  - xét s ∈ {192, 160, 128, 112}, q ∈ {95, 90, 85}, s lớn trước rồi q lớn trước;
  - chọn cặp đầu tiên mà sau khi cả hai lớp qua chuẩn hóa, kiểu file có độ tách cao nhất vẫn ≤ 0,55;
  - nếu không cặp nào đạt, lấy cặp có độ tách cao nhất (theo kiểu) thấp nhất, ghi vào phần giới hạn.
- **Đo mức lộ** trên phần báo cáo, cho DINOv3 lớp cuối, nhiều lớp, sau khi chiếu, CLIP-L, phổ Fourier. Đo trên file gốc, sau chuẩn hóa, và sau từng chuỗi xử lý chưa gặp (cả hai lớp cùng qua chuỗi đó).
- **Probe cho kiểm tra cơ chế:** lớp A so với ảnh qua chuỗi xử lý chưa gặp, trước và sau khi chiếu.

**9.2. Mọi detector dưới bốn điều kiện:** AUROC theo generator, APCER, BPCER thực đo.

**9.3. Lối tắt còn sót ở mức file:** chạy lại các bộ phân loại metadata của kiểm toán (cùng sáu lượt chia, gồm dung lượng và byte trên điểm ảnh) trên file đầu ra của từng điều kiện, đọc theo |AUROC − 0,5|. Phép này chấm trên file test, nên chỉ chạy sau khi khóa bước hai. Trước đó chỉ được thử trên val của lượt phát triển.

**9.4. Kiểm tra cơ chế của phép chiếu**, đặt cạnh "nhiều lớp + tăng cường":
- probe 9.1 trước và sau khi chiếu;
- đối chứng ảnh thật chạy lại cho phương pháp;
- tổng bình phương độ dịch trên các cặp không dùng để ước lượng U (biến thể của ảnh val);
- đối chứng hướng ngẫu nhiên: U thay bằng k hướng trực chuẩn ngẫu nhiên, 3 lần rút;
- cặp cố định: cùng tập lớp và C đã chọn, k đã chọn so với k = 0;
- cosine giữa các hướng trong U và vector trọng số của hồi quy logistic trên file gốc, không tăng cường.

**9.5. Ablation**, đều trên đặc trưng đã lưu:
- lớp cuối hay nhiều lớp × có hay không tăng cường × có hay không xóa hướng (8 cấu hình);
- **cách gộp patch**, cho "nhiều lớp + tăng cường" và phương pháp:
  - CLS nối gộp trung bình (mặc định);
  - thêm gộp lớn nhất;
  - thêm gộp top-k với k = 10.

  Giữ nguyên tập lớp, C và k đã chọn cho cấu hình mặc định ở từng lượt; U ước lượng lại trên đặc trưng mới. Xem riêng SD Inpainting, Palette, AttGAN, STARGAN, STGAN. Chạy cả đối chứng ảnh thật cho hai dòng thêm;
- nguồn ước lượng hướng: hai lớp hay chỉ ảnh thật train;
- chuẩn hóa dữ liệu (không/có) × phương pháp (không/có), nếu đủ thời gian.

## 10. Bước hai (điền trưa 04/12, trước khi chấm test)

| Mục | Giá trị |
|---|---|
| (s, q) của đồng nhất hóa, chọn bằng probe 9.1 | _(điền)_ |
| Độ tách cao nhất theo kiểu file tại (s, q) đã chọn | _(điền)_ |
| Mốc đi hay dừng: AUROC trung bình của phương pháp trừ "nhiều lớp + tăng cường", val lượt 5, đồng nhất hóa | _(điền)_ |
| Tinh chỉnh phương pháp trên lượt phát triển (mục 6) | _(điền, hoặc "không có")_ |
| Chuỗi xử lý chưa gặp thứ hai chạy được không | _(điền)_ |
| Ngưỡng ArcFace giữ danh tính, cỡ mẫu, cách tính ca không phát hiện được mặt | _(Nguyên điền)_ |
| Script chọn cấu hình và chấm điểm: đường dẫn | _(điền)_ |

## 11. Quy tắc dùng dữ liệu

- Mọi việc làm bằng tay (thử biến thể, thử tập lớp, xem phép chiếu có tác dụng không, mốc đi hay dừng, thử đối chứng ảnh thật) chỉ được nhìn val của lượt 5 và tập FFHQ phát triển.
- Năm lượt còn lại chọn cấu hình và ngưỡng tự động bằng script đã khóa. Không ai xem số liệu val của các lượt này trước khi chạy test.
- Trích đặc trưng của ảnh test và ảnh FFHQ trước giờ khóa thì được, vì trích đặc trưng không cho ra điểm số.
- Chấm test và tập FFHQ đăng ký trước chỉ làm sau khi khóa bước hai, mỗi detector và điều kiện đúng một lần.
- Tập FFHQ đăng ký trước và phần báo cáo của tập probe không được dùng cho bất kỳ quyết định phát triển nào.
- Không tập nào trong v2 được gọi là "test độc lập hoàn toàn" khi viết bài, vì 4.451 ảnh đã có mặt trong pilot v1.

## 12. Ghi nhận khóa

| Bước | Giờ khóa (giờ Việt Nam) | Mã commit | Người duyệt |
|---|---|---|---|
| Một | | | |
| Hai | | | |

## 13. Thay đổi sau khi khóa

| Thời điểm | Thay đổi | Lý do | Phần chuyển thành khám phá |
|---|---|---|---|
| | | | |
