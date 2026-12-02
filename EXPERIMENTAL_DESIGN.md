# FaceTrace v2 — Thiết kế thí nghiệm và phương pháp

**Đích:** hội nghị WISTP 2027, bài ngắn tối đa 8 trang (định dạng Springer LNCS, không tính tài liệu tham khảo). Phản biện ẩn danh hai chiều, nộp qua EDAS.

**Hạn nộp:** 23:59 ngày 09/12/2026 giờ AoE (18:59 ngày 10/12 giờ Việt Nam). Nhóm định nộp trước 12:00 ngày 09/12.

**Trạng thái:** bản kế hoạch ngày 01/12/2026, cập nhật ngày 02/12/2026 sau ba lượt nhận xét thiết kế, **chưa khóa**. Ba lựa chọn về trích đặc trưng đã chốt ngày 02/12 (mục 17). Các mục ghi "chờ chốt" cần nhóm quyết trước khi khóa (mục 17). Những gì đổi so với bản 01/12 và so với PROPOSAL nằm ở mục 19.

**Quan hệ với `PREREGISTRATION.md`:** phần đặc tả của tài liệu này (dữ liệu, phép xử lý, detector, phương pháp, kiểm định, quy tắc dùng dữ liệu) được chép sang `PREREGISTRATION.md` để khóa. Sau khi khóa, ở mọi điểm đã khóa thì `PREREGISTRATION.md` là chuẩn; tài liệu này giữ phần lý do, bối cảnh, rủi ro và lịch, và vẫn được cập nhật.

**Cách đọc:** tài liệu này viết để đọc một mình là đủ hiểu toàn bộ vấn đề.
- Mục 1–5: bối cảnh, dữ liệu, những gì đã biết.
- Mục 6: câu hỏi nghiên cứu và kịch bản thí nghiệm, **đọc mục này trước nếu chỉ có ít thời gian**.
- Mục 7–10: phương pháp, cách đánh giá, kiểm định.
- Mục 11–17: quy tắc, hạ tầng, phân công, rủi ro, việc cần chốt.
- Mục 18–19: bài liên quan, nhật ký thay đổi.

Đường dẫn file trong repo chỉ để biết dữ liệu nằm ở đâu, không cần mở ra mới hiểu.

**Lưu ý chính sách:** CFP của WISTP chỉ cho dùng GenAI để sửa ngôn ngữ và hỗ trợ code thông thường, không cho tạo nội dung nghiên cứu, kết quả hay trích dẫn, và yêu cầu khai báo. Tài liệu này là kế hoạch nội bộ, không phải nội dung bài.
- Hướng phương pháp ở mục 8 phải do nhóm (Linh và mentor) chọn và đứng tên.
- Phần lập kế hoạch có trợ giúp của AI cần khai báo theo hướng dẫn của mentor.
- Danh sách bài báo ở mục 18 chỉ là chỉ dẫn; nhóm phải tự đọc và xác minh trước khi trích dẫn.

---

## 1. Bối cảnh

### 1.1. Bài toán

**Cho một ảnh khuôn mặt, xác định ảnh đó là ảnh thật (chụp người thật) hay ảnh do AI tạo hoặc chỉnh sửa.** Ảnh AI gồm hai loại:
- ảnh sinh hoàn toàn bằng GAN hay mô hình khuếch tán;
- ảnh thật bị AI chỉnh sửa một phần (đổi thuộc tính khuôn mặt, vẽ lại một vùng).

Về an ninh, ảnh mặt giả dùng được để mạo danh: tạo tài khoản giả, vượt bước xác minh danh tính qua ảnh (eKYC), lừa đảo. Detector chỉ có ích nếu bắt được ảnh từ những generator **nó chưa từng thấy khi huấn luyện**, vì kẻ tấn công luôn dùng được generator mới. Bài gọi khả năng này là **tổng quát sang generator chưa gặp**.

### 1.2. FaceTrace v1 và vấn đề được phát hiện

FaceTrace v1 là báo cáo trước đó của nhóm. Mô hình có ba nhánh trên ảnh đầu vào 224×224:
- **Global:** vector CLS của DINOv3 (một mô hình thị giác tự giám sát của Meta), backbone đóng băng.
- **Local:** trung bình các vector patch của DINOv3.
- **Forensic:** phổ Fourier lấy trung bình theo bán kính (Radial FFT, 192 chiều).

Mỗi nhánh có một MLP riêng. Xác suất của các nhánh được lấy trung bình để ra kết quả cuối.

**Dữ liệu v1:** 32.000 ảnh lấy từ bộ AI-Face, 8 generator, chia theo generator:

| Tập | Generator |
|---|---|
| Train | StableDiffusion1.5, stylegan3, latent_diffusion, VQGAN |
| Val | AttGAN, Palette |
| Test | STARGAN, StableDiffusion_Inpainting |

Ảnh thật ở cả ba tập đều lấy từ IMDB-WIKI (ảnh người nổi tiếng).

**Ngày 26/11/2026, mentor chỉ ra:** ảnh thật trong v1 đều là file JPG, còn ảnh AI ở tập test đều là file PNG. Kiểm tra thêm cho thấy mỗi nguồn ảnh có một kích thước riêng. Vậy chỉ cần nhìn **định dạng và kích thước file** là đoán được nhãn, không cần nhìn nội dung ảnh. Trên đúng cách chia của v1:

| Quy tắc chỉ dùng thông tin file | Balanced Accuracy (train / val / test) |
|---|---|
| "File PNG là ảnh AI" | 0,875 / 0,750 / **1,000** |
| "Kích thước khác 244×244 là ảnh AI" | 0,750 / **1,000** / 0,750 |
| Hai quy tắc trên ghép lại (cây quyết định hai tầng, chỉ học từ train) | **1,000 / 1,000 / 1,000** |

**v1 còn có ba dấu hiệu khác cho thấy mô hình có thể học thông tin xử lý file thay vì dấu vết của generator:**
- Nhánh Forensic có AUROC 0,970 trên test, nhưng tụt xuống **0,460** (thấp hơn đoán ngẫu nhiên) khi ảnh test bị nén JPEG chất lượng 70.
- Hồi quy logistic chỉ dùng dung lượng file đạt Balanced Accuracy 0,748 trên val nhưng AUROC chỉ 0,538. Lý do: ở train, ảnh AI phần lớn là PNG nặng hơn ảnh thật, nên mô hình học quy tắc "file nặng là ảnh AI". Quy tắc này bắt gần hết AttGAN (PNG, nặng) nhưng bỏ sót gần hết Palette (JPG, nhẹ hơn ảnh thật): tính riêng thì AUROC của AttGAN gần 1,0, của Palette rất thấp. Con số gộp che mất hiện tượng này.
- Khoảng tin cậy của v1 lấy mẫu lại theo ảnh nên chỉ rộng khoảng ±0,004 AUROC. Trong khi đó cùng nhánh Local, hai generator test chênh nhau 0,071 AUROC (0,921 trên STARGAN, 0,993 trên SD Inpainting). Với chỉ 2 generator test, không thể kết luận gì về "generator chưa gặp".

### 1.3. Lối tắt là gì, và vì sao nguy hiểm

**Lối tắt** là một đặc điểm tình cờ trùng với nhãn trong dữ liệu, không phải bản chất của vấn đề. Ở đây, ảnh thật đều là JPEG 244 px còn ảnh AI có định dạng và kích thước khác. Mô hình học lối tắt sẽ:
1. đạt điểm cao trên benchmark nhưng điểm đó không phản ánh khả năng phát hiện ảnh AI;
2. **bị né rất rẻ:** kẻ tấn công chỉ cần lưu ảnh giả thành JPEG 244 px giống ảnh thật.

Mô hình không đọc trực tiếp đuôi file hay dung lượng: nó nhận ma trận điểm ảnh. Nhưng nén JPEG và resize **để lại dấu vết trong điểm ảnh**:
- nén để lại khối 8×8 và mất chi tiết cao tần;
- resize để lại dấu vết nội suy;
- ảnh gốc nhỏ bị phóng to thì thiếu chi tiết.

Vì vậy cần phân biệt:
- **Thông tin chỉ có trong file** (đuôi, EXIF, dung lượng): mô hình điểm ảnh không thấy.
- **Dấu vết của lịch sử xử lý** (nén, resize): mô hình điểm ảnh thấy được và có thể học.

"Metadata đoán được nhãn" chưa chứng minh "mô hình điểm ảnh dùng lối tắt". Điều đó phải kiểm tra bằng thí nghiệm riêng (mục 7).

### 1.4. Định vị của bài v2 (đề xuất, chờ chốt ở mục 17)

Xương sống của bài là **một quy trình đánh giá** detector ảnh khuôn mặt do AI tạo, khi dữ liệu huấn luyện để lộ nhãn qua kiểu lưu file. Quy trình gồm ba phần:
1. kiểm toán: file có lộ nhãn không (đã làm xong, mục 4);
2. xác nhận: detector nhìn điểm ảnh có dùng lối tắt đó không, và kẻ tấn công lợi dụng được bao nhiêu (mục 7);
3. đánh giá lại: khi mọi file, thật lẫn giả, qua cùng một phép xử lý chưa gặp, các detector còn phát hiện được bao nhiêu, và còn sót bao nhiêu lối tắt (mục 9).

Phương pháp xóa hướng xử lý (mục 8) là phần thứ hai: một cách sửa tuyến tính, có kiểm định riêng. Bài được viết sẵn cho cả hai kết quả của kiểm định đó, nên không cần "lùi về" giữa chừng.

Lý do: phần kiểm toán và phần xác nhận gần như chắc chắn ra kết quả. Phần phương pháp chỉ có 6 nhóm để kiểm định (mục 9.4), nên khả năng ra "chưa kết luận" cao.

Bài **không** nhận các điều sau là đóng góp mới:
- phát hiện thiên lệch JPEG hay kích thước (đã có bài trước, mục 5);
- đổi backbone;
- ghép các kỹ thuật có sẵn.

---

## 2. Thuật ngữ

| Thuật ngữ | Nghĩa trong tài liệu này |
|---|---|
| Generator | Mô hình hay công cụ tạo ảnh AI (StyleGAN, Stable Diffusion…) |
| Generator chưa gặp | Generator không có ảnh nào trong tập huấn luyện của detector |
| Nhóm, lượt chia | 14 generator chia thành 6 nhóm. Mỗi lượt chia lấy một nhóm làm test, một nhóm làm val, bốn nhóm còn lại làm train (mục 3.3) |
| Backbone đóng băng | Mô hình đã huấn luyện sẵn, giữ nguyên trọng số, chỉ dùng để trích đặc trưng |
| DINOv3 ViT-B/16 | Bản cỡ vừa của DINOv3 (12 lớp transformer, vector 768 chiều, mỗi patch 16×16 điểm ảnh). Ảnh 224×224 cho 196 patch |
| Token CLS, token patch, token register | CLS là vector tóm tắt cả ảnh. Patch là vector của từng ô ảnh. Register là vài vector phụ DINOv3 dùng nội bộ, không ứng với vùng ảnh nào |
| Lớp (của backbone) | DINOv3 ViT-B/16 có 12 khối transformer xếp nối tiếp. Sau mỗi khối đều có đủ một token CLS và 196 token patch, nên có 12 "phiên bản" đặc trưng của cùng một ảnh. "Lớp 6" là đầu ra của khối thứ 6. Lớp giữa giữ nhiều chi tiết cấp điểm ảnh hơn lớp cuối |
| Gộp patch (pooling) | Cách biến 196 token patch thành một vector, làm riêng cho từng chiều trong 768 chiều. Gộp trung bình (mean pooling) lấy trung bình của 196 ô. Gộp lớn nhất (max pooling) lấy giá trị lớn nhất, tức chỉ nhìn ô nổi bật nhất. Gộp top-k lấy trung bình của k giá trị lớn nhất, nằm giữa hai cách trên: k = 1 là gộp lớn nhất, k = 196 là gộp trung bình |
| Phổ Fourier theo bán kính | Đặc trưng của nhánh Forensic ở v1: nhân ảnh 224×224 với cửa sổ Hann, lấy biến đổi Fourier, rồi lấy trung bình log biên độ trong từng vành tần số. 64 vành cho mỗi kênh màu, tổng 192 số (`src/models/spectral.py`) |
| Đối chứng dương | Một trường hợp biết chắc có hiệu ứng, chạy cùng phép thử để chứng tỏ phép thử đủ nhạy. Nếu phép thử không bắt được hiệu ứng ở đối chứng dương, kết quả "không có hiệu ứng" ở chỗ khác không có giá trị |
| Kiểu file | Tổ hợp định dạng, kích thước và thông số nén của một nguồn ảnh. 14 generator chỉ có 6 kiểu file khác nhau (mục 8.5) |
| Lượt phát triển | Lượt chia duy nhất mà nhóm được xem số liệu val khi phát triển và chỉnh thiết kế bằng tay (mục 11) |
| Hồi quy logistic | Bộ phân loại tuyến tính đơn giản, cho kết quả tất định. Huấn luyện bộ phân loại tuyến tính trên đặc trưng đóng băng là cách UnivFD và nhiều bài gần đây dùng |
| AUROC | Xác suất một ảnh AI ngẫu nhiên được chấm "giả" cao hơn một ảnh thật ngẫu nhiên. 0,5 là đoán bừa, 1,0 là tách hoàn hảo. Không phụ thuộc ngưỡng |
| Balanced Accuracy | Trung bình của tỷ lệ bắt đúng ảnh AI và tỷ lệ nhận đúng ảnh thật, ở một ngưỡng cụ thể |
| APCER | Tỷ lệ ảnh AI bị nhận nhầm là ảnh thật, tức tỷ lệ tấn công lọt qua (tên theo chuẩn ISO/IEC 30107-3) |
| BPCER | Tỷ lệ ảnh thật bị nhận nhầm là ảnh AI, tức tỷ lệ người thật bị từ chối |
| Ngưỡng BPCER 5% | Ngưỡng chọn sao cho 5% ảnh thật của tập val bị từ chối. Chốt trên val rồi giữ nguyên khi test |
| Chất lượng JPEG, lấy mẫu màu | Chất lượng 1–100 quyết định mức nén. Lấy mẫu màu 4:2:0 giảm độ phân giải kênh màu, 4:4:4 giữ nguyên |
| Nén hai lần | Ảnh đã là JPEG bị lưu JPEG thêm lần nữa. Để lại dấu vết khác với nén một lần |
| Độ dịch điểm | Điểm "giả" của detector trên ảnh đã biến đổi trừ điểm trên chính ảnh đó trước biến đổi. Tính theo từng cặp ảnh, như bài BIAS-ID |
| SVD không trừ trung bình, phép chiếu | Với một tập vector độ dịch (đặc trưng sau xử lý trừ đặc trưng trước xử lý), SVD không trừ trung bình tìm k hướng chứa nhiều nhất tổng bình phương độ dịch, kể cả hướng dịch chung mà mọi cặp cùng đi theo. PCA thì trừ trung bình trước, nên có thể bỏ mất đúng hướng dịch chung đó. Phép chiếu `P = I − U Uᵀ` xóa thành phần của vector nằm trên các hướng trong U |
| Bootstrap | Lấy mẫu lại có hoàn lại nhiều lần để ước lượng khoảng tin cậy. Khi nhiều ảnh thuộc cùng một người, lấy mẫu lại theo người (theo cụm danh tính), không theo ảnh, nếu không khoảng tin cậy sẽ hẹp hơn thực tế |
| Kiểm định đổi dấu | Kiểm định cho n hiệu số: đổi dấu từng hiệu số, xem hiệu số trung bình thật lớn đến đâu so với mọi cách đổi dấu. Với 6 hiệu số có 64 cách đổi dấu, nên p nhỏ nhất là 1/64 ≈ 0,016. p chỉ chính xác khi, dưới giả thuyết không, mỗi hiệu số đổi dấu được độc lập với các hiệu số khác. Ở đây 6 lượt chia dùng chung dữ liệu train nên điều đó không được bảo đảm, và p chỉ là xấp xỉ (mục 9.4) |
| Khóa thiết kế | Ghi lại câu hỏi, cách đo và quy tắc kết luận, có ngày giờ và mã commit, **trước khi** tính bất kỳ điểm nào trên test. Để không chọn cách phân tích theo kết quả |

---

## 3. Dữ liệu

### 3.1. Nguồn dữ liệu

**AI-Face** là bộ dữ liệu công khai về ảnh khuôn mặt do AI tạo (nhóm Purdue M2, kho `Purdue-M2/AI-Face-FairnessBench`), giấy phép CC BY-NC-ND 4.0. Bộ này có 18 nguồn ảnh AI (10 GAN, 8 mô hình khuếch tán), ảnh thật và một phần video. Nhóm dùng:
- 16 nguồn ảnh AI. Ba công cụ thương mại (DALL-E 2, IF, Midjourney) mỗi công cụ có dưới 1.000 ảnh, nên gộp thành một generator `commercial_tools`. Còn lại **14 generator**.
- Hai nguồn ảnh thật: **IMDB-WIKI** (238.955 ảnh người nổi tiếng, chỉ được dùng cho nghiên cứu học thuật) và **FFHQ** (70.000 ảnh).

Nhóm không dùng ProGAN (97,8 GB), StyleGAN2 (18,4 GB) và phần video vì quá nặng.

Mọi dataset trên Kaggle để **private**. Không commit ảnh, đặc trưng hay checkpoint.

### 3.2. Mỗi nguồn có đúng một kiểu file

Nhóm đã đọc toàn bộ 936.267 file của 16 nguồn ảnh AI và imdb_wiki; FFHQ là 70.000 file PNG 1024. Mỗi nguồn có đúng một định dạng và một kích thước. Không nguồn nào có EXIF, hồ sơ màu ICC hay chú thích văn bản trong PNG. Mọi ảnh là RGB và vuông. (Bảng đầy đủ: `results/audit/aiface_metadata_by_source.csv`.)

| Nguồn | Nhãn | Số ảnh trong kho | Định dạng | Kích thước | Chất lượng JPEG, lấy mẫu màu | Dung lượng trung vị |
|---|---|---|---|---|---|---|
| imdb_wiki | thật | 238.955 | JPEG | 244 | 95, 4:2:0 | 20 KiB |
| FFHQ | thật | 70.000 | PNG | 1024 | — | — |
| DCFace | AI | 529.981 | JPEG | 112 | 95, 4:2:0 | 4,5 KiB |
| STYLEGAN | AI | 9.999 | JPEG | 1024 | 98, 4:4:4 | 582 KiB |
| VQGAN | AI | 50.000 | JPEG | 200 | ngẫu nhiên 65–99, 4:2:0 | 8,9 KiB |
| Palette | AI | 6.000 | JPEG | 200 | ngẫu nhiên 65–99, 4:2:0 | 7,8 KiB |
| StableDiffusion1.5 | AI | 18.111 | PNG | 244 | — | 96 KiB |
| StableDiffusion_Inpainting | AI | 20.989 | PNG | 244 | — | 86 KiB |
| commercial_tools (DALL-E 2, IF, Midjourney) | AI | 809 | PNG | 244 | — | 83–104 KiB tùy công cụ |
| stylegan3 | AI | 26.770 | PNG | 244 | — | 108 KiB |
| latent_diffusion | AI | 20.000 | PNG | 256 | — | 115 KiB |
| AttGAN | AI | 6.005 | PNG | 256 | — | 83 KiB |
| STARGAN | AI | 5.648 | PNG | 256 | — | 91 KiB |
| MMD_GAN, MSG_STYLE_GAN, STGAN | AI | 1.000 mỗi nguồn | PNG | 160 | — (gần như không nén, 3 byte/điểm ảnh) | 75 KiB |

**Ghi chú về nguồn gốc:**
- StableDiffusion1.5 và StableDiffusion_Inpainting của AI-Face là vùng mặt cắt ra từ bộ DeepFakeFace, dựng từ ảnh Wikipedia.
- Palette và VQGAN là bản sao file của bộ ArtiFact, đã thu về 200 px và nén JPEG với chất lượng ngẫu nhiên.
- AttGAN, STARGAN, STGAN chỉnh sửa thuộc tính khuôn mặt trên ảnh thật (CelebA). StableDiffusion_Inpainting và Palette vẽ lại một vùng ảnh. Các generator còn lại sinh cả khuôn mặt.

### 3.3. Thiết kế dữ liệu chính

**File:** `manifests/aiface_main.csv`, 47.356 ảnh.

- **Ảnh AI:** khoảng 2.000 ảnh mỗi generator. MMD_GAN, MSG_STYLE_GAN, STGAN chỉ có 1.000; commercial_tools có 809; SD Inpainting còn 1.869 sau khi lọc trùng người.
- **Ảnh thật:** chỉ lấy từ IMDB-WIKI. Mỗi nhóm có số ảnh thật bằng số ảnh AI, nên mọi tập đều theo tỷ lệ 1:1.
- **Chia theo danh tính:**
  - không người nào xuất hiện ở hai nhóm;
  - ảnh thật của người đã có trong ảnh AI bị bỏ (168 ảnh);
  - SD1.5 và SD Inpainting dựng từ cùng ảnh Wikipedia nên 131 ảnh Inpainting trùng người với SD1.5 bị bỏ;
  - những người có chung một ảnh (ảnh chụp chung, trang trùng) được tính là một người.
  - Trong cùng một nhóm, một người vẫn có thể có nhiều ảnh: ảnh thật có 8.095 khóa người, 3.310 khóa có từ hai ảnh trở lên, nhiều nhất 74 ảnh cho một khóa. Vì vậy khoảng tin cậy lấy mẫu lại theo người (mục 9.4).
  - Khóa người chỉ có cho imdb_wiki, StableDiffusion1.5 và StableDiffusion_Inpainting. Các phát biểu về danh tính chỉ đúng trong phạm vi các khóa này và các cặp đã kiểm tra bằng perceptual hash.
- **Chống trùng:** kiểm tra bằng perceptual hash ngưỡng 2 bit, không có cặp ảnh trùng nào nằm ở hai nhóm khác nhau.
- **Kiểm tra đọc:** toàn bộ ảnh đã được đọc và giải mã trên Kaggle, 0 lỗi.

**Sáu nhóm generator:**

| Nhóm | Generator | Số ảnh AI | Số ảnh thật |
|---|---|---|---|
| 1 | STGAN (PNG 160), STYLEGAN (JPEG Q98 4:4:4, 1024), commercial_tools (PNG 244) | 3.809 | 3.809 |
| 2 | latent_diffusion (PNG 256), stylegan3 (PNG 244), VQGAN (JPEG 65–99, 200) | 6.000 | 6.000 |
| 3 | AttGAN (PNG 256), StableDiffusion1.5 (PNG 244) | 4.000 | 4.000 |
| 4 | MMD_GAN (PNG 160), StableDiffusion_Inpainting (PNG 244) | 2.869 | 2.869 |
| 5 | DCFace (JPEG Q95 4:2:0, 112), MSG_STYLE_GAN (PNG 160) | 3.000 | 3.000 |
| 6 | Palette (JPEG 65–99, 200), STARGAN (PNG 256) | 4.000 | 4.000 |

**Sáu lượt chia** (`manifests/folds.csv`): ở lượt k, nhóm k làm test, nhóm k+1 làm val (lượt 6 lấy nhóm 1 làm val), bốn nhóm còn lại làm train. Như vậy:
- mỗi generator được test đúng một lần, khi chưa có trong train;
- 14 generator đều có kết quả "chưa gặp", thay vì chỉ 2 như v1.

**Lịch sử dùng ảnh.** Đối chiếu `image_id` giữa `manifests/aiface_main.csv` và `manifests/aiface_pilot_v1.csv`: **4.451 ảnh** của thiết kế chính đã có mặt trong pilot v1.

| Vai trò ở v1 | Ảnh thật | Ảnh AI |
|---|---|---|
| Train | 805 | 660 (latent_diffusion 211, StableDiffusion1.5 219, stylegan3 150, VQGAN 80) |
| Val | 393 | 1.306 (AttGAN 647, Palette 659) |
| Test | 391 | 896 (STARGAN 696, StableDiffusion_Inpainting 200) |

Ảnh thật trùng v1 rải ở cả sáu nhóm. Kết quả v1 trên các ảnh val và test này đã được nhóm xem, và thiết kế v2 được dựng sau khi xem.

**Dòng độ nhạy:** mọi kết quả chính có thêm một dòng tính lại sau khi bỏ khỏi phần chấm điểm:
- nhóm 6, vì là val của lượt phát triển (mục 11), và gồm Palette, STARGAN đã xem ở v1;
- StableDiffusion_Inpainting, đã xem ở test v1;
- mọi ảnh còn lại trùng pilot v1 theo `image_id`. Sau hai bước trên còn 2.628 ảnh, gồm 323 ảnh thật từng ở test v1 và 647 ảnh AttGAN từng ở val v1.

Câu "chưa có detector nào chạy trên ảnh test" (mục 4.4) chỉ đúng với detector của v2.

### 3.4. Ảnh thật FFHQ

FFHQ là ảnh khuôn mặt chất lượng cao lưu PNG 1024×1024, tức **không bị nén mất dữ liệu ở bước lưu cuối**. Ảnh gốc lấy từ Flickr, rồi được căn chỉnh và resize lên 1024, nên dấu vết nén ban đầu đã bị làm mờ đi nhiều. Grommelt và cộng sự (mục 5) cũng dùng FFHQ làm ảnh thật "chưa nén" theo cách này. Nhóm đọc bản gốc trên Kaggle (`rahulbhalley/ffhq-1024x1024`, dataset công khai của người khác): cùng 70.000 ảnh và cùng tổng dung lượng với thư mục FFHQ của AI-Face.

Trong v2, FFHQ chỉ dùng làm **đối chứng ảnh thật** (mục 7) và cho **probe lịch sử xử lý** (mục 8.5). **Không bao giờ dùng FFHQ để huấn luyện detector.** Vì thế với mọi detector trong bài, FFHQ là ảnh thật chưa gặp.

Ba tập FFHQ rời nhau, lấy lần lượt bằng seed cố định, không trùng ảnh:

| Tập | Số ảnh | Seed | Dùng để |
|---|---|---|---|
| Phát triển | 300 | 2 | Thử phép đối chứng ảnh thật trước khi khóa |
| Đối chứng đăng ký trước | 1.000 | 0 | Kiểm định ảnh thật (mục 10). Chỉ chấm điểm sau khi khóa |
| Probe | 3.000 | 1 | Probe lịch sử xử lý (mục 8.5) |

Danh sách ảnh của ba tập (và ba phần của tập probe) được lưu thành file, ghi sha256 vào `PREREGISTRATION.md` khi khóa bước một. Script kiểm tra tự động rằng các tập không giao nhau.

### 3.5. Các thiết kế phụ, chỉ dùng cho kiểm toán

| Thiết kế | Nội dung | Mục đích |
|---|---|---|
| Cân bằng định dạng | Cùng ảnh AI và cùng nhóm với thiết kế chính. Ảnh thật trộn imdb_wiki (JPEG) và FFHQ (PNG) sao cho trong mỗi nhóm tỷ lệ JPEG/PNG của ảnh thật bằng của ảnh AI | Xem cân bằng định dạng có gỡ được lối tắt không |
| Chỉ JPEG | 4 generator JPEG (STYLEGAN, VQGAN, DCFace, Palette) với ảnh thật imdb_wiki, 16.000 ảnh | Như trên, chỉ với ảnh JPEG |
| Pilot v1 | 32.000 ảnh với cách chia cũ của v1 | Tái lập số liệu v1 |
| DeepFakeFace, ArtiFact | Hai bộ dữ liệu ngoài | So mức lối tắt metadata ở benchmark khác |

---

## 4. Những gì đã biết

### 4.1. Trên cách chia chính thức của AI-Face

Cách chia train/test chính thức của AI-Face đặt **mọi generator ở cả hai phía**, nên đây là đánh giá trong phân phối, không phải generator chưa gặp. Nhóm áp lên 1.006.267 ảnh tĩnh: toàn bộ 16 nguồn AI (697.312 ảnh) và hai nguồn ảnh thật (308.955 ảnh). 10% ảnh train được tách ngẫu nhiên làm val. Kết quả trên test (61.812 ảnh thật, 139.272 ảnh AI):
- **Cây quyết định độ sâu 3 chỉ dùng metadata file:** AUROC gộp 0,995, Balanced Accuracy 0,975. AUROC trung vị theo nguồn AI 0,996, thấp nhất khoảng 0,90 (STYLEGAN).
- **Quy tắc "PNG là ảnh AI":** Balanced Accuracy chỉ 0,46. Lý do: DCFace (530.000 ảnh AI) là JPEG, còn FFHQ (70.000 ảnh thật) là PNG. Nghĩa là "chỉ định dạng không đoán được nhãn" **không** có nghĩa kho dữ liệu sạch: kích thước và chất lượng nén vẫn mang nhãn.

Kết quả này chưa commit; script và số liệu đang ở bản nháp của Bảo.

### 4.2. Trên generator chưa gặp (sáu lượt chia)

AUROC của các bộ phân loại chỉ dùng metadata, trên từng generator khi nó là test (`results/audit/metadata_baselines_main.csv`):

| Bộ phân loại | Thiết kế chính | Cân bằng định dạng |
|---|---|---|
| Chỉ đuôi file | trung vị 1,0; bằng 0,5 với 4 generator JPEG | 0,5 với mọi generator |
| Chỉ kích thước (cây) | trung vị 1,0; bằng 0,5 với 4 generator PNG 244 px (cùng kích thước ảnh thật) | trung vị 1,0; thấp nhất 0,24 (STYLEGAN) |
| Toàn bộ metadata (cây) | **13/14 generator đạt 1,0**; riêng STYLEGAN 0,5 | **13/14 generator ≥ 0,998**; riêng STYLEGAN 0,5 |

Tóm tắt theo thiết kế, AUROC trung vị trên generator test:

| Thiết kế | Đuôi file | Dung lượng | Cây kích thước | Cây toàn bộ metadata |
|---|---|---|---|---|
| AI-Face, thiết kế chính | 1,0 | 1,0 | 1,0 | 1,0 |
| AI-Face, cân bằng định dạng | 0,5 | 0,81 | 1,0 | 1,0 |
| AI-Face, chỉ JPEG | 0,5 | 0,06 | 1,0 | 1,0 |
| DeepFakeFace | 0,5 | 0,71 | 1,0 | 1,0 |
| ArtiFact (đối chứng âm) | 0,5 | 0,48 | 0,5 | 0,46 |

**Ý nghĩa:**
- Trên AI-Face, một quy tắc không nhìn điểm ảnh đã "tổng quát hoàn hảo sang generator chưa gặp".
- Cân bằng định dạng gỡ được lối tắt định dạng, nhưng **lối tắt kích thước vẫn còn nguyên**.
- ArtiFact là đối chứng âm cho **lối tắt định dạng và kích thước**: mọi nguồn đều là JPEG 200 px, nên hai bộ phân loại này cho đúng 0,5 ở mọi nguồn. Nó chứng tỏ bộ phân loại metadata không tự nhiên đạt điểm cao trên mọi dữ liệu.
- ArtiFact không "sạch" hoàn toàn: dung lượng và chất lượng JPEG vẫn khác nhau giữa các nguồn. Cây toàn bộ metadata dao động 0,34–0,73 tùy nguồn (trung vị 0,46), dung lượng 0,31–0,69 (`results/audit/artifact/artifact_baselines.csv`).

### 4.3. Bỏ từng nhóm thông tin metadata

Cây quyết định độ sâu 3, AUROC trung vị theo generator test. Bốn cột đầu là generator chưa gặp, cột cuối là cách chia chính thức:

| Thông tin dùng | Thiết kế chính | Cân bằng định dạng | Chỉ JPEG | Chia chính thức |
|---|---|---|---|---|
| Chỉ định dạng | 1,000 | 0,500 | 0,500 | 0,113 |
| Chỉ kích thước | 1,000 | 1,000 | 1,000 | 1,000 |
| Chỉ dung lượng | 1,000 | 0,998 | 0,908 | 0,997 |
| Chỉ byte trên điểm ảnh | 0,999 | 0,767 | 0,819 | 0,692 |
| Chỉ thông số JPEG | 1,000 | 0,708 | 0,985 | 0,113 |
| Tất cả | 1,000 | 1,000 | 1,000 | 0,996 |
| Tất cả trừ định dạng | 1,000 | 1,000 | 1,000 | 0,996 |
| Tất cả trừ kích thước | 1,000 | 0,999 | 0,987 | 0,960 |
| Tất cả trừ dung lượng | 1,000 | 1,000 | 1,000 | 0,996 |
| Tất cả trừ byte trên điểm ảnh | 1,000 | 1,000 | 1,000 | 1,000 |
| Tất cả trừ thông số JPEG | 1,000 | 0,999 | 1,000 | 0,996 |

AUROC dưới 0,5 (như 0,113) nghĩa là quy tắc học từ train bị ngược trên phần lớn nguồn test. Ví dụ ở cách chia chính thức, phần lớn ảnh AI là JPEG (DCFace) còn ảnh thật FFHQ là PNG, nên quy tắc chỉ dựa vào định dạng coi ảnh PNG là ảnh thật.

AUROC càng xa 0,5 về phía dưới (0,06 hay 0,113) thì thông tin đó **càng tách được hai lớp**, chỉ là quy tắc học từ train bị đảo chiều. Vì vậy các bảng ở mục 4.2 và 4.3 trả lời câu hỏi "quy tắc học từ train có dùng được cho generator mới không", chứ không trả lời câu hỏi "metadata có chứa nhãn không". Khi viết bài, tách hai câu hỏi này: thêm cột |AUROC − 0,5|, hoặc ghi chú ngay dưới bảng. Với câu hỏi thứ hai, ArtiFact chỉ "không lộ" ở định dạng và kích thước (0,5 ở mọi nguồn); dung lượng và toàn bộ metadata vẫn cho 0,31–0,73 tùy nguồn (mục 4.2).

**Ý nghĩa:** nhãn bị lộ qua nhiều kênh cùng lúc. Bỏ bất kỳ một nhóm thông tin nào, AUROC trung vị vẫn khoảng 0,96 trở lên. Vì thế không thể gỡ lối tắt bằng cách cân bằng từng thuộc tính một.

Kết quả này cũng chưa commit, đang ở bản nháp của Bảo.

### 4.4. Những gì chưa biết

**Chưa có detector nào của v2 được chạy trên ảnh test.** Riêng pilot v1 đã huấn luyện hoặc chấm điểm trên 4.451 ảnh hiện có trong thiết kế chính (mục 3.3). Câu hỏi "detector điểm ảnh có học lối tắt không" vẫn để ngỏ. Đây là điều kiện để mọi phép thử ở mục 7–10 còn hợp lệ: thiết kế phải khóa trước khi tính điểm test.

---

## 5. Các bài liên quan và khoảng trống

Nhóm cần tự đọc và xác minh trước khi trích dẫn (mã arXiv ở mục 18). Tóm tắt dưới đây chỉ để định vị.

**Thiên lệch JPEG và kích thước đã được biết:**
- **Grommelt và cộng sự, "Fake or JPEG?" (2024):** trên benchmark GenImage, ảnh thật là JPEG còn ảnh AI là PNG, và kích thước khác nhau.
  - Họ nén JPEG ảnh AI lúc test (chất lượng 95 xuống 60): độ chính xác trên ảnh AI giảm.
  - Đối chứng: nén ảnh thật FFHQ chưa nén. Độ chính xác trên chúng tăng từ khoảng 80% lên 100%. Nén không thể xóa dấu vết generator trong ảnh thật, nên kết quả này cho thấy detector đã học "có dấu nén JPEG là ảnh thật". Bài v2 dùng một bản thích nghi của đối chứng này: thêm bản chỉ resize về 244 và các kiểu file của AI-Face.
  - Thiên lệch kích thước chỉ được quan sát (độ chính xác theo từng khoảng kích thước), không can thiệp.
  - Họ huấn luyện lại trên dữ liệu đã ràng buộc chất lượng JPEG (96) và kích thước, và khả năng tổng quát tăng. Mô hình là ResNet-50 và Swin-T; chỉ báo accuracy, không có khoảng tin cậy.
- **BIAS-ID (2026):** khung đo thiên lệch do biến đổi ảnh.
  - Đại lượng chính là độ dịch điểm theo từng ảnh, tính riêng cho ảnh thật và ảnh giả.
  - Nếu hai lớp dịch **cùng chiều** thì đó là thiên lệch. Nếu dịch **ngược chiều** làm hai lớp lẫn vào nhau thì đó là kém bền.
  - Họ chỉ chẩn đoán trên các detector có sẵn, không huấn luyện lại, không gắn với kiểm toán dữ liệu.

→ Bài v2 **không** nhận "phát hiện thiên lệch JPEG/kích thước" là đóng góp. Bài dùng lại cách đo độ dịch điểm của BIAS-ID và đối chứng FFHQ của Grommelt.

**Detector DINOv3 đóng băng được cho là tổng quát tốt và bền với nén:**
- **Huang và cộng sự (2025):** DINOv3-7B đóng băng, chỉ cần 1.000 ảnh thật và 1.000 ảnh giả của một generator để huấn luyện bộ phân loại tuyến tính (hoặc so khoảng cách tới tâm hai lớp), đã tổng quát rất tốt sang generator khác. Hiệu năng tăng rõ theo cỡ mô hình, từ ViT-S lên 7B. Họ chỉ báo accuracy, thử độ bền với JPEG chất lượng 70/80 và resize, nhưng không kiểm soát lối tắt định dạng hay kích thước.
- **Zhou và cộng sự, "Simplicity Prevails" (2026):** DINOv3 cộng bộ phân loại tuyến tính, huấn luyện trên GenImage gốc (chính là benchmark có lối tắt JPEG mà Grommelt chỉ ra), đạt ngang hoặc hơn các detector chuyên biệt. Detector chịu được nén JPEG (chất lượng 95 xuống 65) và làm mờ, nhưng kém khi ảnh bị truyền qua mạng xã hội hay chụp lại màn hình, và yếu với ảnh chỉ chỉnh sửa một vùng.
- **Cozzolino, Poggi, Verdoliva (2026):** detector DINOv3 chủ yếu dựa vào khác biệt ở dải tần thấp và trung giữa ảnh thật và ảnh khuếch tán, không chỉ ở tần cao. Họ suy ra detector "bền với thiên lệch do mã hóa ảnh", vì nén chủ yếu tác động lên tần cao. Nhưng họ huấn luyện trên bản GenImage **đã khử thiên lệch**. AUROC trung bình trên 10 generator theo cỡ: ViT-B 89,6, ViT-L 94,1, ViT-7B 98,8.
- **ARA (Choi và cộng sự, 2026):** bộ phân loại tuyến tính trên DINOv3 đóng băng tổng quát tốt "kể cả khi huấn luyện trên dữ liệu lệch". Họ cho rằng điều này đặt dấu hỏi với niềm tin "lệch dữ liệu là nút thắt chính".
  - Lớp giữa của DINOv3 giữ dấu vết điểm ảnh tốt hơn lớp cuối.
  - Ở cỡ ViT-B, tinh chỉnh LoRA làm kết quả kém đi: độ chính xác cân bằng trên ảnh ngoài thực tế là 73,3% với bộ phân loại tuyến tính, 62,8% với LoRA. Ở các cỡ lớn hơn thì không như vậy.
- **Pagon và cộng sự (2026):** dùng bộ phân loại tuyến tính trên đặc trưng đóng băng của từng lớp để kiểm toán benchmark deepfake (ảnh, video, âm thanh). Với ảnh mặt, họ dùng DINOv3 ViT-L và thấy lớp nông cho kết quả tốt nhất, lớp sâu kém hẳn.
- **Delibasoglu (2026):** bộ phân loại tuyến tính trên các foundation model (có DINOv3-L) gần như hoàn hảo trong phân phối, nhưng sụp về gần 0,5 với ảnh mặt bị chỉnh sửa. Tác giả cho rằng nguyên nhân là độ phân giải gốc thấp (khoảng 90×120) bị phóng to.

**Các phương pháp gần với hướng đề xuất ở mục 8:**
- **GSD (Shuai và cộng sự, 2026):** ước lượng các hướng "ngữ nghĩa" chiếm ưu thế trong đặc trưng CLIP đóng băng bằng SVD, rồi trừ phần chiếu lên các hướng đó (`f − λ U Uᵀ f`) để detector bớt dựa vào nội dung ảnh và tổng quát hơn.
- **DRIFT (Ameta và cộng sự, 2026):** chỉ học từ ảnh thật. Trên foundation model đóng băng, họ tách không gian đặc trưng thành phần "bền" (ít đổi khi ảnh bị làm mờ hay nén nhẹ) và phần "nhạy" (đổi mạnh với các biến đổi kiểu chỉnh sửa). Ảnh giả bị phát hiện vì không tuân theo quy luật đó.
- **Dissect and Prune (ICML 2026):** chỉ ra detector lệch về phía "ảnh thật" khi ảnh bị nén hay resize, rồi dùng ảnh inpainting để tìm và cắt các kênh đặc trưng kém bền.

**Kỹ thuật chiếu bỏ một không gian con đã có từ lâu, ngoài lĩnh vực ảnh:**
- **Nuisance Attribute Projection** trong nhận dạng người nói (khoảng 2005): ước lượng các hướng biến thiên do kênh thu âm từ nhiều bản ghi của cùng một người, rồi chiếu bỏ bằng `P = I − U Uᵀ`. Về cấu trúc gần như trùng với phương pháp ở mục 8, chỉ khác "kênh" ở đây là kiểu lưu file.
- **Xóa khái niệm tuyến tính** (INLP 2020, LEACE 2023): xóa một thuộc tính khỏi biểu diễn bằng phép chiếu, sao cho bộ phân loại tuyến tính không còn đoán được thuộc tính đó.

Reviewer có thể chỉ ra các kỹ thuật này. Bài cần định vị phương pháp như một ứng dụng có kiểm soát của ý tưởng đã biết vào lối tắt kiểu lưu file, không nhận phép chiếu là ý tưởng mới.

**Khoảng trống bài nhắm tới:** các bài về detector DINOv3 đóng băng khẳng định nó tổng quát và bền với nén. Nhưng họ hoặc huấn luyện trên dữ liệu đã khử thiên lệch, hoặc không kiểm tra liệu bộ phân loại có **học** lối tắt nén và kích thước khi dữ liệu huấn luyện chứa sẵn lối tắt đó. AI-Face chứa sẵn lối tắt này (mục 4). Bài v2:
1. kiểm tra điều đó trên ảnh khuôn mặt, có đối chứng ảnh thật;
2. thử một cách sửa tuyến tính trên DINOv3 nhằm không dựa vào lịch sử xử lý;
3. đánh giá trên 14 generator chưa gặp, ở điều kiện file không còn lộ nhãn.

Không viết "chưa ai làm". Chỉ nói được trong phạm vi các bài đã đọc.

---

## 6. Câu hỏi nghiên cứu và kịch bản thí nghiệm

### 6.1. Câu hỏi lớn

> Khi dữ liệu huấn luyện để lộ nhãn qua kiểu lưu file, detector ảnh khuôn mặt dựa trên DINOv3 đóng băng có dựa vào kiểu lưu file không, kẻ tấn công lợi dụng được bao nhiêu, khi mọi file qua cùng một phép xử lý thì detector còn phát hiện được bao nhiêu trên generator chưa gặp, và có sửa được không?

### 6.2. Năm bước, mỗi bước trả lời một câu hỏi nhỏ và mở ra câu tiếp theo

```mermaid
flowchart TD
  A["Bước 1. File có lộ nhãn không?<br/>Kiểm toán metadata (đã xong)"] --> B["Bước 2. Detector nhìn điểm ảnh<br/>có dùng lối tắt không?<br/>Probe FFHQ, đối chứng ảnh thật"]
  B --> C["Bước 3. Kẻ tấn công lợi dụng được bao nhiêu?<br/>Ngụy trang ảnh giả"]
  C --> D["Bước 4. Mọi file qua cùng một phép xử lý<br/>thì detector còn bao nhiêu?<br/>Bốn điều kiện test"]
  D --> E["Bước 5. Xóa hướng xử lý có giúp không?<br/>Phương pháp và ablation"]
```

**Bước 1. File có lộ nhãn không?** (đã xong, mục 4)
- *Thí nghiệm:* đọc metadata của 936.267 file; bộ phân loại chỉ dùng metadata, chạy trên sáu lượt chia; so với DeepFakeFace và ArtiFact (đối chứng âm).
- *Kết quả:* cây quyết định trên metadata đạt AUROC 1,0 với 13/14 generator chưa gặp. Cân bằng định dạng không gỡ được lối tắt kích thước. Trên ArtiFact, định dạng và kích thước không đoán được nhãn (0,5).
- *Câu hỏi tiếp theo:* detector không đọc file mà nhìn điểm ảnh. Lối tắt có lọt vào điểm ảnh không, và detector có dùng nó không?

**Bước 2. Detector nhìn điểm ảnh có dùng lối tắt không?** (mục 7, 8.5)
- *Câu hỏi nhỏ thứ nhất: điểm ảnh có còn mang dấu vết kiểu lưu file không?*
  - Thí nghiệm: probe trên FFHQ. Cùng một ảnh thật, lưu theo kiểu ảnh thật và theo 6 kiểu file của ảnh giả. Với mỗi kiểu file, một hồi quy logistic riêng trên đặc trưng (DINOv3 lớp cuối, nhiều lớp, CLIP-L, phổ Fourier) phải phân biệt hai cách lưu. Không cần ảnh giả hay nhãn thật/giả.
  - Đọc kết quả: AUROC xa 0,5 (về phía nào cũng vậy) nghĩa là đặc trưng "thấy" kiểu lưu file. Đây mới là điều kiện cần.
- *Câu hỏi nhỏ thứ hai: detector có thưởng kiểu lưu của ảnh thật không?* (**kiểm định ảnh thật**)
  - Thí nghiệm: đối chứng ảnh thật trên 1.000 ảnh FFHQ. Chấm điểm bản gốc, bản chỉ resize về 244 px lưu PNG, bản lưu kiểu ảnh thật, và 6 bản lưu theo kiểu file ảnh giả. Đo tỷ lệ ảnh thật bị từ chối (BPCER) ở ngưỡng đã chốt. Detector chính là "DINOv3 cơ bản". "Phổ Fourier" chạy kèm làm **đối chứng dương**: nó gần như đọc thẳng kích thước gốc, nên một phép thử đủ nhạy phải bắt được hiệu ứng ở nó.
  - Đọc kết quả: ảnh thật không có dấu vết AI nào để mất. Nếu tỷ lệ từ chối đổi theo cách lưu, detector đang dựa vào kiểu lưu file. Hai phép so phụ định trước tách phần do kích thước (gốc sang chỉ resize) khỏi phần do nén JPEG (chỉ resize sang kiểu ảnh thật). Sáu kiểu file ảnh giả cho biết kiểu lưu nào làm ảnh thật bị coi là giả.
- *Câu hỏi tiếp theo:* nếu detector dùng lối tắt, kẻ tấn công lợi dụng được đến đâu?

**Bước 3. Kẻ tấn công lợi dụng được bao nhiêu?** (mục 7.3, **kiểm định ngụy trang**)
- *Thí nghiệm:* lưu ảnh giả của nhóm test theo kiểu ảnh thật (JPEG 244 px, chất lượng 95), giữ nguyên ảnh thật. Đo tỷ lệ ảnh giả lọt qua (APCER) ở ngưỡng BPCER 5%. Kiểm tra ArcFace trên một mẫu để chắc khuôn mặt vẫn dùng được.
- *Đọc kết quả:* đây là hệ quả an ninh trực tiếp. Riêng phép thử này không tách được "detector học lối tắt" khỏi "nén xóa dấu vết thật của generator"; bước 2 mới tách được.
- *Câu hỏi tiếp theo:* khi mọi file, thật lẫn giả, đi qua cùng một phép xử lý mà detector chưa từng gặp, detector còn phát hiện được bao nhiêu?

**Bước 4. Mọi file qua cùng một phép xử lý thì detector còn bao nhiêu?** (mục 9, mô tả kèm khoảng tin cậy)
- *Thí nghiệm:* mọi detector (phổ Fourier, DINOv3 cơ bản, DINOv3 + tăng cường, DINOv3 + chuẩn hóa, nhiều lớp + tăng cường, CLIP-L) dưới bốn điều kiện test: gốc, đồng nhất hóa, xử lý chưa gặp (hai chuỗi khác hẳn nhau), ngụy trang. AUROC theo từng generator.
- *Kiểm tra phần lối tắt còn sót sau xử lý:*
  - mức file: chạy lại bộ phân loại metadata của bước 1 trên file đầu ra của từng điều kiện. Định dạng và kích thước đã giống nhau, nhưng dung lượng vẫn có thể lộ nhãn: ảnh phóng to từ 112 px ít chi tiết nên nén nhỏ hơn;
  - mức điểm ảnh: probe FFHQ sau xử lý (mục 8.5) và detector phổ Fourier.
- *Đọc kết quả:*
  - Chênh lệch giữa "gốc" và "xử lý chưa gặp" là mô tả. Nó gộp ba phần: phần do lối tắt, phần dấu vết thật bị phép xử lý xóa, và phần do chính phép xử lý. Không tách riêng được phần lối tắt, nên không viết "điểm benchmark bị thổi phồng X".
  - Phổ Fourier là nhiệt kế: kỳ vọng sụp mạnh. Nếu Fourier vẫn cao sau xử lý, phép xử lý chưa xóa được dấu vết kích thước trong điểm ảnh. Mức của DINOv3 được báo như chính nó; không lấy hiệu giữa DINOv3 và Fourier làm "phần DINOv3 thật sự đóng góp", vì hai detector khác nhau ở nhiều thứ chứ không chỉ ở mức dùng lối tắt.
- *Câu hỏi tiếp theo:* cách sửa hiển nhiên (tăng cường bằng nén và resize) còn để lại bao nhiêu? Có loại hẳn được phần đặc trưng nhạy với kiểu lưu file không?

**Bước 5. Xóa hướng xử lý có giúp không?** (mục 8, **kiểm định phương pháp**)
- *Thí nghiệm:* so phương pháp đề xuất với "nhiều lớp + tăng cường" (cùng đặc trưng, chỉ khác phép xóa hướng) dưới điều kiện xử lý chưa gặp.
  - Kiểm tra cơ chế: probe FFHQ trước và sau khi chiếu; đối chứng ảnh thật chạy lại cho phương pháp; xóa cùng số hướng nhưng chọn ngẫu nhiên, để biết thứ giúp là hướng xử lý chứ không phải bất kỳ hướng nào; một cặp cố định chỉ đổi số hướng bị xóa (mục 8.4).
  - Ablation: lớp cuối hay nhiều lớp; có hay không tăng cường; gộp trung bình, thêm gộp lớn nhất hay thêm gộp top-k; ước lượng hướng từ cả hai lớp hay chỉ từ ảnh thật.
- *Đọc kết quả:* kết quả nào cũng viết được. Nếu thắng: một cách sửa tuyến tính rẻ tiền, có kiểm định. Nếu không thắng: tăng cường đã đủ, phép chiếu không thêm gì, báo như một kết quả âm.

### 6.3. Ghép lại thành câu trả lời cho câu hỏi lớn

- Bước 1: lối tắt có trong file.
- Bước 2: lối tắt có hay không lọt vào quyết định của detector.
- Bước 3: cái giá về an ninh.
- Bước 4: detector còn phát hiện được bao nhiêu khi mọi file qua cùng một phép xử lý chưa gặp, kèm phần lối tắt còn sót đo được.
- Bước 5: có sửa được bằng một phép tuyến tính rẻ tiền không.

Ba kiểm định xác nhận (mục 10) nằm ở bước 2, 3 và 5. Các bước còn lại là mô tả, kèm khoảng tin cậy.

Chuỗi câu hỏi là cách kể. Mỗi bước có số liệu riêng và kết luận của nó đứng được một mình: bước 3 vẫn có ý nghĩa nếu bước 2 ra hiệu ứng nhỏ, và bước 5 vẫn so được hai phương pháp dù các bước trước ra gì.

### 6.4. Mô hình đe dọa

- Kẻ tấn công có ảnh mặt do AI tạo và kiểm soát được cách lưu file trước khi nộp: nén lại, đổi kích thước, đổi định dạng.
- Họ không biết trọng số hay ngưỡng của detector.
- Bên phòng thủ chốt ngưỡng sao cho từ chối 5% người thật (BPCER 5%).

---

## 7. Phần một — Xác nhận detector dùng lối tắt

### 7.1. Detector được kiểm tra

**"DINOv3 cơ bản":** DINOv3 ViT-B/16 đóng băng, lấy vector CLS ở lớp cuối, cộng hồi quy logistic, huấn luyện trên file gốc. Mỗi lượt chia có một detector, tổng cộng 6 detector. Đây là dạng detector của các bài ở mục 5, và tương ứng với nhánh Global của v1.

**"Phổ Fourier"** (đối chứng dương, khám phá): phổ Fourier theo bán kính của nhánh Forensic ở v1 (192 số, `src/models/spectral.py`), cộng hồi quy logistic, huấn luyện trên file gốc. Phổ được tính sau khi ảnh đã resize về 224. Ảnh phóng to từ 112, 160 hay 200 px gần như trống ở dải tần cao, còn ảnh thu nhỏ từ 256 hay 1024 px thì đầy. Vì vậy đặc trưng này gần như đọc thẳng kích thước gốc của file, và dùng làm mốc cho một detector chắc chắn dựa vào lối tắt. Ở v1, nhánh này đạt AUROC 0,970 nhưng tụt xuống 0,460 khi ảnh test bị nén JPEG chất lượng 70.

Detector này có ba vai trò, chi phí gần như bằng 0 (192 số mỗi ảnh, tính trong cùng kernel):
- **đối chứng dương cho phép thử ảnh thật** (mục 7.3): nếu phép thử không bắt được hiệu ứng ở Fourier thì nó không đủ nhạy, và kết quả "không đáng kể" ở DINOv3 không có giá trị;
- **đo dấu vết kích thước còn sót trong điểm ảnh** sau các điều kiện test (mục 9.1). Kiểm toán metadata chỉ thấy được phần nằm trong file;
- nối mạch với kết quả của nhánh Forensic ở v1.

Trong mục này **trọng số và ngưỡng giữ nguyên**, chỉ thay đổi file đầu vào. Nhờ vậy thay đổi về điểm chỉ có thể do thay đổi của file.

### 7.2. Phép "lưu kiểu ảnh thật"

Phép biến đổi cố định, cũng dùng cho điều kiện ngụy trang ở mục 9:
1. giải mã ảnh sang RGB;
2. nếu cạnh khác 244 px thì resize về 244×244 (Pillow, bicubic, có khử răng cưa);
3. lưu JPEG chất lượng 95, lấy mẫu màu 4:2:0, baseline (không progressive).

Kết quả giống kiểu lưu của ảnh thật imdb_wiki **ở mức file**. Cần so bảng lượng tử JPEG của Pillow ở chất lượng 95 với bảng trong ảnh imdb_wiki, và ghi lại phiên bản Pillow và libjpeg dùng khi chạy.

Ở mức điểm ảnh vẫn còn khác: ảnh thật imdb_wiki được thu nhỏ từ ảnh lớn, còn ảnh giả 112 hay 160 px bị phóng to. Kẻ tấn công cẩn thận hơn (ví dụ thu nhỏ từ ảnh lớn hơn, hay khớp đúng bảng lượng tử) có thể né được nhiều hơn. Vì vậy tỷ lệ né tránh đo được là kết quả của **một phép ngụy trang cụ thể, rẻ tiền**, và là cận dưới cho kẻ tấn công biết kiểu lưu của ảnh thật, không phải mức né tránh tối đa.

### 7.3. Hai phép thử

| Phép thử | Cách làm | Ý nghĩa |
|---|---|---|
| Đối chứng ảnh thật | 1.000 ảnh FFHQ của tập đăng ký trước (mục 3.4). Mỗi ảnh có 9 phiên bản: bản gốc; bản chỉ resize về 244 px, lưu PNG; bản "lưu kiểu ảnh thật"; và 6 bản lưu theo 6 kiểu file của ảnh giả (mục 8.5). **Đại lượng chính:** tỷ lệ ảnh thật bị từ chối (BPCER) ở đúng ngưỡng đã chốt trên val, so giữa bản gốc và bản "lưu kiểu ảnh thật". **Hai phép so phụ định trước:** bản gốc so với bản chỉ resize (phần do kích thước), bản chỉ resize so với bản "lưu kiểu ảnh thật" (phần do nén JPEG). Đại lượng phụ khác: độ dịch điểm trên thang logit của từng cặp ảnh | Ảnh FFHQ không có dấu vết generator nào để mất. Nếu tỷ lệ từ chối đổi theo cách lưu, detector đang dựa vào kiểu lưu file |
| Ngụy trang ảnh giả | Áp "lưu kiểu ảnh thật" cho ảnh AI của nhóm test, giữ nguyên ảnh thật. Đo APCER ở ngưỡng BPCER 5% đã chốt trên val. Kiểm tra ArcFace trên một mẫu vài trăm cặp để chắc khuôn mặt vẫn nhận ra được | Hệ quả bảo mật: bao nhiêu ảnh giả lọt qua sau một thao tác lưu file rẻ tiền |

**Đọc kết quả ngụy trang:**
- Ảnh AI gốc PNG chỉ bị nén một lần.
- Ảnh AI gốc JPEG (DCFace, STYLEGAN, VQGAN, Palette) bị nén lần hai, nên có thể mất dấu vết thật của generator. Kết quả hai loại báo riêng, chỉ để mô tả.
- Riêng phép thử ngụy trang không tách được "detector học lối tắt" khỏi "phép nén xóa dấu vết thật". Đối chứng ảnh thật mới tách được hai điều này. Đó là lý do cần cả hai phép thử.

**Đọc kết quả đối chứng ảnh thật:**
- Dùng tỷ lệ từ chối thay cho độ dịch xác suất vì hai lý do. Xác suất của mỗi lượt có thang khác nhau (C khác nhau), nên không lấy trung bình qua 6 detector được. Và nếu ảnh FFHQ gốc đã có xác suất "giả" gần 0, độ dịch không thể lớn dù detector có dùng lối tắt. Tỷ lệ từ chối còn có nghĩa an ninh trực tiếp: bao nhiêu người thật bị từ chối chỉ vì cách lưu ảnh.
- Bản chỉ resize tách phần do kích thước khỏi phần do nén JPEG, qua hai phép so phụ định trước. Sáu bản kiểu file ảnh giả là chiều ngược lại: cách lưu nào làm ảnh thật bị coi là giả. Các phần này là mô tả, đi kèm kiểm định.
- Bootstrap ghép cặp theo ảnh: cùng một bộ chỉ số lấy mẫu cho mọi phiên bản của một ảnh và cho mọi detector, để các hiệu số so được với nhau. Báo thêm BPCER của bản gốc, số ảnh đổi quyết định theo từng chiều (từ chối sang chấp nhận và ngược lại), và hiệu theo từng lượt.
- **Ghi trước:** nếu BPCER của bản gốc đã dưới 5%, nhánh "có hiệu ứng" (giảm ít nhất 5 điểm phần trăm) không thể xảy ra. Khi đó kết luận chỉ có thể là "không đáng kể" hoặc "chưa kết luận", và thông tin chính đến từ chiều ngược lại (6 kiểu file ảnh giả).
- Nếu kiểm định ra "không đáng kể", chỉ được viết "không thấy detector thưởng kiểu lưu JPEG 244 px". Không được viết "detector không học lối tắt", vì lối tắt kích thước được đo ở chiều ngược lại.
- Giả thuyết ghi trước: STYLEGAN (sinh từ mô hình huấn luyện trên FFHQ, 1024 px) có trong train ở lượt 2–5 nhưng không có ở lượt 1 và 6. Kết quả của hai nhóm lượt này có thể khác nhau, nên báo theo từng lượt.
- **Đối chứng dương:** chạy cùng phép thử cho detector "Phổ Fourier" (mục 7.1). Kỳ vọng thấy hiệu ứng rõ, nhất là ở chiều 6 kiểu file ảnh giả. Đối chứng dương coi là đạt nếu ít nhất một phép so của Fourier (chiều chính hoặc một trong 6 kiểu file ảnh giả) làm BPCER đổi ít nhất 5 điểm phần trăm, với khoảng 95% không chứa 0. Nếu không đạt, phép thử chưa đủ nhạy; khi đó kết quả "không đáng kể" ở DINOv3 chỉ được báo như mô tả, không như bằng chứng detector không dùng lối tắt.

### 7.4. Thứ tự làm

Trước khi khóa, chỉ thử trên val của **lượt phát triển** và trên tập FFHQ phát triển (mục 11). Không chạy trên val của các lượt khác, vì val của lượt k chính là test của lượt k+1.

Tập FFHQ đăng ký trước và mọi ảnh test chỉ được chấm sau khi khóa, mỗi detector và điều kiện đúng một lần. Kiểm định chính thức ở mục 10.

---

## 8. Phần hai — Phương pháp đề xuất (chờ nhóm chốt)

### 8.1. Ý tưởng

- Lớp giữa của DINOv3 giữ dấu vết điểm ảnh tốt hơn lớp cuối, tức có ích cho phát hiện. Nhưng dấu vết điểm ảnh cũng gồm dấu vết nén và resize, tức chính lối tắt.
- Muốn dùng lớp giữa mà không ăn lối tắt, phương pháp tìm các **hướng trong không gian đặc trưng mà phép nén và resize làm thay đổi**, rồi xóa các hướng đó.
- Các hướng này tìm được **không cần nhãn thật hay giả**: chỉ cần so đặc trưng của cùng một ảnh trước và sau khi xử lý.

Khác biệt so với hướng gần nhất (GSD, mục 5):
- thứ bị xóa là lịch sử xử lý, không phải ngữ nghĩa;
- các hướng được ước lượng từ cặp ảnh gốc và ảnh đã xử lý, không cần nhãn;
- backbone là DINOv3 đóng băng, mọi phép tính đều tuyến tính và chạy trên đặc trưng đã lưu.

**Hai lưu ý khi viết về phương pháp:**
- Phép chiếu bỏ một không gian con không phải ý tưởng mới (Nuisance Attribute Projection, INLP, LEACE ở mục 5). Đóng góp nằm ở việc áp nó có kiểm soát vào lối tắt kiểu lưu file.
- Các hướng được tìm "không cần nhãn", nhưng **không độc lập với nhãn**.
  - Ảnh thật đều đã là JPEG chất lượng 95, còn ảnh giả phần lớn là PNG. Khi nén hay resize, biến thể của ảnh giả mất luôn một phần dấu vết generator, còn ảnh thật gần như chỉ bị nén thêm.
  - Vì vậy SVD trên hiệu đặc trưng của cả hai lớp bắt được một phần hướng "giả sang thật", và phép chiếu có thể xóa cả tín hiệu thật.
  - Về an ninh, điều này chấp nhận được: thứ gì phép xử lý rẻ tiền xóa được thì kẻ tấn công cũng xóa được. Nhưng phải mô tả đúng: phương pháp xóa **các hướng mà phép xử lý rẻ tiền thay đổi được**, không phải "chỉ xóa lịch sử xử lý".
  - Ablation ước lượng hướng chỉ từ ảnh thật (mục 9.3) đo mức ảnh hưởng của điều này.

**Hai hướng thay thế, nếu nhóm chọn khác:**
- chỉ dùng đặc trưng nhiều lớp, không xóa hướng nào;
- mô hình chỉ học ảnh thật rồi coi ảnh lệch khỏi ảnh thật là giả (như DRIFT). Hướng này tốn thời gian phát triển hơn và ít gắn với phần kiểm toán.

### 8.2. Đặc tả

1. **Backbone:** DINOv3 ViT-B/16 (`facebook/dinov3-vitb16-pretrain-lvd1689m`), đóng băng.
   - Dùng loader có sẵn trong repo (`src/models/dinov3.py`), bật `output_hidden_states=True` để lấy đầu ra mọi lớp.
   - Ảnh vào được resize thẳng về 224×224 (bicubic, không cắt; ảnh trong dữ liệu đều vuông) và chuẩn hóa màu theo cấu hình của model. Bước này dùng chung cho mọi điều kiện và mọi detector DINOv3.
2. **Đặc trưng của một lớp:** vector CLS nối với trung bình 196 vector patch (bỏ các token register), sau khi qua LayerNorm cuối của backbone. Tổng 1.536 chiều.
   - Ứng viên tập lớp: {12}, {9, 12}, {6, 9, 12}. Lớp 12 là lớp cuối. Ví dụ tập {6, 9, 12}: lấy CLS và trung bình patch ở đầu ra của khối 6, khối 9 và khối 12, nối lại thành 4.608 chiều.
   - Ở v1, nhánh Global là CLS lớp 12 và nhánh Local là trung bình patch lớp 12 (`local_pooling: mean`). Đặc trưng ở đây gộp hai nhánh đó vào một vector và thêm lớp giữa.
   - Kiểm tra: lớp 12 sau LayerNorm phải khớp `last_hidden_state` của loader hiện có (`src/models/dinov3.py`).
   - **Gộp lớn nhất** và **gộp top-k** (k = 10, khoảng 5% số patch) của 196 patch cũng được tính trong cùng kernel, ở cả ba lớp, nhưng chỉ dùng cho ablation ở mục 9.3, không nằm trong lưới chọn cấu hình. Cả hai làm riêng theo từng chiều, không cần điểm cho từng ô, nên không phải lưu 196 token patch.
   - **Phổ Fourier theo bán kính** (192 số, như v1) cũng được tính trong cùng kernel, cho detector "Phổ Fourier" (mục 7.1, 9.2).
3. **Biến thể xử lý, không cần nhãn:** mỗi ảnh huấn luyện sinh K = 4 biến thể, seed cố định.
   - Với xác suất 0,5: resize về một kích thước chọn ngẫu nhiên trong {112, 160, 200, 244, 256, 512}, bicubic.
   - Sau đó, với xác suất 0,7: lưu JPEG, chất lượng chọn trong {65, 75, 85, 95, 98}, lấy mẫu màu 4:2:0 hoặc 4:4:4. Còn lại lưu PNG.
   - Tập này mô phỏng các kiểu file có trong dữ liệu (mục 3.2). Nó cố ý **không** chứa WebP, kích thước 180 hay nội suy bilinear: ba thứ này dành cho điều kiện test "xử lý chưa gặp" (mục 9.1).
4. **Tìm các hướng lịch sử xử lý:** ở mỗi lượt chia, chỉ dùng ảnh của bốn nhóm train, cả thật lẫn giả, không dùng nhãn.
   - Chuẩn hóa đặc trưng trước: `z = (f − μ) / σ`, với μ và σ tính trên ảnh gốc của tập train. Với mọi cặp, tính hiệu `z(biến thể) − z(ảnh gốc)`.
   - Xếp các hiệu thành một ma trận, mỗi hàng một cặp, chạy **SVD không trừ trung bình**, lấy k vector kỳ dị phải đầu làm các cột của U (đã trực chuẩn). Ứng viên k ∈ {8, 16, 32, 64}.
   - Vì sao không dùng PCA: PCA trừ trung bình của các hiệu trước khi tìm hướng. Nếu nén hay resize luôn đẩy đặc trưng về cùng một hướng, hướng đó nằm chính ở trung bình, và PCA có thể bỏ mất nó. SVD không trừ trung bình tìm k hướng chứa nhiều nhất tổng bình phương độ dịch, kể cả hướng dịch chung.
   - U nằm trong không gian đặc trưng đã chuẩn hóa. Thứ tự áp dụng cho mọi ảnh: chuẩn hóa theo thống kê train, chiếu bằng P, rồi mới đưa vào hồi quy logistic ở bước 6.
5. **Xóa các hướng đó:** phép chiếu `P = I − U Uᵀ` áp cho mọi đặc trưng, cả train, val lẫn test.
6. **Bộ phân loại:** hồi quy logistic (chuẩn hóa L2, C ∈ {0,01; 0,1; 1}, bộ giải lbfgs, chuẩn hóa đặc trưng theo thống kê của train).
   - Huấn luyện trên đặc trưng đã chiếu của ảnh gốc cộng các biến thể. Biến thể giữ nhãn của ảnh gốc.
7. **Chọn cấu hình:** lưới gồm tập lớp × k × C.
   - **Chọn riêng cho từng lượt chia:** ở lượt k, chọn cấu hình có AUROC trung bình cao nhất trên các generator của nhóm val của chính lượt k, dưới điều kiện "đồng nhất hóa" (mục 9.1). Không chọn một cấu hình chung bằng cách gộp val của các lượt, vì val của lượt k là test của lượt k+1.
   - Việc chọn chạy tự động bằng script đã khóa. Ngoài lượt phát triển, không ai xem số liệu val trước khi chạy test (mục 11).
   - Quy tắc hòa: nếu nhiều cấu hình chênh nhau dưới 0,001 AUROC, chọn cấu hình đơn giản hơn, xét lần lượt: tập lớp ít lớp hơn, k nhỏ hơn, C nhỏ hơn.
   - "Nhiều lớp + tăng cường" chọn tập lớp và C theo đúng quy tắc này. Các detector đối chứng khác chọn C.
   - Điều kiện "xử lý chưa gặp" không bao giờ dùng để chọn bất cứ thứ gì.
8. **Ngưỡng:** mỗi lượt chia, chốt ngưỡng tại BPCER 5% trên ảnh thật của nhóm val, ở điều kiện gốc, sau đúng tiền xử lý của detector đó. Ngưỡng là phân vị 95% của điểm "giả" trên các ảnh này; ảnh có điểm lớn hơn ngưỡng bị coi là giả. Ngưỡng giữ nguyên cho mọi điều kiện test và cho ảnh FFHQ.
9. **Seed:** hồi quy logistic cho kết quả tất định. Phần sinh biến thể chạy với 3 seed (0, 1, 2) cho cả phương pháp lẫn detector đối chứng có tăng cường. Báo trung bình và khoảng dao động.

### 8.3. Mốc đi hay dừng (trưa 04/12, chỉ dùng lượt phát triển)

Trên val của lượt phát triển, dưới điều kiện "đồng nhất hóa": nếu phương pháp không hơn "nhiều lớp + tăng cường" (mục 9.2) ít nhất 0,01 AUROC trung bình, nhóm thôi dành thêm thời gian phát triển phương pháp. Phương pháp vẫn chạy theo đặc tả đã khóa và vẫn được kiểm định trên test; kết quả âm vẫn được báo.

Mốc này chỉ dựa trên 2 generator (Palette, STARGAN) nên nhiễu. Vì bài đã định vị như mục 1.4, mốc chỉ quyết định việc dùng thời gian, không quyết định cách viết bài. Kiểm định thật nằm trên test (mục 10).

Mốc đặt trước khi chạy test và chỉ dùng val của lượt phát triển, nên không vi phạm quy tắc "không chọn theo test".

### 8.4. Kiểm tra cơ chế (khám phá, không phải kiểm định chính)

Mọi so sánh ở đây đặt phương pháp cạnh **"nhiều lớp + tăng cường"** (cùng đặc trưng, không chiếu), không chỉ cạnh "DINOv3 cơ bản".

- **Probe lịch sử xử lý (mục 8.5):** chạy trên đặc trưng trước và sau khi chiếu. Nếu phương pháp hoạt động đúng, độ tách của probe phải giảm về gần 0,5.
- **Đối chứng ảnh thật (mục 7.3), chạy lại cho phương pháp:** thay đổi BPCER theo cách lưu phải nhỏ hơn của "nhiều lớp + tăng cường".
- **Độ dịch trên cặp giữ lại:** tổng bình phương độ dịch `z(biến thể) − z(gốc)` trước và sau khi chiếu, đo trên các cặp không dùng để ước lượng U (biến thể của ảnh val).
- **Hạn chế:** các hướng bị xóa được ước lượng từ cùng họ phép xử lý mà probe dùng, nên kiểm tra này phần nào bị vòng. Vì vậy có thêm probe với hai chuỗi xử lý chưa gặp (mục 8.5).
- **Đối chứng hướng ngẫu nhiên:** thay U bằng k hướng trực chuẩn chọn ngẫu nhiên (cùng k với cấu hình đã chọn, 3 lần rút), giữ nguyên mọi thứ khác. Nếu xóa hướng ngẫu nhiên cũng giúp ngang phép chiếu thì thứ giúp là bớt chiều hay điều chuẩn, không phải hướng xử lý.
- **Cặp cố định:** ở mỗi lượt, lấy đúng tập lớp và C mà phương pháp đã chọn, so k đã chọn với k = 0. Kiểm định chính (mục 10) so hai quy trình, mỗi bên tự chọn cấu hình; cặp này chỉ đổi đúng phép chiếu, nên cô lập được nó.
- **Hướng bị xóa có trùng hướng phân biệt thật/giả không:** báo cosine giữa các hướng trong U và vector trọng số của một hồi quy logistic trên cùng đặc trưng, huấn luyện trên file gốc, không tăng cường. Cosine lớn nghĩa là phép chiếu đang xóa một phần tín hiệu mà bộ phân loại đó dùng. Con số này không cho biết phần bị xóa là lối tắt hay dấu vết thật.

### 8.5. Probe lịch sử xử lý trên FFHQ

**Mục đích:** đo xem chỉ từ điểm ảnh, một biểu diễn còn phân biệt được hai lịch sử xử lý hay không, mà **không cần ảnh giả hay nhãn thật/giả**.

**Cách làm:**
1. Lấy 3.000 ảnh FFHQ cố định (seed 1, không trùng với 1.000 ảnh ở mục 7.3), chia theo ảnh thành ba phần 1.000 ảnh: phần fit, phần chọn tham số, phần báo cáo. FFHQ không có nhãn danh tính, nên chỉ chia được theo ảnh.
2. Từ cùng một ảnh tạo ra các lớp:
   - lớp A: "lưu kiểu ảnh thật" (mục 7.2);
   - lớp B: lưu theo một trong **6 kiểu file khác nhau** của ảnh giả, chọn đều. Không chọn theo 14 generator, vì nhiều generator chung một kiểu file. Ở đây chỉ dùng thông số file đã biết từ kiểm toán (bảng 3.2), không dùng ảnh AI nào. Sáu kiểu:
     - JPEG 112 px, chất lượng 95, 4:2:0 (DCFace);
     - JPEG 1024 px, chất lượng 98, 4:4:4 (STYLEGAN);
     - JPEG 200 px, chất lượng ngẫu nhiên 65–99, 4:2:0 (VQGAN, Palette);
     - PNG 244 px (SD1.5, SD Inpainting, commercial_tools, stylegan3);
     - PNG 256 px (latent_diffusion, AttGAN, STARGAN);
     - PNG 160 px (MMD_GAN, MSG_STYLE_GAN, STGAN);
   - lớp C, cho kiểm tra cơ chế của phép chiếu (mục 8.4): ảnh đi qua một trong hai chuỗi xử lý chưa gặp (mục 9.1). Probe A so với C hỏi: sau khi chiếu, đặc trưng còn phân biệt được kiểu lưu của ảnh thật với một kiểu xử lý chưa gặp không;
   - lớp A và lớp B **sau cùng một chuỗi xử lý chưa gặp**, cho bước 4: sau khi cả hai lịch sử cùng đi qua chuỗi đó, đặc trưng còn phân biệt được chúng không. Đây là phép đo phần lịch sử xử lý còn sót sau điều kiện chính.
3. **Mỗi kiểu file một probe riêng:** hồi quy logistic (C = 1) phân biệt A với B của đúng kiểu đó, dùng bản A của chính các ảnh ấy, tức cùng nội dung ảnh ở hai lớp. Không fit một probe chung cho cả sáu kiểu, vì một hướng chung có thể bỏ sót hướng riêng của từng kiểu. Mỗi kiểu có khoảng 170 ảnh trong một phần 1.000 ảnh. Fit trên phần fit, báo trên phần chọn hoặc phần báo cáo.
4. **Độ tách** của một probe là max(AUROC, 1 − AUROC), báo kèm khoảng tin cậy bootstrap theo ảnh. AUROC 0,25 tách tốt ngang 0,75, chỉ là đảo chiều (mục 4.3).

**Hai công dụng:**
1. **Chọn tham số chuẩn hóa cho "DINOv3 + chuẩn hóa" mà không dùng nhãn thật/giả.** Dùng đặc trưng của "DINOv3 cơ bản" (CLS lớp cuối) và phần chọn tham số.
   - Xét kích thước s ∈ {192, 160, 128, 112} và chất lượng q ∈ {95, 90, 85}, theo thứ tự nhẹ nhất trước: s lớn trước, rồi q lớn trước.
   - Chọn cặp (s, q) đầu tiên mà, sau khi cả hai lớp đi qua chuẩn hóa, **kiểu file có độ tách cao nhất** vẫn ≤ 0,55.
   - Lý do không dùng AUROC gộp: nếu một kiểu tách được hoàn toàn còn các kiểu khác không tách được, AUROC gộp bị pha loãng. Ví dụ với cách chọn cũ theo 14 generator, kiểu của DCFace chỉ chiếm 1/14 lớp B; nếu chỉ kiểu này tách được hoàn toàn, AUROC gộp khoảng 1/14 × 1 + 13/14 × 0,5 ≈ 0,54, vẫn "đạt" ngưỡng 0,55. Lấy mức cao nhất theo kiểu thì không bị pha loãng như vậy.
   - Nếu không cặp nào đạt, lấy cặp có độ tách cao nhất (theo kiểu) thấp nhất và ghi vào phần giới hạn.
2. **Đo mức lộ lịch sử xử lý của từng biểu diễn** trên phần báo cáo (không dùng để chọn gì): DINOv3 lớp cuối, nhiều lớp, sau khi chiếu, CLIP-L, phổ Fourier. Đo trên file gốc, sau chuẩn hóa, và sau từng chuỗi xử lý chưa gặp. Kết luận chỉ giới hạn ở các lịch sử xử lý, biểu diễn và probe đã thử.

Probe này chỉ cho biết một biểu diễn còn phân biệt được **hai kiểu xử lý cụ thể** hay không. Độ tách gần 0,5 không chứng minh mọi lối tắt đã biến mất, và cũng không phải giới hạn trên cho mức lối tắt mà detector thật dùng.

---

## 9. Phần ba — Đánh giá

### 9.1. Bốn điều kiện file test

Các phép dưới đây đều làm trên file, trước bước resize về 224 của model.

| Điều kiện | Cách làm | Dùng để |
|---|---|---|
| Gốc | File như trong dữ liệu | So với các bài khác. Con số này bị lối tắt thổi phồng |
| Đồng nhất hóa | Mọi ảnh thật và giả đi qua cùng một chuỗi: resize về s×s (bicubic, có khử răng cưa), lưu JPEG chất lượng q, lấy mẫu màu 4:2:0 (s và q chọn ở mục 8.5) | Chọn cấu hình trên val, kết quả phụ |
| **Xử lý chưa gặp** | Mọi ảnh thật và giả đi qua **hai chuỗi**, mỗi chuỗi cho một bản test riêng. Chuỗi một: resize về 180 bilinear, lưu WebP chất lượng 80. Chuỗi hai: resize về 192 Lanczos, lưu JPEG 2000 với tỷ lệ nén 20:1. Không detector nào thấy điều kiện này khi huấn luyện hay chọn cấu hình | **Kết quả chính cho phương pháp:** trung bình hai chuỗi, từng chuỗi báo riêng |
| Ngụy trang | Chỉ ảnh AI được "lưu kiểu ảnh thật" (mục 7.2), ảnh thật giữ nguyên | APCER, hệ quả bảo mật |

Lý do chọn "xử lý chưa gặp" làm điều kiện chính:
- cả hai lớp đi qua cùng một phép xử lý, nên định dạng và kích thước không còn lộ nhãn. Dung lượng có thể vẫn lộ, kiểm tra ở dưới;
- không detector nào được huấn luyện với phép xử lý này, nên so sánh công bằng giữa phương pháp và các đối chứng có tăng cường.

**Vì sao hai chuỗi:**
- Chuỗi WebP được chọn tay và khá gần tập biến thể: cùng là nén theo khối có mất mát như JPEG, và 180 nằm giữa 160 và 200. Phương pháp ước lượng các hướng cần xóa từ chính tập biến thể, nên có thể thắng chỉ vì chuỗi test giống tập biến thể, hoặc thắng hay thua do may rủi của đúng một chuỗi.
- Chuỗi hai khác hẳn tập biến thể ở cả hai bước: nội suy Lanczos (tập biến thể chỉ dùng bicubic), kích thước 192 (không có trong tập biến thể), nén wavelet của JPEG 2000 (không chia khối 8×8).
- Quy tắc kết luận dùng trung bình hai chuỗi (mục 10). Nếu hai chuỗi cùng chiều, kết luận đứng vững hơn. Nếu ngược chiều, bài phải nói rõ kết quả phụ thuộc chuỗi xử lý, dù trung bình có đạt ngưỡng.
- Tỷ lệ nén 20:1 cho file cỡ vài KB, gần cỡ file WebP 80 ở 180 px. Tham số này chốt khi khóa bước một, sau khi xem bằng mắt vài ảnh FFHQ để chắc ảnh không vỡ rõ (không cần điểm detector nào). Pillow 12.3 trong `.venv` ghi được cả WebP lẫn JPEG 2000; phải kiểm tra lại trên image Kaggle trong lần chạy thử.

**Kiểm tra lối tắt còn sót ở mức file:** chạy lại các bộ phân loại metadata của mục 4.2 (cùng sáu lượt chia, cùng cây quyết định, gồm dung lượng và byte trên điểm ảnh) trên file đầu ra của từng điều kiện.
- Lý do: sau xử lý, định dạng và kích thước đã giống nhau, nhưng dung lượng vẫn có thể lộ nhãn. Ví dụ ảnh phóng to từ 112 px ít chi tiết nên nén nhỏ hơn ảnh thật.
- Đọc theo |AUROC − 0,5|. Nếu metadata vẫn đoán được nhãn sau một điều kiện, kết quả trên điều kiện đó phải ghi rõ là file chưa đồng nhất hoàn toàn.
- Phép kiểm tra này chấm điểm trên file test, nên chạy trong lần chạy duy nhất sau khi khóa bước hai. Trước đó chỉ được thử trên val của lượt phát triển. Nếu xem trước trên test rồi đổi chuỗi xử lý thì là chọn theo test.

**Không điều kiện nào xóa sạch lối tắt.** Ví dụ DCFace có kích thước gốc 112 px, sau resize vẫn thiếu chi tiết cao tần so với ảnh thật 244 px. Ảnh thật vốn đã là JPEG nên còn bị nén hai lần. Phần dư này đo bằng ba cách: bộ phân loại metadata trên file đầu ra (ở trên), probe FFHQ sau xử lý (mục 8.5) và detector phổ Fourier (mục 7.1). Kết quả ghi vào phần giới hạn.

### 9.2. Các detector được so sánh

Mọi detector dùng cùng sáu lượt chia, cùng hồi quy logistic, cùng quy tắc chọn C (mục 8.2) và cùng quy tắc ngưỡng.

| Detector | Mô tả | Vì sao cần |
|---|---|---|
| Phổ Fourier | Phổ Fourier theo bán kính của v1 (192 số), hồi quy logistic, huấn luyện trên file gốc | Đối chứng dương cho phép thử ảnh thật; đo dấu vết kích thước còn sót trong điểm ảnh; nối mạch với nhánh Forensic của v1 (mục 7.1). Khám phá |
| DINOv3 cơ bản | CLS lớp cuối, hồi quy logistic, huấn luyện trên file gốc | Dạng detector của các bài ở mục 5; tương ứng nhánh Global của v1 |
| DINOv3 + tăng cường | Như trên, huấn luyện thêm trên đúng các biến thể xử lý của mục 8.2 | Cách sửa hiển nhiên nhất, ở dạng các bài khác hay dùng. Khám phá |
| **Nhiều lớp + tăng cường** | Cùng đặc trưng với phương pháp (mục 8.2, tập lớp chọn trên val), cùng biến thể, **không xóa hướng**. Chính là phương pháp với k = 0 | **Đối thủ trong mốc đi hay dừng và kiểm định phương pháp.** Chỉ khác phương pháp đúng ở phép xóa hướng, nên nếu phương pháp thắng thì biết thắng nhờ cái gì |
| DINOv3 + chuẩn hóa | Như "DINOv3 cơ bản", nhưng chuẩn hóa (resize về s, lưu JPEG chất lượng q, chọn ở mục 8.5) là bước tiền xử lý cố định của detector: áp cho mọi ảnh huấn luyện, và áp lên file test ở cả bốn điều kiện | Khử thiên lệch ở mức dữ liệu |
| CLIP-L (công thức UnivFD) | CLIP ViT-L/14 (`openai/clip-vit-large-patch14`) đóng băng, vector CLS cuối, hồi quy logistic, huấn luyện lại trên file gốc của nhóm. **Chỉ ở dạng detector cơ bản**: không tăng cường, không phép chiếu. Chạy trên bốn điều kiện test (cả hai chuỗi), đối chứng ảnh thật và probe FFHQ | Đối chứng phổ biến nhất, so cùng điều kiện huấn luyện. Cho biết kết luận về lối tắt có vượt ra ngoài DINOv3 không. Trong các phần đã lên kế hoạch, đây là phần cắt đầu tiên nếu thiếu giờ (mục 14) |
| **Phương pháp đề xuất** | Mục 8 | |
| Tham khảo: checkpoint công khai UnivFD và CNNDetection | Dùng nguyên, ngưỡng chốt trên val của nhóm | Chỉ để tham khảo. Hai checkpoint này học trên dữ liệu khác, nên không kết luận bên nào hơn |
| Nếu kịp: nhiều lớp + phổ Fourier | Nối đặc trưng "nhiều lớp" với phổ Fourier, một hồi quy logistic, có tăng cường | Trả lời lại câu hỏi của proposal: phổ Fourier có thêm được gì khi file không còn lộ nhãn. Khám phá |
| Nếu kịp: DINOv3 ViT-L | Bản trên kho `timm` (`timm/vit_large_patch16_dinov3.lvd1689m`, không cần xin quyền), áp cho "DINOv3 cơ bản" và phương pháp đề xuất | Trả lời câu hỏi về cỡ backbone. Các bài khác dùng bản 7B |

### 9.3. Ablation (chạy trên đặc trưng đã lưu, gần như không tốn GPU)

| Đặc trưng | Tăng cường | Xóa hướng xử lý |
|---|---|---|
| Lớp cuối | không / có | không / có |
| Nhiều lớp | không / có | không / có |

Tổng 8 cấu hình, cho biết đóng góp riêng của từng thành phần. Phép so "nhiều lớp + tăng cường, không xóa hướng" với phương pháp đề xuất nay là kiểm định chính (mục 10); các ô còn lại là khám phá. Nếu phần lớn mức cải thiện so với "DINOv3 + tăng cường" đến từ đặc trưng nhiều lớp chứ không phải từ việc xóa hướng, bài phải nói rõ.

Các ablation khám phá khác, đều chạy trên đặc trưng đã lưu:
- **Cách gộp patch:** ba cách, cho "nhiều lớp + tăng cường" và cho phương pháp:
  - CLS nối gộp trung bình (mặc định);
  - thêm gộp lớn nhất;
  - thêm gộp top-k, k = 10.

  Ở mỗi lượt giữ nguyên tập lớp, C và k (số hướng xóa) đã chọn cho cấu hình mặc định, không chọn lại; U được ước lượng lại trên đặc trưng mới. Như vậy chỉ đổi đúng cách gộp.
  - Xem riêng các generator chỉ sửa một vùng hoặc đổi thuộc tính (SD Inpainting, Palette, AttGAN, STARGAN, STGAN), vì gộp trung bình chia đều cho 196 ô nên pha loãng tín hiệu của vài ô bị sửa.
  - Gộp lớn nhất giữ được tín hiệu của một ô bị sửa nhưng dễ bị một ô mang dấu nén hay nhiễu chi phối. Gộp top-k lấy trung bình 10 ô mạnh nhất nên ổn định hơn, đổi lại hơi pha loãng khi vùng bị sửa rất nhỏ.
  - Chạy cả đối chứng ảnh thật cho hai dòng thêm, vì cả hai cách đều nhấn vào vài ô nổi bật, có thể là ô mang dấu nén.
  - k = 10 cố định từ trước, không chọn trên val hay test. Muốn thử thêm giá trị k khác thì mỗi giá trị tốn thêm khoảng 4 GB đặc trưng (mục 13).
- **Nguồn ước lượng hướng:** U từ hiệu đặc trưng của cả hai lớp (mặc định) so với U chỉ từ ảnh thật train (mục 8.1).
- **Đối chứng hướng ngẫu nhiên và cặp cố định:** xem mục 8.4.
- **Bảng 2×2:** chuẩn hóa dữ liệu (không/có) × phương pháp (không/có), để tách hiệu quả của sửa dữ liệu khỏi sửa mô hình. Lưu ý chi phí ở mục 13.

### 9.4. Chỉ số và thống kê

**AUROC theo từng generator:** ảnh thật test của nhóm đó so với ảnh AI của generator đó. Khoảng tin cậy 95% bằng bootstrap 2.000 lần, lấy mẫu riêng trong từng lớp:
- ảnh thật lấy mẫu lại **theo khóa người**, vì một người có thể có tới 74 ảnh (mục 3.3);
- ảnh AI của StableDiffusion1.5 và StableDiffusion_Inpainting cũng lấy theo khóa người; các generator khác lấy theo ảnh;
- khi so hai detector hay hai điều kiện, dùng chung một bộ chỉ số lấy mẫu, để hiệu số có khoảng tin cậy đúng.

**Đơn vị suy luận là 6 nhóm, không phải 14 generator.** Các generator cùng nhóm dùng chung ảnh thật và chung một detector, nên không độc lập.
- Giá trị của một nhóm là trung bình các generator trong nhóm.
- Giá trị tổng là trung bình 6 nhóm, báo kèm giá trị nhỏ nhất và lớn nhất trong 6 nhóm.

**So hai detector:** lấy hiệu số của từng nhóm (6 hiệu số).
- **Kết quả chính là chính 6 hiệu số:** báo đủ sáu con số, trung bình của chúng và số nhóm cùng chiều.
- Kèm theo là kiểm định đổi dấu một phía trên 6 hiệu số. Với 6 nhóm, chỉ hiệu ứng cùng chiều ở gần như mọi nhóm mới đạt ý nghĩa. Để p ≤ 0,05, cần cả 6 nhóm cùng chiều (p = 1/64 ≈ 0,016), hoặc 5 nhóm cùng chiều và nhóm còn lại ngược chiều rất nhẹ.
- **p này chỉ là xấp xỉ, không gọi là chính xác.** p chỉ chính xác nếu, dưới giả thuyết không, mỗi hiệu số đổi dấu được độc lập với các hiệu số khác. Ở đây hai lượt bất kỳ dùng chung 2–3 nhóm train, và mỗi nhóm vừa làm val ở lượt này vừa làm test ở lượt khác, nên điều kiện đó không được bảo đảm. Nhiều khả năng p thực tế lạc quan hơn con số tính được. Đây là vấn đề quen thuộc khi kiểm định trên cross-validation (Nadeau và Bengio, mục 18). Ghi rõ trong bài.
- Ba seed chỉ đo dao động do sinh biến thể, không phải dao động do chọn generator.
- Ngưỡng 5 điểm phần trăm và 0,02 AUROC (mục 10) là tiêu chí cho **ước lượng điểm**. "Chưa kết luận" không có nghĩa là không có hiệu ứng: kết quả dưới ngưỡng hoặc p lớn vẫn có thể tương thích với một hiệu ứng có ích.
- Phạm vi kết luận: 14 generator này với cách chia này, không phải mọi generator mới.
- Câu viết sẵn khi hiệu trung bình đạt ngưỡng nhưng p > 0,05: "k/6 nhóm cùng chiều, ước lượng X, chưa đủ bằng chứng để kết luận".

**Điểm vận hành:** APCER theo từng generator ở ngưỡng BPCER 5% đã chốt trên val. Luôn báo kèm AUROC, để không nhầm việc dịch ngưỡng với cải thiện khả năng phân biệt.

**Dòng độ nhạy:** mọi kết quả chính tính thêm một lần sau khi bỏ khỏi phần chấm điểm nhóm 6 (val của lượt phát triển, gồm Palette và STARGAN đã xem ở v1), StableDiffusion_Inpainting (đã xem ở v1), và mọi ảnh còn lại trùng pilot v1 (2.628 ảnh, mục 3.3).

---

## 10. Ba kiểm định xác nhận

Ba kiểm định này được khóa trước khi tính bất kỳ điểm nào trên test hay trên tập FFHQ đăng ký trước.
- Mỗi kiểm định trả lời một câu hỏi riêng, có quy tắc kết luận riêng. Không gộp hiệu chỉnh đa kiểm định giữa ba câu hỏi.
- Mọi phân tích khác là **khám phá**: báo ước lượng kèm khoảng tin cậy, không tuyên bố có ý nghĩa thống kê.

| Kiểm định | Đại lượng | Quy tắc kết luận |
|---|---|---|
| **Ảnh thật** (DINOv3 cơ bản) | Trên 1.000 ảnh FFHQ đăng ký trước: tỷ lệ bị từ chối (BPCER) ở ngưỡng đã chốt trên val của từng lượt, bản "lưu kiểu ảnh thật" trừ bản gốc. Lấy trung bình qua 6 detector. Khoảng tin cậy bootstrap theo ảnh, ghép cặp, 2.000 lần, cùng bộ chỉ số cho mọi phiên bản và mọi detector | Xét theo thứ tự: (1) **có hiệu ứng** nếu ước lượng ≤ −5 điểm phần trăm và cận trên của khoảng 95% < 0; (2) nếu không, **không đáng kể** khi khoảng 90% nằm trọn trong (−5; +5) điểm phần trăm; (3) còn lại là chưa kết luận. "Không đáng kể" chỉ nói về hiệu BPCER trung bình trên FFHQ, ở các ngưỡng đã chốt. Nếu BPCER bản gốc dưới 5%, nhánh (1) không thể xảy ra (mục 7.3). Báo thêm hai phép so phụ (chỉ resize, chỉ nén), BPCER bản gốc, số ảnh đổi quyết định, từng lượt chia, độ dịch trên thang logit, và kết quả của đối chứng dương "Phổ Fourier" |
| **Ngụy trang** (DINOv3 cơ bản) | Hiệu APCER (ngụy trang trừ gốc) của từng generator, trung bình trong nhóm rồi trung bình 6 nhóm | **Có hiệu ứng** nếu trung bình ≥ 5 điểm phần trăm **và** kiểm định đổi dấu cho p ≤ 0,05 |
| **Phương pháp** (phương pháp đề xuất so với nhiều lớp + tăng cường) | Hiệu AUROC dưới điều kiện "xử lý chưa gặp", trung bình hai chuỗi (từng chuỗi báo riêng). Lấy trung bình 3 seed, rồi trung bình trong nhóm, rồi trung bình 6 nhóm | **Phương pháp hơn** nếu trung bình ≥ 0,02 **và** kiểm định đổi dấu cho p ≤ 0,05. Nếu trung bình ≥ 0,02 nhưng p > 0,05, dùng câu viết sẵn ở mục 9.4. Báo thêm APCER khi ngụy trang và AUROC trên file gốc. So với "DINOv3 + tăng cường" chỉ là khám phá |

**Kết quả nào cũng phải báo**, kể cả âm hay chưa kết luận.
- p của kiểm định đổi dấu là xấp xỉ (mục 9.4). Mỗi kiểm định dùng mức 0,05 cho riêng câu hỏi của nó, và luôn báo kèm 6 hiệu số.
- Theo định vị ở mục 1.4, hai kiểm định đầu là phần xác nhận của quy trình đánh giá; kiểm định thứ ba là phần phương pháp.
- Nếu kiểm định ảnh thật ra "không đáng kể", chỉ được kết luận detector DINOv3 không thưởng kiểu lưu JPEG 244 px. Lối tắt kích thước đọc ở chiều ngược lại (mục 7.3). Nếu cả hai đều nhỏ, kết quả củng cố nhận định của các bài ở mục 5, và động cơ của việc xóa hướng xử lý yếu đi; phần thảo luận phải nói rõ.

---

## 11. Quy tắc dùng dữ liệu và khóa thiết kế

**Vấn đề của vòng xoay:** ở lượt k, nhóm k+1 làm val, nhưng nhóm k+1 lại là test của lượt k+1, và detector của hai lượt kề nhau dùng chung 3 trong 4 nhóm train. Mỗi nhóm đều làm val đúng một lần. Vì vậy nếu nhóm xem val của cả sáu lượt rồi chỉnh thiết kế, thực chất là đã thấy hành vi của cả 14 generator trước khi thi.

**Quy tắc:**
- **Lượt phát triển là lượt 5** (test là nhóm 5, val là nhóm 6 gồm Palette và STARGAN). Chọn lượt này vì STARGAN đã bị xem ở v1, nên chỉ "mất" thêm Palette. Mọi việc làm bằng tay chỉ được nhìn val của lượt này và tập FFHQ phát triển: thử biến thể, thử tập lớp, xem phép chiếu có tác dụng không, mốc đi hay dừng, thử phép xác nhận ở mục 7.
- **Năm lượt còn lại:** chọn cấu hình và ngưỡng tự động theo val của chính lượt đó (mục 8.2), bằng script đã khóa. Không ai xem số liệu val của các lượt này trước khi chạy test.
- Tham số chuẩn hóa (s, q) chọn bằng probe trên FFHQ, không cần nhãn thật/giả (mục 8.5).
- **Ảnh đã dùng ở v1:** 4.451 ảnh của thiết kế chính đã có mặt trong pilot v1 (mục 3.3). Các ảnh này không bị loại khỏi thiết kế chính, nhưng mọi kết quả chính có dòng độ nhạy bỏ chúng (mục 9.4). Không tập nào trong v2 được gọi là "test độc lập hoàn toàn" khi viết bài.
- **Ba tập FFHQ** có danh sách ảnh đóng dấu sha256 (mục 3.4). Tập đăng ký trước và phần báo cáo của tập probe không được dùng cho bất kỳ quyết định phát triển nào.
- Trích đặc trưng của ảnh test và của tập FFHQ đăng ký trước trước giờ khóa thì được, vì trích đặc trưng không cho ra điểm số. **Tính điểm, AUROC, APCER hay BPCER trên test và trên tập FFHQ đăng ký trước chỉ làm sau khi khóa bước hai, và chỉ một lần cho mỗi detector và điều kiện.**

**Khóa hai bước:**

| Bước | Thời điểm | Khóa những gì |
|---|---|---|
| Một | 02/12 | Dữ liệu, lượt phát triển, ba tập FFHQ (sha256 của danh sách ảnh), bốn điều kiện test với hai chuỗi xử lý chưa gặp (gồm tỷ lệ nén JPEG 2000), tập biến thể, danh sách đặc trưng cần trích, cách tìm hướng (SVD không trừ trung bình), lưới cấu hình và quy tắc hòa, danh sách detector, ba kiểm định và quy tắc kết luận, đối chứng dương, quy tắc của dòng độ nhạy (danh sách ảnh trùng v1), các câu viết sẵn |
| Hai | Trưa 04/12 | Đặc tả cuối của phương pháp sau khi phát triển trên lượt phát triển; kết quả mốc đi hay dừng; mã commit của script chọn cấu hình và chấm điểm, khóa trước khi chạy |

- Cả hai bước ghi vào `PREREGISTRATION.md`, kèm giờ khóa và mã commit. File đó đã được viết lại theo tài liệu này ngày 02/12, thay cho bản nháp năm phép so sánh theo PROPOSAL (chưa từng được khóa), và đang chờ nhóm duyệt. Bảng thay đổi so với PROPOSAL ở mục 19.3.
- Khi khóa, commit cả tài liệu này (hiện chưa được Git theo dõi), vì `PREREGISTRATION.md` trỏ về các mục của nó.
- Nếu phải đổi gì sau khi khóa, ghi rõ thay đổi, lý do và thời điểm. Phần bị đổi chuyển thành khám phá.

---

## 12. Đầu ra và bố cục bài

**Đầu ra:**
- Mỗi detector, mỗi điều kiện, mỗi lượt chia ghi một file `per_generator.csv` với các cột: `rotation, test_group, generator, detector, condition, seed, auroc, auroc_ci_low, auroc_ci_high, apcer, bpcer, threshold, n_real, n_fake`. Hai chuỗi xử lý chưa gặp là hai giá trị `condition` riêng.
- Đối chứng ảnh thật ghi thêm một file theo từng cặp: mỗi dòng là một ảnh FFHQ, một phiên bản, một detector, một lượt, gồm điểm và quyết định. Cần file này để tái tạo bootstrap ghép cặp và Hình 2.
- Bộ phân loại metadata trên file đầu ra của từng điều kiện ghi theo cùng khuôn với `results/audit/metadata_baselines_main.csv`.
- Mọi con số trong bài sinh tự động từ các file này, không chép tay.

**Bảng và hình dự kiến (8 trang):**
- **Bảng 1:** kiểm toán metadata (mục 4.2), đã có số.
- **Bảng 2:** các detector × bốn điều kiện, gồm AUROC trung bình 6 nhóm (nhỏ nhất, lớn nhất) và APCER khi ngụy trang.
- **Bảng 3:** ablation (mục 9.3).
- **Hình 1:** sơ đồ quy trình đánh giá và phương pháp.
- **Hình 2:** AUROC theo từng generator (file gốc so với xử lý chưa gặp), kèm tỷ lệ từ chối ảnh thật FFHQ theo từng cách lưu (bản gốc, chỉ resize, kiểu ảnh thật, 6 kiểu file ảnh giả).

---

## 13. Hạ tầng và tính toán

- **Máy chạy:** việc cần GPU chạy trên Kaggle, mặc định RTX Pro 6000 (95 GB). Kernel RTX **không có internet**, nên code, trọng số model và dữ liệu phải được gắn sẵn dưới dạng dataset private.
  - DINOv3 bản `facebook/` cần xin quyền trên Hugging Face, nên tải bằng token đã được duyệt rồi upload thành dataset (không đưa token vào code).
  - CLIP-L và bản DINOv3 trên `timm` không cần xin quyền, tải được bằng một kernel CPU có internet.
- **Dữ liệu trên Kaggle:**
  - `dinhbaobao/aiface-v2-raw` và `dinhbaobao/aiface-v2-raw-extra`: archive AI-Face và ảnh thật imdb_wiki;
  - `rahulbhalley/ffhq-1024x1024`: FFHQ;
  - `dinhbaobao/facetrace-code`: code đã commit.
  - Ảnh nằm trong zip; phải đọc theo thứ tự trong archive, vì đọc ngẫu nhiên trên Kaggle rất chậm.
- **Mọi thao tác Kaggle** đi qua `python -m tools.kaggle`, công cụ này ghi lại từng lần chạy trong `runs/`.
- **Ước tính cho DINOv3 ViT-B:** khoảng 500.000 lượt ảnh với 1 seed biến thể, khoảng 880.000 với 3 seed:
  - 47.356 ảnh gốc;
  - khoảng 190.000 biến thể cho mỗi seed (4 biến thể cho mỗi ảnh, sinh một lần, dùng lại cho mọi lượt chia mà ảnh đó thuộc train);
  - khoảng 166.000 ảnh cho các điều kiện còn lại: đồng nhất hóa và hai chuỗi xử lý chưa gặp, mỗi cái 47.356 ảnh, cộng ngụy trang 23.678 ảnh AI;
  - tối đa khoảng 100.000 ảnh FFHQ cho đối chứng và probe (gồm 12 cặp s, q ứng viên, và hai lớp của probe sau mỗi chuỗi xử lý chưa gặp).
- **Ước tính cho CLIP-L:** chỉ detector cơ bản, nên không cần biến thể tăng cường. Khoảng 245.000 lượt ảnh: ảnh gốc, các điều kiện test và khoảng 30.000 ảnh FFHQ (đối chứng ảnh thật, probe không có các cặp s, q ứng viên). ViT-L/14 nặng khoảng 4–5 lần ViT-B/16 về tính toán.

  Phần GPU trên RTX Pro 6000 chỉ vài chục phút. Nút thắt là giải mã, nén và resize trên CPU (48 lõi, chạy trong cùng kernel), nên phải đo trên 1–2% dữ liệu trước rồi nhân lên. Mọi phần huấn luyện và chọn cấu hình chạy trên đặc trưng đã lưu.
- **Những gì kernel trích đặc trưng phải tính** (đã chốt ngày 02/12; bỏ sót là phải đọc lại toàn bộ ảnh):
  - DINOv3 ở lớp 6, 9 và 12: CLS, gộp trung bình, gộp lớn nhất và gộp top-k (k = 10) của patch;
  - phổ Fourier theo bán kính, 192 số;
  - CLIP-L: vector CLS cuối, cho các ảnh nêu ở trên.
- **Loader hiện có chưa đủ:** `src/models/dinov3.py` chỉ trả CLS và patch của lớp cuối. Kernel mới phải lấy đầu ra lớp 6 và 9, áp LayerNorm cuối đúng một lần, bỏ token register, giữ đúng 196 patch, và kiểm tra lớp 12 khớp `last_hidden_state` trên đúng phiên bản Transformers của image Kaggle.
- **Dung lượng:** ba lớp × (768 × 4) = 9.216 số mỗi ảnh, khoảng 18,4 KB ở float16. Với khoảng 880.000 ảnh là khoảng 16 GB; phổ Fourier và CLIP-L thêm dưới 1 GB. Sát giới hạn 20 GB của `/kaggle/working`, nên:
  - lưu float16, ghi thành nhiều shard;
  - tách đầu ra thành nhiều kernel, ví dụ một kernel cho ảnh gốc, các điều kiện test và FFHQ, mỗi seed biến thể một kernel riêng;
  - nếu vẫn chật, chỉ lấy gộp lớn nhất và gộp top-k ở lớp 12.
- **Phần chưa tính trong ước lượng trên:** bảng 2×2 ở mục 9.3 cần thêm biến thể đã chuẩn hóa và các điều kiện test đã chuẩn hóa; đối chứng ảnh thật cần 9 phiên bản cho 1.000 ảnh FFHQ đăng ký trước và 300 ảnh tập phát triển.
- **Huấn luyện:** khoảng 860 lần fit hồi quy logistic cho phần chính, trên khoảng 150.000 mẫu × 4.608 chiều, tốn vài giờ CPU. Chạy hồi quy logistic trên GPU, hoặc đẩy lên Kaggle.
  - 648 cho lưới của phương pháp (3 tập lớp × 4 giá trị k × 3 giá trị C × 6 lượt × 3 seed);
  - 162 cho "nhiều lớp + tăng cường" (3 tập lớp × 3 giá trị C × 6 lượt × 3 seed). Cặp cố định ở mục 8.4 dùng lại các fit này;
  - 54 cho đối chứng hướng ngẫu nhiên (3 lần rút × 6 lượt × 3 seed);
  - chưa tính các ablation khác ở mục 9.3.
- **Đo trước khi chạy thật:** lần đọc toàn bộ 47.356 ảnh trước đây mất 1.124 giây trên 4 CPU (`runs/experiments/exp_0005/metrics.json`), chưa tính sinh biến thể và chạy model. Phải chạy thử 1–2% dữ liệu từ đầu đến cuối trên RTX offline, đo riêng giải mã và nén, trích đặc trưng, fit, ghi shard, rồi mới nhân lên.

---

## 14. Phân công và lịch (chờ chốt ngày dừng thí nghiệm)

**Vai trò:**

| Người | Phụ trách |
|---|---|
| Bảo | Dữ liệu, kiểm toán, các phép xử lý ảnh, thống kê |
| Linh | Mô hình: trích đặc trưng, phương pháp, các detector đối chứng |
| Nguyên | Né tránh và bảo mật: điều kiện ngụy trang, APCER và BPCER, checkpoint công khai |
| Mentor | Duyệt thiết kế, chọn hướng phương pháp cùng Linh, đọc bản nháp |

**Đề xuất:** dời ngày dừng thí nghiệm từ 04/12 sang **23:59 ngày 06/12**, và ngày gửi bản nháp cho mentor từ 06/12 sang **tối 07/12**.

| Ngày | Bảo | Linh | Nguyên |
|---|---|---|---|
| 02/12 | Commit kiểm toán ở mục 4.1 và 4.3. Code các phép xử lý (biến thể, bốn điều kiện với hai chuỗi xử lý chưa gặp, lưu kiểu ảnh thật, 6 kiểu file ảnh giả) và ba tập FFHQ kèm sha256. Danh sách ảnh trùng v1. Viết lại `PREREGISTRATION.md`. **Khóa bước một** | Chạy thử 1–2% từ đầu đến cuối trên RTX offline (kiểm tra Pillow của Kaggle ghi được WebP và JPEG 2000, lớp 12 khớp `last_hidden_state`). Sau đó kernel trích đặc trưng DINOv3-B, lớp {6, 9, 12} (CLS, gộp trung bình, gộp lớn nhất, gộp top-k), cộng phổ Fourier: ảnh gốc, biến thể, hai chuỗi xử lý chưa gặp, ngụy trang, FFHQ (gồm 12 cặp s, q ứng viên và 9 phiên bản đối chứng). CLIP-L (vector cuối) cho ảnh gốc, điều kiện test và FFHQ | Điều kiện ngụy trang, code APCER và BPCER. Chạy thử checkpoint công khai |
| 03/12 | Sáng: probe FFHQ theo từng kiểu file, chọn s và q. Sau đó: script thống kê (bootstrap, đổi dấu), bắt đầu viết nháp phần kiểm toán | Khi có s, q: trích thêm điều kiện đồng nhất hóa (khoảng 47.000 ảnh). Các detector đối chứng và phép xác nhận lối tắt **chỉ trên lượt phát triển** và tập FFHQ phát triển. Phát triển phương pháp trên lượt phát triển | Checkpoint công khai; ngưỡng chốt tự động theo val của từng lượt |
| Trưa 04/12 | | **Mốc đi hay dừng** (mục 8.3). **Khóa bước hai** | |
| Chiều 04/12 | Chạy một lần: chọn cấu hình tự động cho mọi lượt, chấm test cho mọi detector và điều kiện, chấm tập FFHQ đăng ký trước, bộ phân loại metadata trên file đầu ra của các điều kiện | Như cột trái | Như cột trái |
| 05/12 | Bảng và hình từ `per_generator.csv` | Ablation; DINOv3 ViT-L nếu kịp | Bảng bảo mật |
| 06/12 | Dự phòng. Dừng thí nghiệm 23:59 | Dự phòng | Dự phòng |
| 07–09/12 | Viết bài, gửi mentor tối 07/12, sửa theo góp ý, nộp trước 12:00 ngày 09/12 | | |

**Nếu giữ ngày dừng 04/12, hoặc chạy thử cho thấy không đủ giờ:** cắt theo chi phí trích đặc trưng, không theo số bảng.
- DINOv3 ViT-L và "nhiều lớp + phổ Fourier" vốn chỉ chạy nếu kịp, nên không chạy.
- Trong các phần đã lên kế hoạch, cắt CLIP-L đầu tiên. Khi đó kết luận về lối tắt chỉ nói cho DINOv3.
- **Giữ** "nhiều lớp + tăng cường": nó chỉ là phương pháp với k = 0, chạy trên đặc trưng đã trích, gần như không tốn gì, và là đối thủ trong kiểm định phương pháp.
- **Giữ** chuỗi xử lý chưa gặp thứ hai: nó nằm trong đại lượng chính của kiểm định phương pháp, và chỉ tốn CPU cộng một lượt trích đặc trưng. Nếu đến lúc khóa bước hai mà vẫn không chạy được (ví dụ Kaggle không ghi được JPEG 2000), ghi vào `PREREGISTRATION.md` trước khi chấm test rằng đại lượng chính chỉ dùng chuỗi một.
- Giữ phổ Fourier, gộp lớn nhất và gộp top-k (đã nằm trong kernel trích đặc trưng).
- Mốc đi hay dừng và khóa bước hai dời lên tối 03/12.

---

## 15. Các phương án đã cân nhắc và không chọn

| Phương án | Vì sao không chọn |
|---|---|
| Giữ nguyên mô hình ba nhánh của v1 (Global, Local, Forensic, mỗi nhánh một MLP, rồi lấy trung bình xác suất) và chạy đủ 7 tổ hợp nhánh | Nhiều bảng nhưng không trả lời câu hỏi chính; gộp bằng trung bình xác suất không phải điểm mới. Ba nhánh không bị bỏ hẳn: Global là "DINOv3 cơ bản", Local được gộp vào đặc trưng nhiều lớp (mục 8.2), Forensic giữ thành detector "Phổ Fourier" (mục 7.1) |
| Bỏ hẳn nhánh Forensic | Mất đối chứng dương cho phép thử ảnh thật, và mất cách đo dấu vết kích thước còn sót trong điểm ảnh. Kết quả Forensic tụt từ 0,970 xuống 0,460 khi nén JPEG là hình ảnh rõ nhất của lối tắt, và nối mạch với v1. Chi phí giữ lại gần như bằng 0 |
| Bỏ CLIP-L | Kết luận về lối tắt chỉ gói trong DINOv3, và reviewer sẽ hỏi vì sao không so với UnivFD. Giữ ở dạng detector cơ bản để chi phí vừa phải |
| Chỉ một chuỗi xử lý chưa gặp (WebP) | Chuỗi này chọn tay và gần tập biến thể; kiểm định phương pháp sẽ phụ thuộc may rủi của đúng một chuỗi |
| PCA (có trừ trung bình) để tìm hướng xử lý | Có thể bỏ mất hướng dịch chung mà phép xử lý luôn đẩy đặc trưng tới. Thay bằng SVD không trừ trung bình (mục 8.2) |
| Một probe chung cho cả sáu kiểu file | Một hướng chung có thể bỏ sót hướng riêng của từng kiểu. Thay bằng một probe cho mỗi kiểu (mục 8.5) |
| Gộp patch bằng top-k theo điểm của từng ô, hoặc attention pooling | Cần lưu đủ 196 token patch: khoảng 300 KB mỗi ảnh mỗi lớp, hàng trăm GB nếu tính cả biến thể. Top-k theo điểm cần điểm cho từng ô, phải huấn luyện trước rồi chấm sau. Attention phải huấn luyện bằng gradient: thêm seed và siêu tham số, không còn là bộ phân loại tuyến tính như các detector khác. Thay bằng gộp lớn nhất và gộp top-k **theo từng chiều** (không cần điểm cho từng ô), tính ngay trong kernel (mục 9.3). Attention pooling để cho hướng phát triển sau |
| Thử nhiều giá trị k cho gộp top-k | Mỗi giá trị k thêm khoảng 4 GB đặc trưng, vượt giới hạn đầu ra của một kernel. Chỉ dùng một giá trị cố định trước, k = 10 |
| Ma trận 5×5: 5 cách xử lý dữ liệu huấn luyện × 5 điều kiện test | Quá lớn cho 8 trang và cho thời gian còn lại. Thay bằng một cách chuẩn hóa và bốn điều kiện test, trong đó có một điều kiện chưa gặp |
| Tinh chỉnh backbone (LoRA hay toàn bộ) | ARA cho thấy ở cỡ ViT-B, tinh chỉnh LoRA còn làm kết quả kém đi (mục 5). Tốn GPU và khó kiểm soát |
| Tinh chỉnh CNN (kiểu CNNDetection) qua sáu lượt chia | Tốn thời gian, và câu hỏi chính không cần |
| Dùng checkpoint công khai làm phép so sánh chính | Các checkpoint học trên dữ liệu khác nên không so được bên nào hơn. Chỉ để tham khảo |
| Chia lại theo họ generator (học trên GAN, test trên mô hình khuếch tán) | Các nhóm hiện trộn cả hai họ. Dựng cách chia mới sát hạn dễ sai danh tính và dễ chọn theo kết quả |
| Phân tích riêng ảnh hưởng của nguồn ảnh thật và cách cắt khung mặt | Mỗi nguồn ảnh chỉ thuộc một nhãn (imdb_wiki toàn là ảnh thật, mỗi generator toàn là ảnh AI), nên không tách được ảnh hưởng của nguồn khỏi ảnh hưởng của nhãn |
| Thí nghiệm EXIF, màu, tỷ lệ khung hình | Không nguồn nào có EXIF; mọi ảnh là RGB và vuông. Không có gì để thử |
| Lưới thí nghiệm nén JPEG hai lần | Đã gói vào phần ngụy trang (báo riêng ảnh gốc JPEG) và phần giới hạn |
| Kẻ tấn công thay thế (surrogate), kịch bản tệ nhất, bốn mức phòng thủ | Mở thành một câu chuyện thứ hai, không vừa 8 trang |
| Gộp mọi thứ thành một con số "tỷ lệ lối tắt" | Chuẩn hóa xóa cả dấu vết thật của generator, nên phần chênh lệch không đo được riêng lối tắt |

---

## 16. Rủi ro và giới hạn

| Rủi ro | Cách xử lý |
|---|---|
| Phương pháp không thắng "nhiều lớp + tăng cường" | Bài đã định vị quy trình đánh giá làm xương sống (mục 1.4), nên kết quả âm được báo như một ablation; mọi thí nghiệm khác vẫn dùng được |
| Kiểm định ảnh thật ra "không đáng kể" | Đó vẫn là phát hiện báo được (mục 10), nếu đối chứng dương "Phổ Fourier" cho thấy phép thử đủ nhạy (mục 7.3). Chuyển trọng tâm sang đánh giá |
| Chỉ có 6 nhóm, sức mạnh thống kê thấp, và các nhóm không độc lập hẳn | Nói rõ trong bài. Kết quả chính là 6 hiệu số và số nhóm cùng chiều; p chỉ là xấp xỉ; câu viết sẵn ở mục 9.4 |
| Lộ test qua vòng xoay val → test | Lượt phát triển và khóa hai bước (mục 11) |
| Ảnh đã dùng ở pilot v1 nằm lại trong v2 (4.451 ảnh) | Dòng độ nhạy bỏ các ảnh này (mục 3.3, 9.4); không gọi tập nào là test độc lập hoàn toàn |
| Nhiều ảnh thật của cùng một người làm khoảng tin cậy hẹp hơn thực tế | Bootstrap theo khóa người (mục 9.4) |
| Kết luận chính dựa vào chuỗi xử lý chưa gặp chọn tay | Hai chuỗi khác hẳn nhau (WebP, JPEG 2000), báo riêng từng chuỗi (mục 9.1). Vẫn chỉ là hai chuỗi cụ thể, ghi vào giới hạn |
| Xử lý chưa gặp vẫn để lộ nhãn qua dung lượng file | Chạy lại bộ phân loại metadata trên file đầu ra (mục 9.1) và báo kèm |
| Phải trích đặc trưng lại vì sai lớp, thiếu đặc trưng hay lỗi codec trên Kaggle | Chạy thử 1–2% từ đầu đến cuối trên RTX offline trước; kiểm tra lớp 12 khớp `last_hidden_state` (mục 13) |
| Reviewer chỉ ra phép chiếu bỏ không gian con đã có (Nuisance Attribute Projection, INLP, LEACE) | Định vị như ứng dụng có kiểm soát vào lối tắt kiểu lưu file và trích dẫn các kỹ thuật đó (mục 5) |
| Đặc trưng vượt dung lượng `/kaggle/working` (khoảng 16 GB so với giới hạn 20 GB) | Lưu float16, tách đầu ra thành nhiều kernel; nếu vẫn chật, chỉ giữ gộp lớn nhất và top-k ở lớp 12 (mục 13) |
| Các điều kiện test không xóa sạch lối tắt (DCFace 112 px, ảnh thật bị nén hai lần) | Đo phần dư bằng bộ phân loại metadata trên file đầu ra, probe FFHQ sau xử lý và phổ Fourier; ghi vào giới hạn. Không tuyên bố benchmark đã sạch |
| Reviewer hỏi vì sao dùng ViT-B trong khi các bài khác dùng 7B | Câu hỏi của bài là về lối tắt và cách đánh giá, không phải đua cỡ model. Thêm ViT-L nếu kịp; ghi vào giới hạn |
| Ảnh chỉnh sửa một vùng (Inpainting, Palette) và ảnh độ phân giải thấp (DCFace) khó với bộ phân loại tuyến tính | Báo theo từng generator. Mô tả theo loại generator và kích thước gốc |
| Kết quả chỉ trên ảnh tĩnh của AI-Face | Không tuyên bố hiệu quả cho hệ thống eKYC thật |

---

## 17. Cần chốt trước khi khóa

**Đã chốt ngày 02/12, trước khi chạy kernel trích đặc trưng:**
1. **Giữ** detector "Phổ Fourier" (đối chứng dương, đo dấu vết kích thước còn sót), **giữ** gộp lớn nhất và **thêm** gộp top-k với k = 10 (cả hai chỉ dùng cho ablation).
2. **Giữ** CLIP-L ở dạng detector cơ bản. Trong các phần đã lên kế hoạch, đây là phần cắt đầu tiên nếu thiếu giờ.
3. **Thêm** chuỗi xử lý chưa gặp thứ hai (Lanczos 192, JPEG 2000 tỷ lệ nén 20:1). Đại lượng chính của kiểm định phương pháp là trung bình hai chuỗi.

**Chốt trước khóa bước một:**

4. **Định vị bài** (mục 1.4): quy trình đánh giá làm xương sống, phương pháp là phần thứ hai. Linh và mentor quyết.
5. **Ngày dừng thí nghiệm:** 06/12 (đề xuất) hay giữ 04/12.
6. **Hướng phương pháp:** hướng ở mục 8 hay một trong hai hướng thay thế. Linh và mentor quyết.
7. **Lượt phát triển:** lượt 5 (đề xuất, mục 11).
8. **Các tham số cố định:**
   - tập biến thể xử lý;
   - hai chuỗi của điều kiện "xử lý chưa gặp", gồm tỷ lệ nén JPEG 2000;
   - quy tắc hòa khi chọn cấu hình (mục 8.2);
   - các ngưỡng: 0,01 (mốc đi hay dừng), 0,02 (kiểm định phương pháp), ±5 điểm phần trăm BPCER (kiểm định ảnh thật), 5 điểm phần trăm APCER (kiểm định ngụy trang), 5 điểm phần trăm BPCER (đối chứng dương), 0,55 cho độ tách max(AUROC, 1 − AUROC) của probe theo từng kiểu file.
9. **Giờ khóa** của hai bước trong `PREREGISTRATION.md`, phải trước khi tính bất kỳ điểm test nào.

---

## 18. Bài liên quan cần đọc (nhóm tự xác minh trước khi trích dẫn)

| Bài | Mã arXiv | Liên quan |
|---|---|---|
| Grommelt và cộng sự, "Fake or JPEG? Revealing Common Biases in Generated Image Detection Datasets" | 2403.17608 | Thiên lệch JPEG và kích thước; đối chứng FFHQ |
| "BIAS-ID: A Framework for Analyzing Transformation Biases in AI-Generated Image Detectors" (Ruhr University Bochum) | 2605.31153 | Cách đo độ dịch điểm; phân biệt thiên lệch với kém bền |
| "Dissect and Prune: Enhancing Robustness in AI-Generated Image Detection" (ICML 2026) | 2606.10309 | Giảm thiên lệch ở cấp mô hình |
| Shuai và cộng sự, "When Detectors Forget Forensics" (GSD) | 2603.09242 | Chiếu bỏ một không gian con của đặc trưng; gần nhất với phương pháp |
| Ameta và cộng sự, "DRIFT" | 2606.06918 | Học bất biến với nén từ ảnh thật |
| Huang và cộng sự, "Rethinking Cross-Generator Image Forgery Detection through DINOv3" | 2511.22471 | DINOv3 đóng băng tổng quát tốt |
| Zhou và cộng sự, "Simplicity Prevails" | 2602.01738 | DINOv3 cộng bộ phân loại tuyến tính trên GenImage gốc |
| Cozzolino, Poggi, Verdoliva, "Understanding Why Foundation Models Work for Diffusion-Generated Image Detection" | 2608.12155 | Lý giải độ bền với mã hóa; huấn luyện trên dữ liệu đã khử thiên lệch |
| Choi và cộng sự, "Anchor-Regularized Adaptation" (ARA) | 2608.15196 | Lớp giữa; tinh chỉnh trên ViT-B làm kém đi |
| Pagon và cộng sự, "What Do Deepfake Benchmarks Measure?" | 2606.26384 | Kiểm toán benchmark bằng bộ phân loại tuyến tính, phân tích theo lớp |
| Delibasoglu, "Cross-Domain Generalization Limits of Vision Foundation Models in Facial Deepfake Detection" | 2605.24965 | Giới hạn với ảnh mặt chỉnh sửa và độ phân giải thấp |
| AI-Face (Purdue M2) | kho `Purdue-M2/AI-Face-FairnessBench` | Bộ dữ liệu chính |
| Solomonoff, Campbell, Boardman, "Advances in Channel Compensation for SVM Speaker Recognition" (ICASSP 2005) | — | Nuisance Attribute Projection: chiếu bỏ hướng biến thiên do kênh, cùng cấu trúc với phương pháp |
| Ravfogel và cộng sự, "Null It Out: Guarding Protected Attributes by Iterative Nullspace Projection" (ACL 2020) | 2004.07667 | Xóa thuộc tính khỏi biểu diễn bằng phép chiếu lặp (INLP) |
| Belrose và cộng sự, "LEACE: Perfect Linear Concept Erasure in Closed Form" (NeurIPS 2023) | 2306.03819 | Xóa khái niệm tuyến tính dạng đóng |
| Nadeau, Bengio, "Inference for the Generalization Error" (Machine Learning, 2003) | — | Vì sao kiểm định trên các lượt cross-validation cho p lạc quan |

Bốn dòng cuối được thêm ngày 02/12 và chưa ai trong nhóm đọc. Tên, nơi đăng và mã arXiv cần xác minh trước khi trích dẫn.

---

## 19. Nhật ký thay đổi

### 19.1. So với bản 01/12

| Nội dung | Bản 01/12 | Bản 02/12 | Lý do |
|---|---|---|---|
| Định vị bài | Đề xuất phương pháp; phần lối tắt là động cơ | Quy trình đánh giá làm xương sống, phương pháp là phần thứ hai (chờ chốt) | Phần đánh giá gần như chắc ra kết quả; phần phương pháp chỉ có 6 nhóm để kiểm định |
| Dùng val để phát triển | Val của mọi lượt | Chỉ lượt phát triển (lượt 5); các lượt khác chọn tự động | Val của lượt k là test của lượt k+1 |
| Chọn cấu hình | Chưa rõ chọn chung hay riêng | Riêng từng lượt | Chọn chung là rò rỉ test |
| Khóa thiết kế | Một lần | Hai bước: 02/12 và trưa 04/12 | Tách phần khóa được ngay khỏi phần còn phát triển |
| Tập FFHQ | Đối chứng 1.000 ảnh, probe 3.000 ảnh | Thêm tập phát triển 300 ảnh | Kiểm định ảnh thật không dùng test, nên cần tập riêng để thử |
| Đại lượng kiểm định ảnh thật | Độ dịch xác suất, ngưỡng ±0,05 | Tỷ lệ từ chối ảnh thật (BPCER) ở ngưỡng đã chốt, ±5 điểm phần trăm | Xác suất có thang khác nhau giữa các lượt và bị chặn ở 0 |
| Đối chứng ảnh thật | Bản gốc và bản lưu kiểu ảnh thật | Thêm bản chỉ resize và 6 bản kiểu file ảnh giả | Tách nén khỏi kích thước; đo được lối tắt kích thước |
| Probe chọn (s, q) | AUROC gộp, lớp B theo 14 generator | AUROC từng kiểu trong 6 kiểu file, lấy mức cao nhất | AUROC gộp có thể đạt dù một kiểu tách được hoàn toàn |
| Đối thủ của phương pháp | DINOv3 + tăng cường (CLS lớp cuối) | Nhiều lớp + tăng cường, không xóa hướng | Cô lập đúng phần đóng góp của phép chiếu |
| Nhánh Forensic | Bỏ | Giữ thành detector "Phổ Fourier" (đối chứng dương, khám phá) | Nhiệt kế đo lối tắt, nối mạch với v1, gần như không tốn gì |
| Gộp patch | Chỉ trung bình | Tính thêm gộp lớn nhất, dùng trong ablation | Gộp trung bình pha loãng tín hiệu của ảnh chỉ sửa một vùng |
| Dòng độ nhạy | Bỏ STARGAN và SD Inpainting | Bỏ nhóm 6 và SD Inpainting (xem thêm mục 19.2) | Nhóm 6 là val của lượt phát triển |
| Bài liên quan | — | Thêm Nuisance Attribute Projection, INLP, LEACE, Nadeau và Bengio | Định vị tính mới của phép chiếu; giới hạn của kiểm định trên cross-validation |

### 19.2. Sau lượt nhận xét thứ ba (chiều 02/12)

Các thay đổi dưới đây so với bản sáng 02/12 (sau hai lượt nhận xét đầu). Những con số mới về dữ liệu (ảnh trùng v1, khóa người, ArtiFact theo nguồn) đều đã được tính lại từ manifest và file kết quả trong repo.

| Nội dung | Trước | Sau | Lý do |
|---|---|---|---|
| Ba lựa chọn về trích đặc trưng | Chờ chốt | Giữ phổ Fourier và gộp lớn nhất; giữ CLIP-L ở dạng detector cơ bản; thêm chuỗi xử lý chưa gặp thứ hai | Mục 17 |
| Gộp patch trong ablation | Trung bình và trung bình nối lớn nhất | Thêm gộp top-k theo từng chiều, k = 10; giữ nguyên cấu hình đã chọn, chỉ đổi cách gộp | Gộp lớn nhất dễ bị một ô chi phối; top-k nằm giữa trung bình và lớn nhất |
| Dung lượng đặc trưng | Khoảng 12 GB | Khoảng 16 GB, tách đầu ra thành nhiều kernel | Thêm gộp top-k ở ba lớp |
| Ngưỡng | "BPCER 5% trên ảnh thật val" | Thêm: ở điều kiện gốc, sau tiền xử lý của từng detector, phân vị 95%, giữ nguyên cho mọi điều kiện | Định nghĩa đủ để script chạy được mà không phải chọn sau |
| `PREREGISTRATION.md` | Bản nháp năm phép so sánh theo PROPOSAL, chưa khóa | Viết lại theo tài liệu này, chờ nhóm duyệt và khóa bước một | Mục 11 |
| Xử lý chưa gặp | Một chuỗi (WebP), chuỗi thứ hai "nếu kịp" | Hai chuỗi (WebP; Lanczos 192 và JPEG 2000), đại lượng chính là trung bình, từng chuỗi báo riêng | Chuỗi WebP chọn tay và gần tập biến thể |
| Kiểm tra file sau xử lý | Không có | Chạy lại bộ phân loại metadata trên file đầu ra của từng điều kiện, sau khóa bước hai | Dung lượng file có thể vẫn lộ nhãn sau xử lý |
| Tìm hướng xử lý | PCA trên hiệu đặc trưng | SVD không trừ trung bình, chuẩn hóa trước khi lấy hiệu | PCA có thể bỏ mất hướng dịch chung |
| Kiểm tra cơ chế của phép chiếu | Probe và đối chứng ảnh thật, so với DINOv3 cơ bản | Thêm đối chứng hướng ngẫu nhiên, cặp cố định chỉ đổi k, độ dịch trên cặp giữ lại; so với nhiều lớp + tăng cường | Cô lập đúng phép chiếu |
| Chọn cấu hình | Chưa có quy tắc hòa | Hòa thì chọn cấu hình đơn giản hơn | Script tự động cần quy tắc hòa |
| Probe theo kiểu file | Một probe chung, báo AUROC theo kiểu; ngưỡng trên AUROC | Một probe cho mỗi kiểu; ngưỡng trên độ tách max(AUROC, 1 − AUROC) | Hướng chung có thể bỏ sót hướng riêng của từng kiểu; AUROC thấp xa 0,5 cũng là tách được |
| Probe sau xử lý chưa gặp | Chỉ so kiểu lưu ảnh thật với WebP | Thêm probe so hai lịch sử xử lý sau khi cùng đi qua mỗi chuỗi chưa gặp | Đo đúng phần lịch sử còn sót sau điều kiện chính |
| Đối chứng ảnh thật | Đại lượng chính và các phiên bản như mục 19.1 | Hai phép so phụ định trước (chỉ resize, chỉ nén); bootstrap ghép cặp dùng chung chỉ số; ghi trước trường hợp BPCER gốc dưới 5% | Đọc đúng phần do kích thước và phần do nén |
| Đối chứng dương | Fourier chỉ "chạy kèm để so" | Fourier là đối chứng dương, có tiêu chí đạt | Biết phép thử đủ nhạy, để kết quả "không đáng kể" ở DINOv3 có giá trị |
| Ảnh đã dùng ở v1 | Chỉ tính STARGAN và SD Inpainting | 4.451 ảnh trùng pilot v1 được liệt kê; dòng độ nhạy bỏ thêm 2.628 ảnh còn lại | Có 391 ảnh thật từng ở test v1 rải khắp sáu nhóm, 647 ảnh AttGAN từng ở val v1 |
| Khoảng tin cậy | Bootstrap theo ảnh | Bootstrap theo khóa người cho ảnh thật và hai nguồn Stable Diffusion; dùng chung chỉ số khi so | Một người có tới 74 ảnh |
| Kiểm định đổi dấu | Gọi là kiểm định chính xác | Kết quả chính là 6 hiệu số và số nhóm cùng chiều; p là xấp xỉ | Sáu lượt dùng chung dữ liệu train |
| Bước 4 | "Điểm bị thổi phồng bao nhiêu", "phần DINOv3 thật sự đóng góp" | Chênh lệch chỉ là mô tả, không quy thành hai đại lượng đó | Chênh lệch gộp nhiều phần, không tách riêng được lối tắt |
| ArtiFact | "Thật sự không lộ" | Chỉ không lộ ở định dạng và kích thước | Toàn bộ metadata vẫn cho 0,34–0,73 tùy nguồn |
| Ngụy trang | "Cận dưới" | Kết quả của một phép ngụy trang cụ thể; cận dưới chỉ cho kẻ tấn công biết kiểu lưu của ảnh thật | Tránh nói quá |
| Tính toán | Khoảng 820.000 lượt ảnh, khoảng 650 lần fit | Khoảng 880.000 lượt ảnh cho ViT-B, khoảng 245.000 cho CLIP-L, khoảng 860 lần fit; chạy thử 1–2% từ đầu đến cuối trước | Thêm chuỗi thứ hai, CLIP-L, các đối chứng; trước đây sót 162 fit của đối thủ chính |
| Phương án khi thiếu giờ | Bỏ CLIP-L và chuỗi thứ hai | Cắt CLIP-L đầu tiên; giữ chuỗi thứ hai | Chuỗi thứ hai nằm trong đại lượng chính |

### 19.3. So với PROPOSAL và bản nháp hiện tại của `PREREGISTRATION.md`

| Nội dung | PROPOSAL | Tài liệu này | Lý do |
|---|---|---|---|
| Hướng bài | Đo lường an ninh: lối tắt metadata và né tránh rẻ tiền | Quy trình đánh giá, kèm một cách sửa tuyến tính có kiểm định | Trả lời trực tiếp câu hỏi "detector có dùng lối tắt không" |
| Mô hình | Ba nhánh, mỗi nhánh một MLP, 7 tổ hợp | Bộ phân loại tuyến tính trên đặc trưng đóng băng. Global và Local gộp vào đặc trưng nhiều lớp; Forensic thành detector riêng | Kết quả tất định, giống các bài DINOv3 gần đây; bỏ bảng 7 tổ hợp |
| Gỡ lối tắt | Hai cách: chuẩn hóa và cân bằng định dạng | Cân bằng định dạng chỉ còn cho kiểm toán; thay bằng đối chứng ảnh thật FFHQ và điều kiện xử lý chưa gặp | Kiểm toán cho thấy cân bằng định dạng không gỡ được lối tắt kích thước |
| Câu hỏi "mô hình có dùng lối tắt không" | Gián tiếp: so phần Forensic đóng góp trước và sau chuẩn hóa | Trực tiếp: đổi cách lưu ảnh thật, xem detector có đổi ý không | Cách gián tiếp lẫn với việc chuẩn hóa làm mất thông tin |
| Điều kiện cho kết quả chính | Dữ liệu đã chuẩn hóa | Xử lý chưa gặp | Detector có tăng cường đã được luyện đúng phép chuẩn hóa |
| Đơn vị thống kê | Generator, bootstrap theo generator | 6 nhóm: báo 6 hiệu số, kèm kiểm định đổi dấu (p xấp xỉ) | Generator cùng nhóm chung ảnh thật và chung detector |
| Phép so sánh chính | Năm phép, hiệu chỉnh Holm | Ba kiểm định, mỗi kiểm định một câu hỏi, chỉ đổi một thứ | Gọn cho 8 trang; tránh so sánh đổi hai thứ cùng lúc |
| Né tránh | 10 biến đổi, ba kiểu kẻ tấn công, bốn mức phòng thủ, điều kiện ArcFace | Ngụy trang kiểu ảnh thật; ArcFace kiểm tra trên một mẫu | Không vừa 8 trang. Đây là thiệt hại thật cho phần an ninh |
| Detector công khai | Một phần của kết quả chính | Chỉ để tham khảo | Học trên dữ liệu khác, không so được |
