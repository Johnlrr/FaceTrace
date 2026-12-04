# Proposal FaceTrace v2 — bản sửa đổi ngày 29/11/2026 (bài ngắn 8 trang)

> **Lưu ý (04/12/2026): file này chỉ còn giá trị lịch sử.** Ngày 02/12 nhóm thay proposal này bằng thiết kế năm bước, và ngày 04/12 đổi tiếp sang câu hỏi "khuôn mặt hay cái file?". Thiết kế hiện tại ở `EXPERIMENTAL_DESIGN.md`, phần đã khóa ở `PREREGISTRATION.md`, phân công ở `PLAN.md`. Không dùng các phép so sánh, detector hay lịch trong file này.

**Tên bài dự kiến (tiếng Anh):** *Saved as JPEG, Passed as Real: Metadata Shortcuts and Cheap Laundering Evasion in AI-Generated Face Detection*

**Thông tin chung**

* **Nguồn của bản sửa đổi:** sửa từ `facetrace_review_proposal.md` sau khi đối chiếu với repo FaceTrace, kết quả trong notebook kiểm toán dữ liệu (`notebooks/09_aiface_dataset_audit.ipynb`), nhận xét của mentor ngày 26/11, trang CFP của WISTP 2027, và các trang công bố của AI-Face, DeepFakeFace, ArtiFact.
* **Hội nghị:** WISTP 2027, tổ chức tại Djerba (Tunisia) ngày 19–21/03/2027, hình thức hybrid. Kỷ yếu Springer LNCS, phản biện ẩn danh hai chiều, nộp bài qua EDAS.
* **Hạn nộp:** 23:59 ngày 09/12/2026 theo giờ AoE, tức 18:59 ngày 10/12 giờ Việt Nam. Thông báo kết quả ngày 09/02/2027.
* **Loại bài: bài ngắn (short paper / work in progress).**
  - Tối đa 8 trang theo định dạng LNCS, không tính tài liệu tham khảo.
  - Phụ lục được phép nhưng reviewer không bắt buộc đọc. CFP không nói rõ phụ lục có tính vào 8 trang hay không, nên **mọi nội dung cần để chấm điểm phải nằm trong 8 trang**.
  - Trình bày 12 phút. Phải có một tác giả đăng ký và trình bày (trực tiếp hoặc online), nếu không bài bị rút khỏi kỷ yếu.
* **Máy chạy:** Kaggle RTX Pro 6000 (95 GB), dùng qua `tools/kaggle` theo `AGENTS.md`. Mỗi lần chạy ghi lại đúng tên GPU, driver, CUDA và PyTorch.

---

## Tóm tắt nhanh

* **Vấn đề:** Trong tập 32.000 ảnh của báo cáo v1, ảnh thật đều là JPG còn ảnh AI ở tập test đều là PNG. Mẫu kiểm toán còn cho thấy mỗi nguồn ảnh có một kích thước riêng. Vì vậy chỉ cần nhìn định dạng và kích thước file là đoán được nhãn.
* **Hướng bài:** **đo lường an ninh**. Bài cho thấy benchmark giải được bằng metadata, đo xem mô hình thật sự học được gì sau khi gỡ lối tắt, và đo xem kẻ tấn công né detector dễ đến mức nào chỉ bằng thao tác rẻ tiền như lưu lại thành JPEG.
* **Thay đổi lớn nhất so với bản trước: đánh giá ở cấp generator chứ không ở cấp ảnh.**
  - Bài muốn kết luận về generator chưa gặp, nên đơn vị đo phải là generator.
  - Ở v1, khoảng tin cậy theo ảnh chỉ rộng khoảng ±0.004 AUROC. Trong khi đó cùng nhánh Local nhưng đổi generator test thì AUROC chênh nhau 0.071.
  - Vì vậy bài dùng **mọi generator có thể lấy được trong AI-Face**, mỗi generator lần lượt làm test, và tính khoảng tin cậy theo generator.
  - Thêm ảnh từ các generator cũ gần như không làm kết luận chắc hơn.
* **Dữ liệu dùng thêm:**
  - toàn bộ generator của AI-Face (tối đa 18 nhóm);
  - ảnh thật FFHQ có sẵn trong AI-Face, để tạo một thiết kế cân bằng định dạng;
  - kiểm toán metadata trên DeepFakeFace và ArtiFact.
* **Thiết kế chịu được mọi kết quả:**
  - Phần kiểm toán metadata là xương sống của bài và gần như chắc chắn ra kết quả.
  - Mọi phần mở rộng đều có phương án dự phòng (mục 5).
  - Câu chuyện của bài được viết sẵn cho từng khả năng kết quả (mục 6).
* **Mốc thời gian:**
  - Khóa thiết kế lúc 21:00 ngày 01/12. Dataset nào chưa sẵn sàng lúc đó thì bỏ.
  - Chạy xong phần bắt buộc ngày 03/12.
  - Dừng thí nghiệm lúc 23:59 ngày 04/12.
  - Gửi bản nháp cho mentor tối 06/12.
  - Nộp trước 12:00 trưa ngày 09/12.

---

## 1. Vấn đề của báo cáo v1

### 1.1. Định dạng và kích thước file tiết lộ nhãn

Cột định dạng khớp với bảng thống kê nhóm đã gửi mentor. Cột kích thước mới chỉ thấy trên **một ảnh mẫu cho mỗi nguồn**, nên cần đo lại trên đủ dữ liệu.

| Nguồn ảnh | Thuộc tập (v1) | Lớp | Định dạng | Kích thước (mẫu) | Khi đưa về 224×224 |
|---|---|---|---|---|---|
| imdb_wiki | cả ba tập | Thật | JPG | 244×244 | thu nhỏ một chút |
| StableDiffusion1.5 (dựng từ ảnh wiki) | train | AI | PNG | 244×244 | thu nhỏ một chút |
| stylegan3 | train | AI | PNG | 244×244 | thu nhỏ một chút |
| latent_diffusion | train | AI | PNG | 256×256 | thu nhỏ |
| taming_transformer_VQGAN | train | AI | JPG | 200×200 | **phóng to** |
| AttGAN | val | AI | PNG | 256×256 | thu nhỏ |
| Palette (từ CelebA-HQ) | val | AI | JPG | 200×200 | **phóng to** |
| STARGAN | test | AI | PNG | 256×256 | thu nhỏ |
| StableDiffusion_Inpainting (dựng từ ảnh wiki) | test | AI | PNG | 244×244 | thu nhỏ một chút |

Nếu mỗi nguồn thật sự chỉ có một định dạng và một kích thước, các quy tắc đơn giản sau sẽ đạt Balanced Accuracy như bảng dưới:

| Quy tắc | Train | Val | Test |
|---|---|---|---|
| "File PNG là ảnh AI" | 0.875 | 0.750 | **1.000** |
| "Kích thước khác 244×244 là ảnh AI" | 0.750 | **1.000** | 0.750 |
| "File PNG, hoặc kích thước khác 244×244, là ảnh AI" (cây quyết định hai tầng, chỉ học từ train) | **1.000** | **1.000** | **1.000** |
| "File PNG là ảnh AI", áp lên toàn kho AI-Face 1,6 triệu ảnh | | | 0.511 |

Bản proposal trước cho rằng ảnh STARGAN nhỏ hơn 224 nên bị phóng to. Ảnh mẫu cho thấy STARGAN có kích thước 256×256, nên nhận định này sai. Vấn đề thật là **mỗi nguồn được resize theo một tỷ lệ riêng**, và dấu vết của phép resize có thể làm lộ nguồn ảnh.

### 1.2. Nghịch lý dung lượng file

Khi chỉ dùng dung lượng file, logistic regression đạt Balanced Accuracy 0.748 trên val nhưng AUROC chỉ 0.538. Cách giải thích:

* Ở train, ảnh AI phần lớn là PNG, nặng hơn ảnh thật dạng JPG. Mô hình học quy tắc "file nặng thì là ảnh AI".
* Ở val, AttGAN là PNG nên bị bắt gần hết. Palette là JPG nhỏ hơn ảnh thật nên bị bỏ sót gần hết.
* Do đó Balanced Accuracy ≈ (0.5 + 0.995)/2 ≈ 0.748, còn AUROC xấp xỉ trung bình giữa AttGAN (gần 1.0) và Palette (rất thấp).

**Dự đoán kiểm chứng được:** tính riêng theo generator thì AUROC của AttGAN gần 1.0 và của Palette khoảng 0.08. Đây là ví dụ cụ thể cho việc AUROC gộp che giấu lối tắt.

### 1.3. Nhánh Forensic có thể đang học lịch sử nén và resize

Đây là giả thuyết, dựa trên các dấu hiệu từ v1:
* AUROC của Forensic giảm từ 0.970 xuống **0.460** sau khi nén JPEG chất lượng 70, tức thấp hơn đoán ngẫu nhiên. Sau resize còn 0.702, sau làm mờ còn 0.682.
* Forensic đạt 0.977 trên STARGAN (kích thước khác ảnh thật) nhưng 0.963 trên SD Inpainting (cùng kích thước với ảnh thật).

### 1.4. Số liệu thống kê đang đo sai đơn vị

* Khoảng tin cậy bootstrap của v1 lấy mẫu lại theo ảnh, nên chỉ rộng khoảng ±0.004 AUROC.
* Chênh lệch giữa hai generator test của cùng một nhánh lên tới 0.071 (Local: 0.921 trên STARGAN, 0.993 trên SD Inpainting), lớn gấp khoảng 18 lần.
* Với chỉ 2 generator test, không thể nói gì chắc chắn về "generator chưa gặp", dù số ảnh lớn đến đâu.

### 1.5. Các thiếu sót khác

* **Trùng danh tính:**
  - Kiểm tra theo tên file đã thấy 1.383, 1.384 và 1.027 dấu hiệu trùng giữa các cặp tập.
  - Còn có khả năng trùng giữa ảnh thật và ảnh AI. StableDiffusion1.5 và SD Inpainting được dựng từ ảnh wiki; AttGAN, STARGAN và Palette chỉnh sửa ảnh CelebA, vốn là ảnh người nổi tiếng.
* **Thiết kế dữ liệu hẹp:** ảnh thật chỉ từ một nguồn; chỉ một cách chia tập.
* **Thiếu sót thực nghiệm:** thiếu cấu hình Global + Forensic; các seed chạy trên ba môi trường khác nhau; kết quả test seed 42 đã bị xem trong giai đoạn phát triển.
* **Trình bày:** 9 mục tài liệu tham khảo; số liệu 6 chữ số thập phân; Hình 2 có hai đường trùng màu.

---

## 2. Dữ liệu sẵn có và dữ liệu dùng thêm

### 2.1. AI-Face còn nhiều dữ liệu chưa dùng

Các số dưới đây lấy từ kết quả kiểm toán annotation trong repo và từ bài báo AI-Face.

* **Generator:** AI-Face có 18 nhóm generator, gồm 10 GAN và 8 diffusion. Nhóm công cụ thương mại tách được thành DALL-E 2, IF và Midjourney. Pilot mới dùng 8. Các GAN chưa dùng gồm ProGAN, StyleGAN, StyleGAN2, MSGGAN, MDDGAN và STGAN.
* **Ảnh thật:** nhóm ảnh thật có 308.955 ảnh.
  - 238.955 ảnh là imdb_wiki, khớp đúng với số ảnh thật dạng JPG của toàn kho.
  - 70.000 ảnh còn lại, đúng bằng kích thước của FFHQ (bài báo AI-Face liệt kê FFHQ là nguồn ảnh thật). Kiểm tra chéo: 70.000 cộng 91.930 frame thật từ video deepfake ra đúng 161.930 ảnh thật dạng PNG.
  - Kết luận: 70.000 ảnh này gần như chắc chắn là **FFHQ dạng PNG**.
* **Bỏ qua phần video deepfake** (hoán đổi mặt trong video). Đây là bài toán khác.

### 2.2. Dataset bên ngoài

| Dataset | Cách lấy | Đặc điểm | Vai trò trong bài |
|---|---|---|---|
| **DeepFakeFace** | Hugging Face, tải ngay | 30.000 ảnh thật từ IMDB-WIKI; 30.000 ảnh cho mỗi generator SD1.5, SD Inpainting, InsightFace; ảnh 512×512 | Kiểm toán metadata. Tập test chéo với InsightFace, sau khi loại trùng |
| **ArtiFact** | Kaggle, tải ngay | Mọi ảnh cắt về 200×200 và nén JPEG chất lượng ngẫu nhiên, tức định dạng và kích thước đã được kiểm soát sẵn | **Đối chứng âm** cho kiểm toán: các quy tắc metadata phải thất bại ở đây |
| DiFF | Ảnh thật phải gửi form xin quyền | Hơn 500.000 ảnh diffusion | Không dùng, ghi vào phần giới hạn |
| DF40 | GitHub, dung lượng lớn | Chủ yếu hoán đổi mặt trong video | Không dùng |

**Bẫy cần tránh: các dataset khuôn mặt dùng lại dữ liệu của nhau.**
- Hai thư mục SD của AI-Face mang tên `wiki_processed`, nên có thể được dựng từ chính ảnh của DeepFakeFace.
- VQGAN và Palette trong AI-Face là JPG 200×200, đúng kiểu xử lý của ArtiFact.

Cả hai điều trên chưa được xác nhận. Vì vậy phải loại trùng giữa các dataset bằng mã băm và perceptual hash trước khi dùng làm tập test.

Nếu xác nhận được, đây lại là một phát hiện có giá trị. Cùng một ảnh, khi đi qua khâu gộp dataset, đã đổi định dạng và kích thước. Điều đó cho thấy lối tắt sinh ra từ cách xây dựng benchmark, chứ không từ bản thân generator.

---

## 3. Hướng đi của bài

### 3.1. Luận điểm chính

> Generator-held-out benchmarks for AI-generated faces can be solved from file metadata alone, because aggregation and sampling tie file format and size to the label. Evaluated across all available generators with two independent de-confounding routes, we measure what global, patch and spectral features genuinely detect — and show that re-saving a synthetic face as JPEG, or other identity-preserving laundering costing nothing, evades both our detectors and published ones.

### 3.2. Làm sao để một bài 8 trang được accept hoặc strong accept

1. **Một thông điệp, nói thật rõ:** benchmark giải được bằng metadata, và chính lối tắt đó trở thành cách né detector.
2. **Phát hiện chính gần như chắc chắn có.** Phần kiểm toán metadata chỉ đọc file. Kết quả của nó không phụ thuộc vào việc mô hình tốt hay xấu.
3. **Kết luận đặt trên đúng đơn vị.** Đánh giá trên mọi generator lấy được, với khoảng tin cậy theo generator. Đây là câu trả lời mạnh nhất cho lời chê "ít dữ liệu".
4. **Hai cách gỡ lối tắt độc lập với nhau:**
   - xử lý lại ảnh (chuẩn hóa);
   - cân bằng ngay từ thiết kế (trộn ảnh thật JPG và PNG).
   
   Nếu hai cách cho cùng kết luận, reviewer khó bác bỏ.
5. **Phát hiện vượt khỏi phạm vi FaceTrace:**
   - Kiểm toán phủ 3 dataset, có cả đối chứng âm.
   - Đòn ngụy trang định dạng được thử trên cả detector đã công bố.
6. **Mô hình đe dọa đúng chuẩn bảo mật và kỷ luật thực nghiệm:**
   - Kẻ tấn công biết thiết kế hệ thống.
   - Một lần né chỉ được tính khi khuôn mặt vẫn dùng được.
   - Thiết kế được khóa trước khi chạy.
   - Chỉ có năm phép so sánh chính được kiểm định.

### 3.3. Khớp với chủ đề của hội nghị

CFP của WISTP 2027 có các chủ đề:
- "Generative AI Risks (Deepfakes, Synthetic Identity, …)"
- "Adversarial Machine Learning (Evasion, …)"
- "Generative Presentation Attacks and Deepfake Spoofing of Biometric Systems"

### 3.4. Mô hình đe dọa

* **Mục tiêu của kẻ tấn công:** khiến một khuôn mặt do AI tạo hoặc chỉnh sửa được chấp nhận là ảnh thật tại ngưỡng mà hệ thống đã chốt, trong khi khuôn mặt vẫn dùng được. "Dùng được" nghĩa là mô hình nhận diện khuôn mặt ArcFace vẫn nhận ra cùng một người.
* **Kẻ tấn công biết gì:** biết kiến trúc, đặc trưng, cách huấn luyện và cách phòng thủ (nguyên lý Kerckhoffs). Không có trọng số mô hình, không được gửi ảnh để thử, nhưng có thể tự huấn luyện một mô hình thay thế.
* **Kẻ tấn công làm được gì:** chỉ thao tác rẻ tiền: lưu lại ở định dạng khác, nén JPEG, resize, làm mờ, cắt ảnh, đăng qua mạng xã hội. Tấn công dựa trên gradient nằm ngoài phạm vi.
* **Hệ thống phòng thủ:** DINOv3 ViT-B/16 đóng băng cộng các bộ phân loại nhẹ. Ngưỡng chốt trên tập val sao cho chỉ 5% (hoặc 1%) ảnh thật bị báo nhầm.
* **Phạm vi:** ảnh khuôn mặt được đưa vào hệ thống dưới dạng file số. eKYC chỉ là động lực, không phải một đánh giá trên hệ thống eKYC thật.

### 3.5. Những điều bài không nhận là đóng góp

* Phát hiện thiên lệch JPEG/PNG trong dataset ảnh AI (đã có Grommelt và cộng sự 2024).
* Phép lấy trung bình xác suất giữa các nhánh.
* Độ bền trước tấn công dựa trên gradient.
* Đánh giá công bằng theo nhóm nhân khẩu học.
* Fine-tuning, LoRA hoặc bộ trộn thích ứng.

---

## 4. Câu hỏi nghiên cứu và ba đóng góp

**Câu hỏi về lối tắt metadata.**
- *Câu hỏi:* Bao nhiêu phần kết quả trên generator chưa gặp có thể giải thích bằng metadata của file? Lối tắt sinh ra từ đâu: từ generator, từ khâu gộp dataset, hay từ cách lấy mẫu?
- *Đóng góp:*
  - kiểm toán metadata trên AI-Face (theo từng nguồn, kèm thống kê toàn kho từ annotation), DeepFakeFace và ArtiFact (đối chứng âm);
  - thí nghiệm "cùng kho ảnh, hai cách lấy mẫu";
  - bốn baseline chỉ dùng metadata, bắt buộc báo cáo;
  - checklist kiểm toán.

**Câu hỏi về năng lực thật của mô hình.**
- *Câu hỏi:* Sau khi gỡ lối tắt bằng hai cách độc lập, ba nhánh Global, Local, Forensic và các tổ hợp còn lại bao nhiêu năng lực? Kết quả thay đổi thế nào giữa các generator?
- *Đóng góp:* đánh giá có kiểm soát trên mọi generator lấy được, với khoảng tin cậy theo generator.

**Câu hỏi về né tránh và phòng thủ.**
- *Câu hỏi:* Thao tác rẻ tiền mà vẫn giữ danh tính, kể cả chỉ lưu lại thành JPEG, né được detector đến mức nào, kể cả detector đã công bố? Quy trình "gỡ lối tắt, tăng cường khi huấn luyện, chốt lại ngưỡng" giảm được bao nhiêu?
- *Đóng góp:* đo tỷ lệ né tránh theo chuẩn bảo mật trên detector của nhóm và hai detector công khai.

---

## 5. Giả định, cấp độ phạm vi và phương án dự phòng

Hiện chưa ai kiểm tra được nội dung archive. Vì vậy proposal chốt sẵn các giả định dưới đây, cùng việc phải làm nếu giả định sai.

**Nguồn dữ liệu:**
- Toàn bộ AI-Face (annotation và archive ảnh) được **tải thẳng từ link chính thức trong README của repo AI-Face về máy RTX 6000**, không phụ thuộc vào máy cá nhân nào.
- Sau khi tải xong, so mã băm của 32.000 ảnh pilot với manifest cũ để chắc là cùng dữ liệu.
- Tiếp theo, chạy lệnh kiểm kê ở Phụ lục B (khoảng 5 phút).

| Giả định | Khả năng đúng | Nếu sai thì |
|---|---|---|
| Link chính thức của AI-Face còn hoạt động và tải kịp các generator chưa dùng | Khá cao: v1 đã tải được từ cùng nguồn; ảnh khuôn mặt nhỏ nên dung lượng mỗi generator không lớn | Tải theo thứ tự ưu tiên: annotation, các generator chưa dùng, rồi ảnh thật FFHQ. Nếu đến 21:00 ngày 01/12 vẫn chưa đủ, dùng 8 generator trong gói Kaggle, mỗi generator lần lượt làm test |
| Ảnh FFHQ của AI-Face tải được | Trung bình: nằm trong archive ảnh thật riêng | Bỏ thiết kế cân bằng định dạng. Gỡ lối tắt chỉ bằng cách chuẩn hóa, và dựa vào ArtiFact làm đối chứng âm |
| Mỗi nguồn trong AI-Face có một định dạng và một kích thước | Cao về định dạng, trung bình về kích thước | Viết phát hiện chính theo số đo thực tế; lối tắt định dạng vẫn đứng |
| 32.000 ảnh pilot tải lại khớp với manifest cũ | Cao, vì v1 đã tính SHA-256 trên file gốc | Ghi rõ khác biệt; dùng bản tải lại làm chuẩn cho mọi thí nghiệm mới |
| DeepFakeFace và ArtiFact tải được trong một ngày | Cao, vì cả hai đều tải công khai | Bỏ dataset nào chưa xong lúc 21:00 ngày 01/12 |

Từ đó có **ba cấp độ phạm vi**. Cấp nào cũng đủ cho một bài 8 trang:

| Cấp độ | Nội dung | Điểm mạnh khi viết bài |
|---|---|---|
| **Đầy đủ** | Khoảng 18 generator; ảnh thật imdb_wiki và FFHQ; kiểm toán 3 dataset; test chéo trên DeepFakeFace | Trả lời gần hết lời chê "ít dữ liệu"; có hai cách gỡ lối tắt |
| **Trung bình** | Khoảng 18 generator hoặc 8 generator; chỉ ảnh thật imdb_wiki; kiểm toán 3 dataset | Vẫn có kết luận ở cấp generator và kiểm toán nhiều dataset |
| **Tối thiểu** | 8 generator, mỗi generator lần lượt làm test; chỉ AI-Face | 8 điểm dữ liệu ở cấp generator thay vì 2; kiểm toán vẫn đứng |

---

## 6. Kế hoạch thí nghiệm

### 6.1. Kiểm toán metadata (chỉ cần CPU, làm trước tiên)

1. **Đọc metadata cho mọi ảnh dùng trong bài:**
   - định dạng thật, xác định bằng mấy byte đầu của file;
   - kích thước;
   - bảng lượng tử JPEG, để ước lượng chất lượng nén;
   - dung lượng file và số byte trên mỗi pixel;
   - có EXIF hay không;
   - các đoạn text trong file PNG.
2. **Thống kê toàn kho AI-Face từ annotation:** đếm định dạng theo nguồn cho cả 1,6 triệu ảnh. Chỉ cần đọc file CSV.
3. **Kiểm toán DeepFakeFace và ArtiFact:** đọc metadata trên toàn bộ hoặc trên một mẫu vài nghìn ảnh mỗi nguồn.
4. **Bốn baseline chỉ dùng metadata.** Mỗi baseline học trên train, báo cáo AUROC và Balanced Accuracy theo từng generator:
   - quy tắc theo đuôi file;
   - logistic regression trên dung lượng file;
   - cây quyết định hai tầng trên kích thước;
   - cây quyết định ba tầng trên toàn bộ metadata.
5. **Cùng kho ảnh, hai cách lấy mẫu** (nếu có FFHQ): chạy bốn baseline trên thiết kế chỉ dùng imdb_wiki và trên thiết kế cân bằng định dạng. Kỳ vọng: gần 1.0 ở thiết kế thứ nhất, gần 0.5 ở thiết kế thứ hai.
6. **Kiểm chứng nghịch lý dung lượng file** theo dự đoán ở mục 1.2.
7. **Loại trùng giữa các dataset** bằng mã băm và perceptual hash. Nếu tìm thấy ảnh trùng giữa AI-Face và DeepFakeFace hoặc ArtiFact, so sánh metadata của cùng một ảnh ở hai nơi.

### 6.2. Dữ liệu, danh tính và cách chia theo generator

1. **Lấy mẫu:** khoảng 2.000 ảnh cho mỗi generator. Ảnh thật được lấy đủ để giữ tỷ lệ 1:1 trong mỗi tập.
   - Generator có ít hơn 1.000 ảnh thì gộp với generator cùng loại, hoặc bỏ và ghi rõ trong bài.
   - Ba công cụ thương mại (DALL-E 2, IF, Midjourney) có thể ít ảnh; xử lý theo cùng quy tắc.
2. **Cách chia theo nhóm generator:**
   - Chia các generator thành khoảng 6 nhóm. Mỗi nhóm trộn GAN với diffusion, và trộn file JPG với PNG.
   - Mỗi lượt chạy: 1 nhóm làm test, 1 nhóm làm val, các nhóm còn lại làm train.
   - Như vậy mỗi generator làm test đúng một lần.
   - Cách chia của v1 được giữ làm mốc so sánh.
   - Trong kết quả, các generator nhóm đã từng xem test (STARGAN, SD Inpainting) được báo cáo tách riêng.
3. **Tách danh tính:**
   - Mã nm trong tên file IMDb (hoặc mã số trong tên file wiki) là khóa danh tính chính. Ảnh thật được chia sao cho mỗi người chỉ nằm trong một tập.
   - FFHQ không có nhãn danh tính, nhưng hầu hết là người khác nhau.
   - ArcFace chỉ dùng để kiểm tra lại. Ngưỡng tương đồng hiệu chỉnh từ các cặp ảnh cùng mã nm, sao cho bắt được ít nhất 95% cặp cùng người.
   - Ngưỡng này cũng là **ngưỡng giữ danh tính** trong phần né tránh.
4. **Kiểm tra trùng giữa ảnh thật và ảnh AI,** tập trung vào các nguồn dựng từ ảnh wiki và các nguồn chỉnh sửa từ CelebA.

### 6.3. Hai cách gỡ lối tắt

**Cách thứ nhất: xử lý lại ảnh.** Năm cách chuẩn bị dữ liệu:

| Tên | Đưa mọi ảnh về cùng kích thước | Nén lại JPEG | Dùng để |
|---|---|---|---|
| **Dữ liệu gốc** | không (resize 224 như v1) | không | So sánh với v1 |
| **Chỉ đồng bộ kích thước** | có | không | Loại riêng dấu vết resize |
| **Chỉ nén lại JPEG** | không | có | Loại riêng chênh lệch định dạng |
| **Chuẩn hóa đầy đủ** | có | có | Kết quả chính của cách thứ nhất |
| **Chuẩn hóa + tăng cường** | có | có, thêm biến đổi ngẫu nhiên khi train | Phòng thủ |

* **Đồng bộ kích thước:** mọi ảnh được thu nhỏ (có chống răng cưa) về một kích thước chung nhỏ hơn mọi kích thước gốc, rồi mới phóng đều lên 224.
* **Chọn kích thước và chất lượng nén:**
  - Kích thước thử lần lượt 192, 160 và 128 px; chất lượng nén thử lần lượt 95, 90 và 85.
  - Chọn tổ hợp lớn nhất và cao nhất mà vẫn qua được ba phép thử rò rỉ. Các phép thử chỉ chạy trên ảnh train và val.
* **Ba phép thử rò rỉ:**
  - **Lịch sử nén:** phân biệt ảnh AI được chuẩn hóa thẳng với ảnh AI đã nén JPEG trước khi chuẩn hóa.
  - **Lịch sử resize:** phân biệt ảnh resize thẳng với ảnh đã resize về 200 hoặc 244 px trước.
  - **Dung lượng file:** phân biệt hai lớp chỉ bằng dung lượng của file sau chuẩn hóa.
  - Mỗi phép thử dùng logistic regression trên đặc trưng của từng nhánh. **Báo cáo giá trị AUROC thật**, không chỉ ghi đạt hay không. Mức mong muốn là không quá 0.55.

**Cách thứ hai: cân bằng ngay từ thiết kế** (nếu có FFHQ).
- Ảnh thật lấy một nửa từ imdb_wiki (JPG), một nửa từ FFHQ (PNG).
- Ảnh AI cũng giữ tỷ lệ JPG/PNG giống ảnh thật trong mỗi tập.
- Mô hình được huấn luyện **trên file gốc, không xử lý lại**.

**Vì sao cần cả hai cách:**
- Cách thứ nhất thu nhỏ ảnh, nên mô hình mất bớt thông tin. Nếu kết quả giảm, chưa biết là do lối tắt bị gỡ hay do mất thông tin.
- Cách thứ hai giữ nguyên thông tin, nhưng thay đổi nguồn ảnh thật.
- Hai cách có điểm yếu khác nhau. Nếu cùng cho một kết luận, kết luận đó vững.

**Tăng cường khi huấn luyện:**
- Chỉ dùng nén JPEG chất lượng ngẫu nhiên 50–100 (xác suất 0.5) và làm mờ nhẹ (xác suất 0.25).
- Resize, cắt ảnh và chuỗi mạng xã hội được giữ lại để kiểm tra trên biến đổi chưa từng thấy.

### 6.4. Mô hình và detector đối chứng

* **Ba nhánh:** Global, Local và Forensic, giữ nguyên cách huấn luyện như v1. Đủ 7 tổ hợp, trong đó có **Global + Forensic** còn thiếu ở v1. Trong bài chỉ đưa các tổ hợp cần cho thông điệp chính.
* **Một môi trường CUDA duy nhất,** bật chế độ tất định, ghi lại thông tin môi trường mỗi lần chạy.
* **Hai detector đối chứng,** dùng checkpoint công khai, không huấn luyện lại: CNNDetection (Wang và cộng sự 2020) và UnivFD (Ojha và cộng sự 2023). Ngưỡng của chúng được chốt lại trên tập val của nhóm để có cùng điểm vận hành.

### 6.5. Né tránh và phòng thủ

**Hai kịch bản đánh giá:**
* **Kịch bản tấn công:** chỉ ảnh AI bị biến đổi, ảnh thật giữ nguyên, ngưỡng cố định. Thước đo chính là **tỷ lệ né tránh**, tức tỷ lệ ảnh AI bị nhận là ảnh thật. Trong bài gọi là APCER theo chuẩn ISO/IEC 30107-3.
* **Kịch bản kênh truyền:** mọi ảnh test bị biến đổi, như khi đi qua mạng xã hội. Thước đo là AUROC và tỷ lệ báo động nhầm trên ảnh thật (trong bài gọi là BPCER).

**Danh sách biến đổi (10 mức, rút gọn từ 18):**
- nén JPEG chất lượng 90, 70, 50;
- thu nhỏ rồi phóng lại với tỷ lệ 0.5 và 0.25;
- làm mờ Gaussian với độ mạnh 1.0 và 2.0;
- cắt giữa ảnh, giữ 80%;
- mô phỏng mạng xã hội: thu nhỏ 0.75 rồi nén JPEG chất lượng 80;
- **ngụy trang định dạng:** lưu ảnh AI thành JPEG ở kích thước gốc, với chất lượng giống ảnh thật imdb_wiki.

**Điều kiện giữ danh tính:** một lần né chỉ được tính nếu ArcFace vẫn nhận ảnh sau biến đổi là cùng người với ảnh gốc.

**Ba kiểu kẻ tấn công:**
* **Kẻ tấn công thông thường:** dùng chuỗi mạng xã hội hoặc ngụy trang định dạng, không biết gì về hệ thống.
* **Kẻ tấn công dùng mô hình thay thế:** biết thiết kế; dùng một mô hình huấn luyện ở lượt chia khác làm bản sao; chọn trên bản sao biến đổi né tốt nhất rồi dùng nó với hệ thống thật.
* **Trường hợp xấu nhất:** tỷ lệ né tránh cao nhất trên hệ thống thật trong toàn bộ danh sách. Đây chỉ là cận trên.

**Các detector được đánh giá:**
1. Detector v1 (dữ liệu gốc).
2. Detector chuẩn hóa.
3. Detector chuẩn hóa + tăng cường.
4. Detector chuẩn hóa + tăng cường, với ngưỡng chốt lại trên val có thêm ảnh đã biến đổi (chỉ các loại biến đổi đã có lúc huấn luyện).
5. **CNNDetection và UnivFD,** ít nhất với đòn ngụy trang định dạng.

### 6.6. Cách đo và thống kê

**Thước đo:**
* **Phát hiện:** AUROC theo từng generator, và Balanced Accuracy tại ngưỡng đã chốt.
* **Bảo mật:**
  - tỷ lệ né tránh khi chỉ 5% hoặc 1% ảnh thật bị báo nhầm;
  - tỷ lệ né tránh có điều kiện giữ danh tính;
  - mức tăng báo động nhầm trong kịch bản kênh truyền.
* **Chi phí:** số tham số và thời gian xử lý mỗi ảnh, viết trong một câu.

**Thống kê ở cấp generator:**
- Mỗi kết quả chính được báo cáo như một phân phối trên các generator test. Hình chấm thể hiện từng generator; số liệu gồm trung vị, trung bình và khoảng tin cậy.
- Khoảng tin cậy cho các phép so sánh chính tính bằng **bootstrap lấy mẫu lại theo generator**, ghép cặp giữa các mô hình.
- Bootstrap theo ảnh chỉ dùng cho kết quả bên trong một generator.
- 3 seed chỉ phản ánh dao động khi huấn luyện bộ phân loại nhỏ, nên được ghi chú, không trình bày như bằng chứng về độ bền.
- Số liệu để 3 chữ số thập phân.

**Năm phép so sánh chính, ghi trong file đăng ký trước.** Phép đầu tiên chỉ mang tính mô tả. Bốn phép còn lại được kiểm định thống kê, có hiệu chỉnh Holm cho kiểm định nhiều lần.
1. Quy tắc metadata tốt nhất đạt bao nhiêu trên từng dataset và từng cách lấy mẫu.
2. Phần AUROC mà Forensic thêm vào Local thay đổi bao nhiêu khi chuyển từ dữ liệu gốc sang dữ liệu đã gỡ lối tắt, tính trên các generator.
3. Sau khi gỡ lối tắt, Local có còn tốt hơn Global không, tính trên các generator.
4. Tỷ lệ né tránh tăng bao nhiêu khi ảnh AI chỉ được ngụy trang định dạng, với detector v1 và với hai detector công khai.
5. Với kẻ tấn công dùng mô hình thay thế, tỷ lệ né tránh giảm bao nhiêu khi đi từ detector chuẩn hóa lên detector chuẩn hóa + tăng cường + chốt lại ngưỡng.

Mọi kết quả khác được ghi là khám phá thêm.

### 6.7. Những phần đã bỏ khỏi bài này

* Gated fusion, bộ trộn stacking, CLIP huấn luyện lại, AIDE, LoRA.
* Ba cách chia làm tay của bản trước, nay được thay bằng cách chia theo nhóm generator.
* Phần video deepfake của AI-Face, DiFF và DF40.

---

## 7. Kết quả có thể xảy ra và cách kể bài

Bài được thiết kế để mọi kết quả đều cho một thông điệp đủ mạnh. Phần kiểm toán metadata là xương sống trong mọi trường hợp.

| Nếu kết quả là | Thông điệp chính | Đánh giá dự kiến |
|---|---|---|
| **Forensic hết tác dụng sau khi gỡ lối tắt, Local giữ được, và detector công khai cũng bị ngụy trang định dạng qua mặt** (khả năng cao) | Lợi ích của nhánh phổ đến từ metadata. Chỉ cần lưu lại thành JPEG là né được cả detector đã công bố. Gỡ lối tắt và tăng cường giúp giảm tỷ lệ né tránh | Accept, có cơ hội strong accept: phát hiện rõ ràng, có hệ quả bảo mật, đánh giá trên nhiều generator |
| **Forensic vẫn có ích sau khi gỡ lối tắt** | Tính bổ sung giữa các nhánh là thật khi đo đúng cách, nhưng dễ bị phá bởi thao tác rẻ; có công thức phòng thủ | Accept: kết quả tích cực, có kiểm chứng chặt |
| **Detector công khai không bị ngụy trang định dạng qua mặt** | Lối tắt là của benchmark chứ không phổ quát; kiểm toán giúp phân biệt detector "học thật" và detector "học metadata" | Accept nếu phần kiểm toán ba dataset rõ ràng |
| **Mọi nhánh đều giảm mạnh sau khi gỡ lối tắt** | Benchmark khuôn mặt AI chia theo generator đang đánh giá quá cao detector; cần checklist kiểm toán | Weak accept đến accept: là bài cảnh báo, đúng chủ đề "Generative AI Risks" |
| **Chỉ làm được phạm vi tối thiểu** | Như các dòng trên, nhưng chỉ trên 8 generator | Weak accept đến accept, tùy chất lượng viết |

**Những gì không kết quả nào gỡ được:**
- chỉ dùng backbone đóng băng;
- chỉ thử thao tác rẻ tiền;
- khuôn khổ 8 trang.

Bài nêu thẳng cả ba trong phần giới hạn. Strong accept không thể đảm bảo, nhưng thiết kế này loại bỏ những lý do reject dễ đoán nhất.

---

## 8. Reviewer có thể hỏi gì và cách trả lời

| Câu hỏi có thể gặp | Cách xử lý |
|---|---|
| "Thiên lệch JPEG đã được biết" | Trích Grommelt 2024 và không nhận phần đó. Điểm mới: miền khuôn mặt, lối tắt kích thước, nguồn gốc của lối tắt từ khâu gộp dataset, hai cách gỡ lối tắt, hệ quả bảo mật trên cả detector công khai |
| "Ít dữ liệu, ít generator" | Mọi generator lấy được của AI-Face, khoảng tin cậy theo generator, kiểm toán 3 dataset |
| "Kẻ tấn công quá yếu" | Có kẻ tấn công biết thiết kế và có trường hợp xấu nhất |
| "Biến đổi làm hỏng ảnh" | Chỉ tính các lần né mà ArcFace vẫn nhận ra cùng một người |
| "Nhóm đã xem test" | Thiết kế được khóa trước khi chạy; generator đã xem được báo cáo tách riêng |
| "Chuẩn hóa làm mất thông tin" | Cách cân bằng theo thiết kế dùng nguyên file gốc |
| "Test chéo dataset bị trùng dữ liệu" | Loại trùng bằng mã băm và perceptual hash trước khi dùng |
| "Quá nhiều phép so sánh" | Năm phép so sánh chính, đăng ký trước, hiệu chỉnh Holm |
| "Dữ liệu khuôn mặt và đạo đức" | Xem mục 12 |

---

## 9. Ngân sách tính toán

* **GPU vẫn không phải nút thắt.**
  - Khoảng 18 generator × 2.000 ảnh, cộng ảnh thật tương ứng, tổng khoảng 72.000 ảnh.
  - Năm cách chuẩn bị dữ liệu cộng thiết kế cân bằng, cộng 10 mức biến đổi trên ảnh test.
  - Tổng khoảng 1,5–2,5 triệu lượt chạy DINOv3.
  - Khoảng 6 lượt chia × 3 nhánh × 3 seed × các cách chuẩn bị dữ liệu: vài trăm lần huấn luyện bộ phân loại nhỏ.
  - Ước tính **15–25 giờ GPU** trên quỹ 100 giờ.
* **Nút thắt thật là tải và giải nén dữ liệu.**
  - Ba nguồn tải về thẳng máy RTX 6000: AI-Face từ link chính thức, DeepFakeFace từ Hugging Face, ArtiFact từ Kaggle.
  - Việc tải nên khởi động ngay tối 29/11 hoặc sáng 30/11, và chạy nền trong lúc làm việc khác.

---

## 10. Lịch làm việc và phân công

**Ba vai trò:**
* **Phụ trách dữ liệu:** kiểm toán, lấy mẫu, tách danh tính, loại trùng, phép thử rò rỉ, file đăng ký trước.
* **Phụ trách mô hình:** chuẩn bị dữ liệu, huấn luyện, né tránh, phòng thủ, thống kê.
* **Phụ trách đối chứng và bài viết:** tải dataset ngoài, hai detector đối chứng, hình vẽ, khung LaTeX, kiểm tra ẩn danh.

| Ngày | Việc chính | Kết quả / mốc |
|---|---|---|
| **CN 29/11 (tối, nếu có người)** | Khởi động tải AI-Face (link chính thức), DeepFakeFace và ArtiFact về máy RTX 6000, chạy nền | Dữ liệu đang tải |
| **T2 30/11** | *Sáng:* so mã băm 32.000 ảnh pilot với manifest cũ; chạy lệnh kiểm kê ở Phụ lục B; chốt cấp độ phạm vi theo mục 5. *Dữ liệu:* kiểm toán metadata (pilot, toàn kho, hai dataset ngoài); lập nhóm danh tính; lấy mẫu cho mọi generator. *Mô hình:* viết code cho các cách chuẩn bị dữ liệu và cách chia theo nhóm generator, tận dụng `src/` và script Phase F. *Bài viết:* chạy được hai detector công khai; tác giả viết Introduction và Threat model | Bảng kiểm toán metadata. Chốt cấp độ phạm vi |
| **T3 01/12** | Phép thử rò rỉ để chọn kích thước và chất lượng nén. Trích đặc trưng. Dựng thiết kế cân bằng, tập ngụy trang định dạng, các lượt chia. Hiệu chỉnh ArcFace; loại trùng giữa các dataset | **Khóa thiết kế (21:00):** commit file đăng ký trước, manifest và code; gắn tag; đẩy lên bản sao ẩn danh. Dataset nào chưa sẵn sàng thì bỏ |
| **T4 02/12** | *Mô hình:* huấn luyện trên mọi lượt chia, mọi cách chuẩn bị dữ liệu, 3 seed; chạy kịch bản kênh truyền. *Bài viết:* chạy hai detector đối chứng, kể cả với ngụy trang định dạng; tác giả viết phần kiểm toán | Kết quả theo từng generator |
| **T5 03/12** | *Mô hình:* kịch bản tấn công với điều kiện giữ danh tính, ba kiểu kẻ tấn công, bốn mức phòng thủ. *Dữ liệu:* script bootstrap theo generator và script sinh bảng, hình. Test chéo trên DeepFakeFace (tối đa 1 ngày) | **Xong phần bắt buộc** |
| **T6 04/12** | Ngày dự phòng: chạy lại phần lỗi, chốt khoảng tin cậy, sinh tự động mọi bảng và hình | **Dừng thí nghiệm (23:59):** chọn câu chuyện theo mục 7 |
| **T7 05/12** | Tác giả viết bản nháp 8 trang bằng tiếng Anh | Bản nháp đầu tiên |
| **CN 06/12** | Hoàn thiện bản nháp, đọc chéo, gửi mentor trong tối | Bản nháp gửi mentor |
| **T2 07/12** | Mọi con số trong LaTeX lấy từ macro sinh từ file kết quả. Sửa theo góp ý | Danh sách chỉnh sửa |
| **T3 08/12** | Sửa lần cuối. Kiểm tra ẩn danh. Viết phần bảo vệ dữ liệu và khai báo dùng AI. Kiểm tra đúng 8 trang. Xóa metadata PDF | PDF hoàn chỉnh |
| **T4 09/12** | Nộp lên EDAS **trước 12:00 trưa giờ Việt Nam** | Biên nhận nộp bài |

---

## 11. Bố cục bài 8 trang

**Ngân sách hình và bảng: 3 bảng, 2 hình.**
* **Bảng 1:** kiểm toán metadata trên 3 dataset, kèm kết quả của quy tắc metadata tốt nhất cho từng dataset và từng cách lấy mẫu.
* **Hình 1:** AUROC của từng generator (mỗi generator một chấm) cho Global, Local, Forensic và tổ hợp tốt nhất, trên dữ liệu gốc, dữ liệu chuẩn hóa và thiết kế cân bằng.
* **Bảng 2:** kết quả chính, kèm khoảng tin cậy theo generator.
* **Hình 2:** đường cong tỷ lệ né tránh theo mức biến đổi, có cả hai detector công khai.
* **Bảng 3:** bốn mức phòng thủ trước ba kiểu kẻ tấn công.

**Phân bổ trang:**

| Phần | Số trang |
|---|---|
| Introduction và đóng góp | 1.0 |
| Mô hình đe dọa và nghiên cứu liên quan | 0.75 |
| Kiểm toán metadata (Bảng 1) | 1.5 |
| Dữ liệu, hai cách gỡ lối tắt, thiết lập thí nghiệm | 1.0 |
| Đánh giá lại có kiểm soát (Hình 1, Bảng 2) | 1.5 |
| Né tránh và phòng thủ (Hình 2, Bảng 3) | 1.5 |
| Thảo luận, giới hạn, bảo vệ dữ liệu, kết luận | 0.75 |

Phần khai báo dùng AI đặt cuối bài, 2–3 dòng. Phụ lục chỉ chứa bảng chi tiết theo generator và danh sách lượt chia. Dùng nguyên mẫu `llncs`, không chỉnh lề hay cỡ chữ.

---

## 12. Tuân thủ quy định của WISTP và đạo đức dữ liệu

* **Ẩn danh hai chiều.** CFP yêu cầu ẩn danh cả link repo và dataset. Phải xóa hoặc ẩn:
  - tên tác giả, chữ "AIO2026" và lời cảm ơn mentor;
  - đường dẫn Kaggle có tên tài khoản thành viên (chuyển gói dữ liệu sang chế độ riêng tư);
  - tên tổ chức GitHub;
  - metadata PDF.
  
  Tự trích dẫn viết ở ngôi thứ ba. Dùng bản sao ẩn danh của repo, ví dụ anonymous.4open.science.
* **Tính nguyên gốc.** Báo cáo v1 là báo cáo môn học, không thuộc kỷ yếu nào. CFP cho phép preprint. Không nộp song song cho hội nghị khác có kỷ yếu.
* **Trình bày bài.** Một tác giả phải đăng ký mức phí đầy đủ trước 28/02/2027 và trình bày, nếu không bài bị rút khỏi kỷ yếu.
* **Dữ liệu cá nhân.** Ảnh khuôn mặt là dữ liệu cá nhân, nên CFP yêu cầu mô tả biện pháp bảo vệ.
  - AI-Face dùng giấy phép CC BY-NC-ND 4.0. IMDB-WIKI chỉ cho nghiên cứu học thuật. DeepFakeFace và ArtiFact có giấy phép riêng, ArtiFact còn có giấy phép riêng cho từng nguồn; cần đọc trước khi dùng.
  - Không phát hành ảnh hay ảnh đã qua xử lý. Chỉ phát hành code, danh sách mã ảnh và số liệu tổng hợp.
  - Không tìm cách xác định danh tính người trong ảnh.
  - Đặc trưng ArcFace xóa sau khi dùng xong.
* **Công bố có trách nhiệm.** Đây là vấn đề của cách đánh giá trên dataset công khai, không phải lỗ hổng của hệ thống đang vận hành. Dù vậy, nên gửi thông báo lịch sự cho nhóm duy trì AI-Face trước khi nộp.
* **Dùng AI tạo sinh, theo CFP:**
  - Chỉ được dùng để sửa ngôn ngữ và hỗ trợ viết code thông thường.
  - Không được dùng để tạo nội dung nghiên cứu, kết quả hay trích dẫn.
  - Mọi mức dùng vượt quá sửa ngôn ngữ phải khai báo ở cuối bài.
  
  Vì vậy tác giả tự viết bài, tự tìm và đọc mỗi trích dẫn, và khai báo trung thực mọi mức dùng AI, kể cả khi lập kế hoạch và viết code.

---

## 13. Tài liệu tham khảo

Tài liệu tham khảo không tính vào 8 trang, nên có thể dùng khoảng 15–20 mục.

**Đã kiểm tra hoặc đã có trong báo cáo v1:**
1. P. Grommelt, L. Weiss, F.-J. Pfreundt, J. Keuper. *Fake or JPEG? Revealing Common Biases in Generated Image Detection Datasets.* arXiv:2403.17608, 2024.
2. L. Lin et al. *AI-Face: A Million-Scale Demographically Annotated AI-Generated Face Dataset and Fairness Benchmark.* CVPR 2025.
3. O. Siméoni et al. *DINOv3.* arXiv:2508.10104, 2025.
4. S.-Y. Wang et al. *CNN-Generated Images Are Surprisingly Easy to Spot… for Now.* CVPR 2020.
5. U. Ojha, Y. Li, Y. J. Lee. *Towards Universal Fake Image Detectors That Generalize Across Generative Models.* CVPR 2023.
6. J. Frank et al. *Leveraging Frequency Analysis for Deep Fake Image Recognition.* ICML 2020.
7. R. Durall, M. Keuper, J. Keuper. *Watch Your Up-Convolution.* CVPR 2020.
8. S. Yan et al. *A Sanity Check for AI-Generated Image Detection (AIDE).* ICLR 2025.

**Dataset bổ sung.** Tác giả cần đọc bài gốc và kiểm tra thông tin xuất bản:
* DeepFakeFace: *Robustness and Generalizability of Deepfake Detection: A Study with Diffusion Models*, arXiv:2309.02218.
* ArtiFact: Rahman và cộng sự, *ArtiFact: A Large-Scale Dataset with Artificial and Factual Images for Generalizable and Robust Synthetic Image Detection*, ICIP 2023 (arXiv:2302.11970).

**Gợi ý đọc thêm.** Tác giả cần tự tìm, đọc và kiểm tra trước khi đưa vào bài:
* Geirhos và cộng sự, *Shortcut Learning in Deep Neural Networks* (Nature Machine Intelligence, 2020).
* Carlini và Farid, *Evading Deepfake-Image Detectors with White- and Black-Box Attacks* (CVPR Workshops, 2020).
* Carlini và cộng sự, *On Evaluating Adversarial Robustness* (2019); Tramèr và cộng sự, *On Adaptive Attacks to Adversarial Example Defenses* (NeurIPS 2020).
* Corvi và cộng sự, *On the Detection of Synthetic Images Generated by Diffusion Models* (ICASSP 2023); Cozzolino và cộng sự, *Raising the Bar of AI-Generated Image Detection with CLIP* (CVPR Workshops 2024).
* Tan và cộng sự, *Rethinking the Up-Sampling Operations in CNN-Based Generative Network for Generalizable Deepfake Detection* (CVPR 2024).
* Zhu và cộng sự, *GenImage* (NeurIPS 2023, Datasets and Benchmarks); Rössler và cộng sự, *FaceForensics++* (ICCV 2019).
* Deng và cộng sự, *ArcFace* (CVPR 2019); tiêu chuẩn ISO/IEC 30107-3.

---

## Phụ lục A: thay đổi so với bản proposal trước

| Nội dung | Bản trước | Bản này | Lý do |
|---|---|---|---|
| Loại bài | 8 trang, có thể nâng lên 12–14 trang | Chỉ bài ngắn 8 trang | Nhóm quyết định vì còn 10 ngày |
| Đơn vị đánh giá | Ảnh, với 2 generator test | **Generator**, với mọi generator lấy được | Chênh lệch giữa generator lớn gấp khoảng 18 lần độ bất định theo ảnh |
| Dữ liệu | Pilot 32.000 ảnh, 8 generator, ảnh thật chỉ imdb_wiki | Tối đa 18 generator, thêm ảnh thật FFHQ, kiểm toán thêm DeepFakeFace và ArtiFact; có phương án dự phòng | Trả lời lời chê "ít dữ liệu" bằng đúng loại dữ liệu cần thiết |
| Gỡ lối tắt | Chỉ xử lý lại ảnh | Hai cách độc lập: xử lý lại ảnh và cân bằng theo thiết kế | Xử lý lại ảnh làm mất thông tin; cần một cách đối chứng |
| Lối tắt kích thước | STARGAN nhỏ hơn 224 nên bị phóng to | Mỗi nguồn có kích thước cố định, dấu vết resize khác nhau theo nguồn | Ảnh mẫu STARGAN là 256×256 |
| Kiểm tra sau chuẩn hóa | Quy tắc đuôi file về 0.5 | Ba phép thử rò rỉ, báo cáo giá trị thật | Sau chuẩn hóa quy tắc đuôi file luôn ra 0.5 |
| Mô hình đe dọa | Kẻ tấn công không biết gì | Kẻ tấn công biết thiết kế, lần né phải giữ danh tính | Chuẩn của cộng đồng bảo mật |
| Né tránh | Biến đổi cả hai lớp; 18 mức | Tách kịch bản tấn công và kênh truyền; 10 mức; thêm detector công khai | Đo đúng tỷ lệ né tránh; phát hiện vượt khỏi phạm vi FaceTrace |
| Gated fusion | Đóng góp chính | Bỏ | Không đủ chỗ; dễ thành kết quả âm |
| Đánh giá mù | "Mù 100%" | Thiết kế được khóa trước; generator đã xem được báo cáo tách riêng | Nhóm đã xem test của STARGAN và SD Inpainting |
| Tách danh tính | ArcFace với ngưỡng 0.60 | Mã nm làm khóa chính, ArcFace có hiệu chỉnh, kiểm tra trùng giữa ảnh thật và ảnh AI | Ngưỡng 0.60 bỏ sót nhiều cặp |
| Thống kê | Bootstrap theo ảnh | Bootstrap theo generator, năm phép so sánh chính | Đúng với câu hỏi về generator chưa gặp |

---

## Phụ lục B: lệnh kiểm kê dữ liệu (chạy sáng 30/11)

Chạy trên máy RTX 6000, trong thư mục chứa dữ liệu AI-Face vừa tải. Lệnh liệt kê các generator có trong những archive đã tải, rồi đếm số ảnh theo nguồn, nhãn và đuôi file từ annotation.

```bash
for z in *.zip; do echo "== $z"; unzip -l "$z" | grep -i '\.zip$'; done
python3 - <<'EOF'
import csv, collections, pathlib
c = collections.Counter()
for f in ["AI_Face_annotationsV2/train_data.csv", "AI_Face_annotationsV2/test_data.csv"]:
    for row in csv.DictReader(open(f, encoding="utf-8-sig")):
        parts = row["Image Path"].replace("\\", "/").split("/")
        fam = next((p for p in ("GANs", "DMs", "deepfakes", "Real") if p in parts), "?")
        i = parts.index(fam) if fam in parts else 0
        gen = "/".join(parts[i+1:i+3]) if parts[i+1:i+2] == ["CommercialTools"] else parts[i+1]
        c[(fam, gen, row["Target"], pathlib.Path(parts[-1]).suffix.lower())] += 1
for k, v in sorted(c.items()): print(*k, v, sep="\t")
EOF
```

Đọc kết quả theo bảng giả định ở mục 5 để chốt cấp độ phạm vi.
