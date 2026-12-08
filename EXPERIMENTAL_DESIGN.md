# FaceTrace v2 — Thiết kế thí nghiệm: khuôn mặt hay cái file?

**Đích:** hội nghị WISTP 2027, bài đầy đủ (full paper) tối đa 16 trang định dạng Springer LNCS, không tính tài liệu tham khảo và phụ lục. Nhóm chốt ngày 07/12/2026 chuyển từ bài ngắn 8 trang sang bài đầy đủ; các chỗ nhắc "8 trang" phía dưới là kế hoạch cũ. Phản biện ẩn danh hai chiều, nộp qua EDAS.

**Hạn nộp:** 23:59 ngày 09/12/2026 giờ AoE (18:59 ngày 10/12 giờ Việt Nam). Nhóm định nộp trước 12:00 ngày 09/12.

**Trạng thái:** bản ngày 04/12/2026. **Bước một của `PREREGISTRATION.md` đã khóa lúc 16:26 ngày 04/12 (commit `6a161f8`)**; bước hai chưa khóa. Ngày 04/12 nhóm chọn hướng "khuôn mặt hay cái file?" thay cho thiết kế năm bước có phép chiếu xóa hướng (bản 02/12, xem commit `4ad21d0`). Những gì đổi so với bản 02/12 nằm ở mục 19. Các giá trị đề xuất đã được Bảo chốt ngày 04/12 (mục 17).

**Quan hệ với `PREREGISTRATION.md`:** phần đặc tả của tài liệu này (dữ liệu, phép xử lý, detector, đại lượng, quy tắc kết luận, quy tắc dùng dữ liệu) được chép sang `PREREGISTRATION.md` để khóa. Sau khi khóa, ở mọi điểm đã khóa thì `PREREGISTRATION.md` là chuẩn; tài liệu này giữ phần lý do, bối cảnh, rủi ro và lịch.

**Cách đọc:** tài liệu này viết để đọc một mình là đủ hiểu.
- Mục 1–5: bối cảnh, dữ liệu, những gì đã biết, bài liên quan.
- Mục 6: câu hỏi nghiên cứu, **đọc mục này trước nếu chỉ có ít thời gian**.
- Mục 7–10: thí nghiệm, thống kê, phân tích mô tả.
- Mục 11–17: quy tắc dùng dữ liệu, đầu ra, hạ tầng, lịch, phương án đã bỏ, rủi ro, việc cần chốt.
- Mục 18–19: bài cần đọc, nhật ký thay đổi.

**Lưu ý chính sách:** CFP của WISTP chỉ cho dùng GenAI để sửa ngôn ngữ và hỗ trợ code thông thường, không cho tạo nội dung nghiên cứu, kết quả hay trích dẫn, và yêu cầu khai báo. Tài liệu này là kế hoạch nội bộ, không phải nội dung bài.
- Hướng nghiên cứu do nhóm chọn và đứng tên; Bảo chốt ngày 04/12, Linh và mentor đọc lại sau.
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

### 1.4. Định vị của bài v2

Kiểm toán (mục 4) cho thấy trên AI-Face, một quy tắc chỉ đọc kiểu lưu file đã "tổng quát hoàn hảo" sang generator chưa gặp. Trong khi đó, nhiều bài năm 2025–2026 khẳng định detector dựa trên foundation model đóng băng (DINOv3, CLIP) cộng bộ phân loại tuyến tính tổng quát tốt sang generator mới và bền với nén, kể cả khi học trên dữ liệu lệch (mục 5). Hai điều này đặt ra một câu hỏi mà các bài nhóm đã đọc chưa trả lời trên ảnh khuôn mặt:

> **Khi detector nhận ra ảnh từ một generator chưa gặp, nó nhận ra dấu vết sinh ảnh trên khuôn mặt, hay nhận ra kiểu lưu của cái file?**

Bài trả lời bằng **phép thử hoán đổi**: giữ nguyên ảnh và generator, chỉ đổi lớp nào nhận kiểu lưu nào, rồi xem AUROC thay đổi bao nhiêu (mục 7). Sau đó bài can thiệp vào dữ liệu huấn luyện để xem bỏ liên hệ giữa kiểu lưu và nhãn thì còn lại bao nhiêu khả năng phát hiện (mục 8).

Kết quả theo chiều nào cũng có giá trị:
- nếu AUROC dao động mạnh khi hoán đổi, con số "tổng quát sang generator chưa gặp" trên một benchmark ảnh khuôn mặt đang được dùng rộng rãi phụ thuộc vào cách lưu file, và benchmark này nên báo kèm phép thử theo cả hai lớp;
- nếu AUROC giữ nguyên, đó là bằng chứng mạnh hơn cho các khẳng định về độ bền của foundation model, vì được kiểm tra trên một lối tắt có sẵn trong dữ liệu chứ không phải lối tắt tự tạo.

Góc an ninh nằm ngay trong phép thử: ô "ảnh giả được lưu như ảnh thật" là kịch bản kẻ tấn công lưu lại file trước khi nộp; ô "ảnh thật được lưu như ảnh giả" là kịch bản người thật bị từ chối nhầm vì ảnh của họ đi qua một đường xử lý khác (mục 6.3).

Bài **không** nhận các điều sau là đóng góp mới:
- phát hiện thiên lệch JPEG hay kích thước trong dataset (Grommelt 2024, Forensic Twins, mục 5);
- ý tưởng xử lý riêng từng lớp rồi xem độ chính xác theo mọi tổ hợp (BIAS-ID đã có bảng theo mọi tổ hợp mức JPEG của ảnh thật và ảnh giả, mục 5);
- việc xử lý ảnh thật làm detector, kể cả đầu tuyến tính trên foundation model, gắn nhãn giả cho ảnh thật ("Real Images, Fake Verdicts", mục 5);
- can thiệp vào kích thước trong dữ liệu huấn luyện nói chung (Grommelt mục 4.2 đã làm bằng cách chọn ảnh thật cùng cỡ);
- một phương pháp detector mới;
- đổi backbone.

Phần bài nhận là của mình nằm ở **nơi đo, cái được đo và cách can thiệp**:
- lối tắt có sẵn trong một benchmark ảnh khuôn mặt (AI-Face), còn nguyên sau khi giữ generator ngoài train, chứ không phải lối tắt tự cấy;
- định lượng trên cùng ảnh của bốn nguồn ảnh giả chưa gặp của AI-Face, với detector DINOv3 đóng băng học từ chính benchmark đó, cho cả JPEG và kích thước (ý tưởng dùng ảnh thật chưa nén để loại cách giải thích mất dấu vết là của Grommelt; đo riêng theo lớp là của BIAS-ID);
- can thiệp giữ nguyên từng ảnh huấn luyện và chỉ đổi trọng số giữa hai bản kích thước, nên không lẫn với việc đổi tập ảnh hay giảm cỡ dữ liệu như cách chọn ảnh của Grommelt.

---

## 2. Thuật ngữ

| Thuật ngữ | Nghĩa trong tài liệu này |
|---|---|
| Generator | Mô hình hay công cụ tạo ảnh AI (StyleGAN, Stable Diffusion…) |
| Generator chưa gặp | Generator không có ảnh nào trong tập huấn luyện của detector |
| Nhóm, lượt chia | 14 generator chia thành 6 nhóm. Mỗi lượt chia lấy một nhóm làm test, nhóm kế tiếp làm val, bốn nhóm còn lại làm train (mục 3.3) |
| Backbone đóng băng | Mô hình đã huấn luyện sẵn, giữ nguyên trọng số, chỉ dùng để trích đặc trưng |
| DINOv3 ViT-B/16 | Bản cỡ vừa của DINOv3 (12 lớp transformer, vector 768 chiều). Ảnh vào 224×224 |
| Token CLS | Vector tóm tắt cả ảnh ở đầu ra của backbone |
| Kiểu lưu | Cách một ảnh được lưu thành file: định dạng và mức nén (JPEG hay PNG, chất lượng, lấy mẫu màu), kích thước điểm ảnh, và lịch sử resize trước đó. Detector không đọc đuôi file, nhưng nén và resize để lại dấu vết trong điểm ảnh |
| Yếu tố kiểu lưu | Một thành phần của kiểu lưu được thay đổi trong thí nghiệm. Bài dùng hai yếu tố: **JPEG** (lưu PNG hay JPEG chất lượng 95 ở cùng kích thước 244 px) và **kích thước** (giữ 244 px hay thu về 112 px) |
| Phép thử hoán đổi | Với một yếu tố, tạo bốn ô từ cùng một bộ ảnh: hai ô mà ảnh thật và ảnh giả có cùng kiểu lưu, và hai ô mà chỉ một lớp được xử lý (mục 7.3) |
| Ô cùng kiểu | Ảnh thật và ảnh giả có cùng kiểu lưu. File không mang thông tin về nhãn; AUROC ở đây đo khả năng phát hiện khi yếu tố đó được kiểm soát |
| Ô theo chiều benchmark | Chỉ một lớp được xử lý, theo đúng chiều liên hệ có trong dữ liệu huấn luyện (ví dụ ảnh thật JPEG, ảnh giả PNG). Lối tắt, nếu detector dùng, giúp detector |
| Ô ngược chiều benchmark | Chỉ một lớp được xử lý, ngược chiều liên hệ trong dữ liệu huấn luyện (ví dụ ảnh thật PNG, ảnh giả JPEG). Lối tắt, nếu detector dùng, đánh lừa detector |
| Khoảng hoán đổi | AUROC ở ô theo chiều benchmark trừ AUROC ở ô ngược chiều benchmark. Đại lượng chính của câu hỏi 2 (mục 7.4) |
| Độ dịch điểm | Logit "giả" của detector trên một bản ảnh trừ logit trên bản tham chiếu của chính ảnh đó. Tính theo từng ảnh, như bài BIAS-ID |
| Phổ Fourier theo bán kính | Đặc trưng của nhánh Forensic ở v1: 192 số, trung bình log biên độ Fourier theo vành tần số (`src/models/spectral.py`). Gần như đọc thẳng kích thước gốc của ảnh |
| Hồi quy logistic | Bộ phân loại tuyến tính, cho kết quả tất định. Cách UnivFD và nhiều bài gần đây dùng trên đặc trưng đóng băng |
| AUROC | Xác suất một ảnh AI ngẫu nhiên được chấm "giả" cao hơn một ảnh thật ngẫu nhiên. 0,5 là đoán bừa, 1,0 là tách hoàn hảo. Không phụ thuộc ngưỡng |
| APCER | Tỷ lệ ảnh AI bị nhận nhầm là ảnh thật, tức tỷ lệ tấn công lọt qua (tên theo ISO/IEC 30107-3) |
| BPCER | Tỷ lệ ảnh thật bị nhận nhầm là ảnh AI, tức tỷ lệ người thật bị từ chối |
| Ngưỡng BPCER 5% | Ngưỡng chọn sao cho 5% ảnh thật của tập val bị từ chối. Chốt trên val rồi giữ nguyên khi test |
| Cụm người | Khóa dùng để chia nhóm và để bootstrap: các ảnh của cùng một người, cộng các người có chung một ảnh gần trùng (perceptual hash), được tính là một cụm (mục 3.3) |
| Bootstrap | Lấy mẫu lại có hoàn lại nhiều lần để ước lượng khoảng tin cậy. Khi nhiều ảnh thuộc cùng một cụm, lấy mẫu lại theo cụm |
| Lượt phát triển | Lượt chia duy nhất mà nhóm được xem số liệu val khi phát triển và kiểm tra pipeline (mục 11) |
| Khóa thiết kế | Ghi lại câu hỏi, cách đo và quy tắc kết luận, có ngày giờ và mã commit, **trước khi** tính bất kỳ điểm nào trên test |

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
  - Trong cùng một nhóm, một người vẫn có thể có nhiều ảnh: ảnh thật có 8.095 khóa người, 3.310 khóa có từ hai ảnh trở lên, nhiều nhất 74 ảnh cho một khóa. Vì vậy khoảng tin cậy lấy mẫu lại theo cụm người (mục 9).
  - **Đã sửa ngày 04/12:** code dựng manifest dùng khóa cụm để chia nhóm rồi bỏ khóa này. Cột `person_cluster` được dựng lại bằng `scripts/data_add_person_cluster.py` và thêm vào manifest; nó tái tạo đúng `fold_group` của cả 23.678 ảnh thật (8.095 khóa người thành 7.973 cụm). Bootstrap lấy mẫu theo cột này.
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

**Dòng độ nhạy:** mọi kết quả chính có thêm một dòng tính lại sau khi bỏ khỏi phần chấm điểm StableDiffusion_Inpainting (đã xem ở test v1) và mọi ảnh còn lại trùng pilot v1 theo `image_id` (mục 9). Nhóm 6 (val của lượt phát triển, gồm Palette và STARGAN đã xem ở v1) không tham gia phép thử chính (mục 7.2), nên không cần bỏ riêng.

Câu "chưa có detector nào chạy trên ảnh test" (mục 4.4) chỉ đúng với detector của v2.

### 3.4. Ảnh thật FFHQ

FFHQ là ảnh khuôn mặt chất lượng cao lưu PNG 1024×1024, tức **không bị nén mất dữ liệu ở bước lưu cuối**. Ảnh gốc lấy từ Flickr rồi được căn chỉnh và resize lên 1024, nên dấu nén ban đầu (nếu có) đã bị làm mờ nhiều. Grommelt và cộng sự (mục 5) cũng dùng FFHQ làm ảnh thật "chưa nén" theo cách này. Nhóm đọc bản gốc trên Kaggle (`rahulbhalley/ffhq-1024x1024`): cùng 70.000 ảnh và cùng tổng dung lượng với thư mục FFHQ của AI-Face.

**Vì sao cần FFHQ:** ảnh thật imdb_wiki đều đã là JPEG. Lưu một ảnh imdb_wiki thành PNG cho ra đúng các điểm ảnh của bản JPEG đã giải mã, nên với detector chỉ nhìn điểm ảnh, "ảnh thật PNG" và "ảnh thật JPEG" gần như là một. Muốn hoán đổi yếu tố JPEG ở phía ảnh thật, phải có ảnh thật chưa từng bị nén ở bước lưu cuối.

**Không bao giờ dùng FFHQ để huấn luyện detector.** Với mọi detector trong bài, FFHQ là ảnh thật chưa gặp.

Hai tập FFHQ rời nhau, lấy bằng seed cố định:

| Tập | Số ảnh | Seed | Dùng để |
|---|---|---|---|
| Phát triển | 300 | 2 | Kiểm tra pipeline, chạy thử trước khi khóa bước hai |
| Đăng ký trước | 1.000 | 0 | Phép thử hoán đổi (mục 7). Chỉ chấm điểm sau khi khóa bước hai |

Danh sách ảnh của hai tập được lưu thành file, ghi sha256 vào `PREREGISTRATION.md` khi khóa bước một. Script kiểm tra tự động rằng hai tập không giao nhau.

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

**Chưa có detector nào của v2 được chạy trên ảnh test.** Riêng pilot v1 đã huấn luyện hoặc chấm điểm trên 4.451 ảnh hiện có trong thiết kế chính (mục 3.3). Kiểm toán chỉ cho biết file để lộ nhãn. Nó chưa cho biết detector nhìn điểm ảnh có dựa vào kiểu lưu hay không, và nếu có thì dựa vào yếu tố nào. Đó là câu hỏi 2 và 3 (mục 6). Thiết kế phải khóa trước khi tính điểm test để các phép thử ở mục 7–8 còn hợp lệ.

---

## 5. Các bài liên quan và khoảng trống

Nhóm cần tự đọc và xác minh trước khi trích dẫn (mã arXiv ở mục 18). Tóm tắt dưới đây chỉ để định vị.

**Thiên lệch kiểu lưu trong dataset đã được biết:**
- **Grommelt và cộng sự, "Fake or JPEG?" (2024):** trên GenImage, ảnh thật là JPEG còn ảnh AI là PNG, kích thước cũng khác nhau.
  - Nén JPEG ảnh thật FFHQ chưa nén làm độ chính xác trên chúng tăng từ 80,45% (PNG) lên 94,84% ở JPEG 95 và 100% ở JPEG 60, với ResNet-50 học trên tập Midjourney (Bảng 2): detector đã học "có dấu nén là ảnh thật". Bài v2 dùng lại ý tưởng ảnh thật FFHQ, nhưng đặt vào phép thử hoán đổi trên cả hai lớp.
  - Họ huấn luyện lại trên dữ liệu đã ràng buộc chất lượng JPEG (96) và kích thước, khả năng tổng quát tăng khoảng 11 điểm. Mức tăng này đi kèm cả thay đổi tiền xử lý khi đánh giá (ảnh PNG được nén JPEG 96, ảnh được cắt 450 rồi resize). Mô hình là ResNet-50 và Swin-T huấn luyện toàn bộ, không phải foundation model đóng băng; báo accuracy, kèm precision và recall ở phụ lục.
  - Thiên lệch kích thước: quan sát độ chính xác trên ảnh thật theo từng khoảng kích thước (mục 3.2), rồi **can thiệp** ở mục 4.2 ("Size Constraint") bằng cách chỉ giữ ảnh thật cỡ 450–550 px cho các generator 512 px, cắt giữa 450 rồi resize. Cách này đổi tập ảnh huấn luyện (khoảng 320.000 xuống 75.000 ảnh) và gộp với ràng buộc JPEG 96, nên mức tăng 11 điểm là của hai ràng buộc cùng lúc. Riêng ràng buộc JPEG chỉ cải thiện tổng quát "marginally" (mục 4.1).
  - Nhóm đã đọc toàn văn bản arXiv v2 ngày 04/12.
- **Forensic Twins (2026), phụ lục 7:** trên các benchmark chung (OSSIA, SynthBuster, DMID), một XGBoost chỉ đọc kích thước ảnh đạt AUC 99,96%. Detector có tiền xử lý phụ thuộc kích thước khai thác được điều này (FSD từ 98,49 xuống 52,45 khi bỏ tín hiệu). Cách sửa của họ là cắt giữa 256×256 không resize, làm được vì mọi ảnh của họ đều từ 256 px trở lên. **Trên AI-Face không làm được như vậy**, vì có nguồn chỉ 112 px.
- **BIAS-ID (2026):** đo độ dịch điểm theo từng ảnh, tách thiên lệch (hai lớp dịch cùng chiều) khỏi kém bền.
  - Phần "Illustrative Example": huấn luyện một detector dựa trên CLIP trên 800 ảnh thật RAISE-1k và 800 ảnh FLUX, với ba cách: tăng cường JPEG cho cả hai lớp; chỉ nén ảnh thật (chất lượng 80); chỉ nén ảnh giả. Hình 1 có **bảng nhiệt độ chính xác theo mọi tổ hợp mức JPEG của ảnh thật và ảnh giả**, tức dạng tổng quát của phép thử hoán đổi. Họ nêu rõ đánh giá độ bền thông thường chỉ xem đường chéo của bảng này.
  - Phần đánh giá chính dùng sáu detector có sẵn (UnivFD, DRCT, RINE, AIDE, SPAI, B-Free) trên hai cặp dữ liệu nhiều generator, thử sáu phép biến đổi gồm JPEG và resize, báo độ dịch điểm theo từng lớp. Phụ lục E so bản ảnh thật RAISE-1k đã resize với bản gốc, tức một phép chỉ đổi phía ảnh thật.
  - Khác bài v2: bảng hai lớp chỉ có ở ví dụ với liên hệ JPEG–nhãn tự cấy và test cùng generator; không có ảnh khuôn mặt; không có bảng hai lớp cho kích thước; không đo trên lối tắt có sẵn của một benchmark.
  - Bài này cũng dẫn Rajan và cộng sự (ICLR 2025): khi ảnh thật và ảnh giả khác độ phân giải, resize về cỡ đầu vào gây thiên lệch theo phóng to hay thu nhỏ.
  - Nhóm đã đọc mục liên quan, phần "Illustrative Example" và phần dữ liệu ngày 04/12.
- **"Real Images, Fake Verdicts: When Detectors Fail on Fake-Looking Photos" (bản nộp ICLR 2027, OpenReview `mOTHJE79Be`, đang phản biện: 2 weak reject, 1 weak accept).** Ngày 04/12 nhóm đọc trực tiếp trang OpenReview: abstract, ba phản biện và toàn bộ phản hồi của tác giả. **Chưa đọc PDF toàn văn.**
  - Câu hỏi: ảnh chụp thật nhưng "trông giả" (FLORIDA, 795 ảnh: ánh sáng cực đoan, bố cục khó tin, hậu kỳ lạ) có bị detector gắn nhãn giả không. Đối chứng là ảnh COCO thường. Ảnh giả dùng để hiệu chỉnh ngưỡng: Stable Diffusion 1.x và DALL·E 3; kiểm tra thêm 250 ảnh SDXL. Không có ảnh khuôn mặt, không dùng AI-Face.
  - Mười detector công khai (2020–2024), bảy qua kiểm tra trên tập đối chứng; sáu trong bảy có FPR trên FLORIDA cao gấp 1,8–33 lần.
  - Phân tích lịch sử xử lý, **chỉ trên ảnh thật**: khớp chất lượng JPEG và diện tích với COCO; rồi tạo ba lịch sử xử lý mạnh hơn cho cùng 500 ảnh COCO (nén JPEG hai lần, thu nhỏ rồi phóng lại, làm sắc rồi nén thấp hơn). Riêng thu nhỏ rồi phóng lại làm FPR của CLIPDet trên ảnh thường tăng từ 14,6% lên 49,8%. Với Corvi, UnivFD, Organika và AEROBLADE, lịch sử xử lý đủ giải thích mức báo giả trên FLORIDA. Họ còn phát hiện 189/795 file là WebP mang đuôi `.jpg`.
  - Probe huấn luyện lại trên cùng dữ liệu: probe DINOv2 có FPR 31,8% trên FLORIDA-test, thấp hơn các probe CLIP (55,9–68,2%).
  - Thêm 396 ảnh FLORIDA làm mẫu âm khó khi huấn luyện probe CLIP làm FPR giảm từ 55,9% xuống 1,0%, giữ TPR trên SDXL. Thêm cùng số ảnh COCO (khớp hoặc không khớp xử lý) không cho kết quả tương tự.
  - **Không có:** xử lý ảnh giả, thiết kế hai lớp, lối tắt có sẵn của benchmark, can thiệp vào liên hệ định dạng hay kích thước–nhãn, ảnh khuôn mặt.
  - Bài v2 dẫn bài này cho: lịch sử xử lý của ảnh thật đủ làm nhiều detector báo giả (phía ảnh thật trong phép thử của bài v2 đo đúng hiện tượng này trên ảnh khuôn mặt, với nguyên nhân là liên hệ kiểu lưu–nhãn của benchmark).
- **Rajan và Lee, "Stay-Positive: A Case for Ignoring Real Image Features in Fake Image Detection" (arXiv 2502.07778, 2025)**, được một phản biện của bài trên nêu: detector học cả đặc trưng của ảnh thật, dù các liên hệ đó thường giả tạo; khi thiếu đặc trưng "thật", ảnh bị đẩy về phía "giả". Liên hệ "có dấu nén JPEG là ảnh thật" là đúng một đặc trưng như vậy, nên đây là khung lý thuyết hợp cho phía ảnh thật của phép thử. **Nhóm chưa đọc bài này.**

→ Bài v2 **không** nhận "phát hiện thiên lệch JPEG hay kích thước", "xử lý riêng từng lớp" hay "xử lý ảnh thật làm tăng báo giả" là đóng góp. Bài dùng lại cách đo độ dịch điểm và ý tưởng xét mọi tổ hợp hai lớp của BIAS-ID, và ý tưởng ảnh thật FFHQ của Grommelt.

**Detector DINOv3 đóng băng được cho là tổng quát tốt và bền với nén:**
- **Huang và cộng sự (2025):** DINOv3-7B đóng băng, 1.000 ảnh thật và 1.000 ảnh giả của một generator là đủ để tổng quát sang generator khác. Thử độ bền với JPEG và resize, nhưng không kiểm soát lối tắt kiểu lưu.
- **Zhou và cộng sự, "Simplicity Prevails" (2026):** DINOv3 cộng bộ phân loại tuyến tính, huấn luyện trên GenImage gốc (chính là benchmark có lối tắt JPEG mà Grommelt chỉ ra), ngang hoặc hơn detector chuyên biệt, chịu được nén JPEG 95 xuống 65.
- **Cozzolino, Poggi, Verdoliva (2026):** detector DINOv3 dựa chủ yếu vào dải tần thấp và trung, nên được cho là bền với thiên lệch do mã hóa. Họ huấn luyện trên bản GenImage **đã khử thiên lệch**.
- **ARA (Choi và cộng sự, 2026):** bộ phân loại tuyến tính trên DINOv3 đóng băng tổng quát tốt **kể cả khi học trên dữ liệu chưa căn chỉnh**, từ đó đặt lại câu hỏi liệu căn chỉnh dữ liệu có phải nút thắt chính. Lớp cuối yếu hơn lớp giữa với dấu vết điểm ảnh tinh vi.
- **Pagon và cộng sự (2026):** dùng bộ phân loại tuyến tính trên đặc trưng đóng băng để kiểm toán benchmark deepfake theo từng lớp.
- **Delibasoglu (2026):** bộ phân loại tuyến tính trên foundation model gần như hoàn hảo trong phân phối, nhưng sụp về gần 0,5 với ảnh mặt chỉnh sửa có độ phân giải gốc thấp bị phóng to.

**Khoảng trống bài nhắm tới:**
- Các bài về detector foundation model đóng băng khẳng định khả năng tổng quát và độ bền, nhưng không đo được trong con số tổng quát của họ có bao nhiêu phần đến từ kiểu lưu, khi dữ liệu huấn luyện và dữ liệu đánh giá cùng mang một liên hệ kiểu lưu–nhãn.
- Các bài về thiên lệch kiểu lưu hoặc dùng CNN huấn luyện toàn bộ và can thiệp bằng cách chọn lại ảnh (Grommelt), hoặc tự cấy liên hệ JPEG–nhãn và test cùng generator (BIAS-ID), hoặc chỉ ra lối tắt ở mức metadata (Forensic Twins), hoặc xử lý chỉ ảnh thật trong phép thử trên COCO ("Real Images, Fake Verdicts").
- Bài v2 đo trên **lối tắt có sẵn của một benchmark ảnh khuôn mặt**, trên **cùng ảnh của generator chưa gặp**, với **DINOv3 đóng băng học từ chính benchmark đó**, cho **cả JPEG lẫn kích thước**, định lượng **phần thay đổi do phía ảnh thật** trên cùng các ảnh đó, và can thiệp bằng **đổi trọng số trên cùng ảnh**.
- Tính mới vì vậy nằm ở tổ hợp này và ở kết quả trên AI-Face, không ở từng thành phần riêng lẻ. Bài viết theo hướng đó.

Không viết "chưa ai làm". Chỉ nói được trong phạm vi các bài đã đọc.

---

## 6. Câu hỏi nghiên cứu

### 6.1. Câu hỏi lớn

> Khi detector ảnh khuôn mặt dựa trên DINOv3 đóng băng nhận ra ảnh từ một generator chưa gặp, nó nhận ra dấu vết sinh ảnh trên khuôn mặt, hay nhận ra kiểu lưu của cái file?

### 6.2. Ba câu hỏi nghiên cứu

```mermaid
flowchart TD
  A["Câu hỏi 1. Giữ generator ngoài train<br/>có giữ được kiểu lưu ngoài train không?<br/>Kiểm toán metadata (đã xong)"] --> B["Câu hỏi 2. Trên cùng ảnh của generator chưa gặp,<br/>AUROC đổi bao nhiêu khi hoán đổi kiểu lưu giữa hai lớp?<br/>Phép thử hoán đổi"]
  B --> C["Câu hỏi 3. Bỏ liên hệ kích thước–nhãn khi huấn luyện<br/>thì phụ thuộc vào file có mất không,<br/>và khả năng phát hiện còn lại bao nhiêu?<br/>Can thiệp khi huấn luyện"]
```

**Câu hỏi 1. Khi giữ generator ngoài tập huấn luyện, những liên hệ nào giữa kiểu lưu và nhãn vẫn đi theo sang tập đánh giá?**
- *Thí nghiệm:* kiểm toán metadata đã xong (mục 4).
- *Kết quả đã có:* cây quyết định chỉ đọc metadata đạt AUROC 1,0 ở 13/14 generator chưa gặp; cân bằng định dạng gỡ được định dạng nhưng không gỡ được kích thước.
- *Vì sao đáng hỏi:* nó cho biết phép chia "generator chưa gặp" thực ra kiểm tra điều gì. Giữ generator ngoài train không có nghĩa là giữ kiểu lưu ngoài train: mọi ảnh giả đều "không phải JPEG 244 px", nên quy tắc đó đi theo sang mọi generator mới.
- *Giới hạn:* đây là bằng chứng về benchmark, chưa phải về detector.

**Câu hỏi 2. Trên cùng ảnh từ các generator chưa gặp, AUROC của detector DINOv3 đóng băng học từ file gốc thay đổi bao nhiêu khi hoán đổi lớp nào bị nén JPEG hoặc bị thu nhỏ, và còn bao nhiêu khi hai lớp qua cùng một phép xử lý?**
- *Thí nghiệm:* phép thử hoán đổi (mục 7), hai yếu tố: JPEG và kích thước.
- *Vì sao đáng hỏi:* giữ nguyên ảnh và generator, chỉ đổi cái file. Khoảng hoán đổi đo độ nhạy ròng của AUROC với yếu tố đang thử; ô cùng kiểu kiểm soát yếu tố đó (không phải mọi khác biệt về file). Ý tưởng xét mọi tổ hợp hai lớp đã có ở BIAS-ID với lối tắt tự cấy; ở đây nó được áp lên một lối tắt có sẵn của benchmark, trên generator chưa gặp.

**Câu hỏi 3. Nếu chỉ đổi liên hệ kích thước–nhãn khi huấn luyện, detector có bớt phụ thuộc vào phép hoán đổi mà vẫn giữ được AUROC ở các ô cùng kích thước không?**
- *Thí nghiệm:* can thiệp khi huấn luyện (mục 8), chỉ cho yếu tố kích thước.
- *Vì sao đáng hỏi:* nó cho biết phụ thuộc vào kích thước nằm ở dữ liệu (gỡ được bằng cách bỏ liên hệ khi huấn luyện) hay ở chính đặc trưng của backbone (không gỡ được bằng một bộ phân loại tuyến tính). Kết quả cho người dựng detector một đòn bẩy cụ thể.
- *Vì sao chỉ làm cho kích thước:* kiểm toán cho thấy kích thước là lối tắt mạnh nhất và còn lại sau khi cân bằng định dạng. Với JPEG, ảnh thật imdb_wiki đã là JPEG nên không bỏ được liên hệ ở phía ảnh thật (mục 3.4).

**Kết quả đáng chú ý nhất có thể xảy ra:** detector học từ file gốc có AUROC cao ở các ô cùng kiểu, nhưng AUROC dao động mạnh khi hoán đổi kích thước giữa hai lớp; detector học với liên hệ đã bị bỏ thu hẹp được khoảng đó mà vẫn giữ AUROC ở ô cùng kiểu. Khi ấy bài chỉ ra được cả khả năng phát hiện thật lẫn phần lợi thế do cách dựng benchmark, trên đúng các ảnh ấy.

### 6.3. Mô hình đe dọa

- Kẻ tấn công có ảnh mặt do AI tạo và kiểm soát được cách lưu file trước khi nộp: nén lại, đổi kích thước, đổi định dạng. Họ không biết trọng số hay ngưỡng của detector và không gửi thử được.
- Người dùng thật có thể nộp ảnh đã qua nhiều đường xử lý khác nhau (camera, ứng dụng nhắn tin, nén lại).
- Bên phòng thủ chốt ngưỡng sao cho từ chối 5% người thật trên val (BPCER 5%).

Hai ô của phép thử hoán đổi ứng với hai rủi ro này: ô "chỉ ảnh giả được xử lý theo kiểu của ảnh thật" là kịch bản tấn công; ô "chỉ ảnh thật được xử lý theo kiểu của ảnh giả" là kịch bản từ chối nhầm. Bài báo APCER và BPCER ở ngưỡng đã chốt cho các ô này như phân tích mô tả (mục 10).

---

## 7. Câu hỏi 2 — Phép thử hoán đổi

### 7.1. Detector được kiểm tra

**"Đầu gốc":** DINOv3 ViT-B/16 đóng băng, vector CLS ở đầu ra lớp cuối, cộng hồi quy logistic, huấn luyện trên **file gốc** của bốn nhóm train. Mỗi lượt chia có một đầu, tổng 6 đầu. Đây là dạng detector của các bài ở mục 5 và tương ứng nhánh Global của v1.
- Ảnh vào resize thẳng về 224×224 (bicubic, không cắt), chuẩn hóa màu theo cấu hình của model.
- Đặc trưng chuẩn hóa theo trung bình và độ lệch chuẩn của file gốc trong train.
- Hồi quy logistic: chuẩn hóa L2, C = 1 cố định (đề xuất), bộ giải lbfgs. Không chọn C trên val, để không có bước tinh chỉnh nào trong quy trình.

**"Phổ Fourier"** (đối chứng so sánh): phổ Fourier theo bán kính (192 số) cộng hồi quy logistic, huấn luyện trên file gốc như đầu gốc. Đặc trưng này gần như đọc thẳng kích thước gốc, nên chắc chắn dựa vào file. Nó cho biết phép thử có đủ nhạy để bắt một detector dựa vào file hay không (mục 7.5).

### 7.2. Ảnh dùng cho phép thử

**Ảnh giả:** bốn nguồn vốn là PNG 244 px, mỗi nguồn nằm trong một nhóm. Với các nguồn này, giữ 244 px không cần resize, nên phép thử sạch nhất.

| Nhóm | Nguồn PNG 244 | Số ảnh | Lượt chia mà nguồn này là test |
|---|---|---|---|
| 1 | commercial_tools | 809 | 1 |
| 2 | stylegan3 | 2.000 | 2 |
| 3 | StableDiffusion1.5 | 2.000 | 3 |
| 4 | StableDiffusion_Inpainting | 1.869 | 4 |

Mỗi ảnh giả được chấm bằng đầu của đúng lượt chia mà nhóm của nó là test, nên generator luôn là chưa gặp. Trong cả bốn lượt này, tập train vẫn chứa các nguồn PNG 244 khác, nên liên hệ "PNG 244 là ảnh giả" có mặt khi huấn luyện.

**Ảnh thật:**
- **FFHQ đăng ký trước** (1.000 ảnh): dùng cho cả hai yếu tố. Mỗi ảnh được chấm bằng cả bốn đầu của lượt 1–4.
- **Ảnh thật imdb_wiki thuộc nhóm test** của lượt 1–4: dùng để lặp lại phép thử cho yếu tố kích thước trên chính nguồn ảnh thật của benchmark. Không dùng cho yếu tố JPEG (mục 3.4).

Nhóm 5 và 6 không có nguồn PNG 244, nên lượt 5 và 6 không tham gia phép thử sạch. Lượt 5 là lượt phát triển (mục 11).

### 7.3. Hai yếu tố, mỗi yếu tố bốn ô

Mọi phép xử lý làm trên file, trước bước resize về 224 của model. Resize dùng Pillow, bicubic, có khử răng cưa.

**Yếu tố JPEG** (mọi ảnh ở 244 px):
- *Ảnh thật FFHQ:* bản PNG 244 (resize 1024 → 244, lưu PNG) và bản JPEG 244 (cùng ảnh 244 đó, lưu JPEG chất lượng 95, 4:2:0, baseline).
- *Ảnh giả:* bản PNG gốc và bản JPEG 244 (lưu JPEG chất lượng 95, 4:2:0, baseline từ chính file gốc).

| Ô | Ảnh thật | Ảnh giả | Vai trò |
|---|---|---|---|
| Cùng kiểu, PNG | PNG | PNG | Khả năng phát hiện khi không có nén |
| Cùng kiểu, JPEG | JPEG | JPEG | Khả năng phát hiện khi cả hai lớp bị nén |
| Theo chiều benchmark | JPEG | PNG | Như trong dữ liệu huấn luyện |
| Ngược chiều benchmark | PNG | JPEG | Ảnh giả được lưu như ảnh thật, ảnh thật được lưu như ảnh giả |

**Yếu tố kích thước** (mọi ảnh lưu PNG):
- *Ảnh thật FFHQ (nguồn chính):* bản 244 (resize 1024 → 244, lưu PNG) và bản 112 (resize **chính bản 244 đó** → 112, lưu PNG).
- *Ảnh giả:* bản 244 (file gốc) và bản 112 (resize 244 → 112, lưu PNG).
- Như vậy ở nguồn chính, hai lớp đi qua **cùng một bước 244 → 112**.
- *Ảnh thật imdb_wiki (kiểm tra lặp lại trên nguồn ảnh thật của benchmark):* bản 244 (file gốc, JPEG 244) và bản 112 (giải mã, resize 244 → 112, lưu PNG). Ảnh này mang lịch sử nén JPEG, và resize có thể biến đổi dấu nén cũ, nên kết quả trên imdb_wiki được đọc có điều kiện trên lịch sử đó.

| Ô | Ảnh thật | Ảnh giả | Vai trò |
|---|---|---|---|
| Cùng kiểu, 244 | 244 | 244 | Khả năng phát hiện ở kích thước gốc |
| Cùng kiểu, 112 | 112 | 112 | Khả năng phát hiện khi cả hai lớp mất chi tiết như nhau |
| Theo chiều benchmark | 244 | 112 | Trong dữ liệu huấn luyện, ảnh nhỏ (112, 160, 200) đều là ảnh giả |
| Ngược chiều benchmark | 112 | 244 | Ảnh thật nhỏ, ảnh giả giữ kích thước gốc |

Mức 112 px lấy từ nguồn nhỏ nhất của benchmark (DCFace). Trong train của lượt 1–4, mọi ảnh thật đều 244 px, còn tỷ lệ ảnh giả nhỏ hơn 244 px lần lượt là 43,3%, 51,2%, 47,6% và 28,1% (đếm từ manifest). Nhóm 5 (DCFace JPEG 112, MSG_STYLE_GAN PNG 160) nằm trong train ở lượt 1–3; ở lượt 4 nó là val, nên train của lượt 4 không có ảnh 112 px nào, chỉ có các nguồn 160 và 200 px. Liên hệ "ảnh nhỏ là ảnh giả" có mặt khi huấn luyện ở cả bốn lượt, với độ mạnh khác nhau.

Ô "cùng kiểu, PNG" của yếu tố JPEG và ô "cùng kiểu, 244" của yếu tố kích thước là một (với ảnh thật FFHQ), nên chỉ tính một lần.

### 7.4. Đại lượng

**Đại lượng chính — khoảng hoán đổi:** với mỗi yếu tố và mỗi nguồn ảnh giả, AUROC ở ô theo chiều benchmark trừ AUROC ở ô ngược chiều benchmark. Mỗi nhóm có đúng một nguồn PNG 244, nên giá trị của một nhóm là giá trị của nguồn đó. Giá trị tổng là trung bình của bốn nhóm.
- Khoảng hoán đổi dương nghĩa là AUROC cao hơn khi file theo chiều benchmark so với khi ngược chiều. Đây là **thay đổi AUROC khi xử lý ảnh**, chưa phải "phần hiệu năng đến từ lối tắt" (xem phần tách hai phía bên dưới).
- AUROC không phụ thuộc ngưỡng, nên khác biệt miền giữa FFHQ và imdb_wiki không làm lệch ngưỡng. Nội dung ảnh giữ nguyên qua bốn ô, nên khác biệt giữa các ô chỉ đến từ phép xử lý, gồm cả phần dấu vết sinh ảnh bị phép xử lý làm mất.

**Tách khoảng hoán đổi theo phía** (dùng lại đúng bốn ô, không cần ảnh mới). Gọi R là mức theo kiểu ảnh thật của benchmark (JPEG, 244) và F là mức theo kiểu ảnh giả (PNG, 112); A(x, y) là AUROC khi ảnh thật ở mức x và ảnh giả ở mức y.
- **Phía ảnh thật:** giữ nguyên bản ảnh giả, chỉ đổi bản ảnh thật: A(R, y) − A(F, y), tính ở cả y = F và y = R; báo hai giá trị và trung bình của chúng.
- **Phía ảnh giả:** giữ nguyên bản ảnh thật, chỉ đổi bản ảnh giả: A(x, F) − A(x, R), tính ở cả x = R và x = F.
- Khoảng hoán đổi bằng đúng tổng một hiệu phía ảnh thật và một hiệu phía ảnh giả: A(R, F) − A(F, R) = [A(R, F) − A(F, F)] + [A(F, F) − A(F, R)].
- Phía ảnh thật không lẫn với mất dấu vết sinh ảnh, vì ảnh thật không có dấu vết nào để mất. Phía ảnh giả gộp cả tác động của kiểu lưu lẫn mất dấu vết, và không tách được hai phần này.

**Đại lượng phụ, báo kèm:**
- AUROC ở hai ô cùng kiểu: khả năng phát hiện khi yếu tố được kiểm soát.
- **Độ dịch điểm trên ảnh thật:** với mỗi ảnh thật, logit "giả" của bản xử lý theo kiểu ảnh giả (PNG ở yếu tố JPEG, 112 ở yếu tố kích thước) trừ logit của bản theo kiểu ảnh thật. Ảnh thật không có dấu vết sinh ảnh nào để mất, nên độ dịch ở đây chỉ có thể do kiểu lưu. Báo trung bình, tỷ lệ ảnh có độ dịch dương, và số ảnh đổi quyết định ở ngưỡng đã chốt theo từng chiều.
- **Độ dịch điểm trên ảnh giả:** logit của bản theo kiểu ảnh thật (JPEG ở yếu tố JPEG, 244 ở yếu tố kích thước) trừ logit của bản theo kiểu ảnh giả (PNG, 112). Ở phía ảnh giả, độ dịch gộp cả phần do kiểu lưu lẫn phần dấu vết sinh ảnh bị phép xử lý xóa; báo để mô tả, không diễn giải riêng.
- Kết quả từng nhóm, cho đầu gốc và cho Phổ Fourier.

**Vì sao khoảng hoán đổi chưa đủ một mình:** khi ảnh giả bị nén hay thu nhỏ, nó có thể mất một phần dấu vết sinh ảnh. Nếu mất dấu vết làm điểm "giả" giảm, thì ở yếu tố JPEG (ảnh giả bị nén ở ô ngược chiều) nó có thể làm khoảng hoán đổi tăng, còn ở yếu tố kích thước (ảnh giả bị thu nhỏ ở ô theo chiều benchmark) nó có thể làm khoảng hoán đổi giảm. Đây là hai cơ chế có thể xảy ra, **không phải hai cận đã chứng minh**. AUROC cao ở ô cùng kiểu cũng không cho biết detector dựa vào tín hiệu nào, vì hai lớp có thể dịch điểm cùng chiều mà thứ tự vẫn giữ.

Vì vậy bài **không** quy "phần lớn khoảng hoán đổi" cho file. Phát biểu về file chỉ dựa vào phía ảnh thật (hiệu AUROC phía ảnh thật, độ dịch logit và số ảnh đổi quyết định trên ảnh thật), theo quy tắc ở mục 7.5.

### 7.5. Quy tắc kết luận

Với mỗi yếu tố, cho đầu gốc, xét theo thứ tự:
1. **dựa vào yếu tố này** nếu khoảng hoán đổi trung bình ≥ 0,05 AUROC, cận dưới khoảng tin cậy 95% > 0, và ít nhất 3/4 nhóm cùng dấu dương;
2. **dựa vào yếu tố này theo chiều ngược** nếu trung bình ≤ −0,05, cận trên khoảng 95% < 0, và ít nhất 3/4 nhóm cùng dấu âm (báo và diễn giải riêng);
3. nếu không, **chênh lệch ròng nhỏ** khi khoảng 90% nằm trọn trong (−0,05; +0,05);
4. còn lại là **chưa kết luận**.

**Phát biểu về phía ảnh thật:** chạy cùng quy tắc 1–4 cho hiệu phía ảnh thật (trung bình hai mức của ảnh giả). Chỉ khi hiệu này đạt nhánh 1 mới được viết "chỉ đổi kiểu lưu của ảnh thật, giữ nguyên ảnh giả, đã làm AUROC đổi X". Hiệu phía ảnh giả chỉ báo, không kết luận riêng.

**Cách đọc các ngưỡng:** 0,05 AUROC là mức chênh có ý nghĩa thực tế do nhóm chọn (lý do: với 809 ảnh giả commercial_tools và 1.000 ảnh FFHQ, nửa độ rộng khoảng 95% của một AUROC là khoảng 0,015 ở AUROC 0,90 và 0,023 ở AUROC 0,75 theo công thức Hanley–McNeil; 0,05 lớn gấp khoảng 2–3 lần mức dao động mẫu đó; xem `PREREGISTRATION.md`). Nhánh 1 yêu cầu **ước lượng điểm** đạt 0,05 và khoảng 95% không chứa 0, nên câu viết là "ước lượng X, khoảng 95% [a; b]", không viết "chắc chắn vượt 0,05". Nhánh 3 chỉ cho thấy **chênh lệch ròng nhỏ** trong phép thử này.

**Đối chứng so sánh:** chạy cùng quy tắc cho Phổ Fourier trên đúng các ô đó. Nếu đầu gốc ra "chênh lệch ròng nhỏ" ở một yếu tố mà Phổ Fourier không đạt nhánh 1 hoặc 2 ở yếu tố đó, phép thử chưa chứng tỏ được độ nhạy cho yếu tố này; khi đó kết luận "chênh lệch ròng nhỏ" chỉ được báo như mô tả.

**Cách viết:**
- Nếu ra nhánh 1: "trên bốn generator PNG 244 chưa gặp, AUROC của detector đổi X khi hoán đổi [yếu tố] giữa hai lớp". Không viết "detector học lối tắt từ dữ liệu train"; phép thử cho thấy quyết định phụ thuộc kiểu lưu, không cho thấy nguồn gốc của sự phụ thuộc (câu hỏi 3 mới đụng tới nguồn gốc).
- Nếu ra nhánh 3: "trong phép thử này, không thấy detector dựa vào [yếu tố] quá 0,05 AUROC". Không viết "detector không dùng lối tắt".
- Kết luận về cả hai yếu tố dựa trên FFHQ và bốn nguồn PNG 244. Với yếu tố kích thước, imdb_wiki là kiểm tra lặp lại: chạy cùng quy tắc và báo nhánh đạt được, nhưng không phải kết luận chính; nếu khác FFHQ, phải nói rõ và gắn với lịch sử nén của imdb_wiki.

---

## 8. Câu hỏi 3 — Can thiệp khi huấn luyện

### 8.1. Ý tưởng

Đầu gốc học trên dữ liệu mà ảnh nhỏ đều là ảnh giả. Để biết liên hệ đó có phải nguyên nhân của khoảng hoán đổi không, huấn luyện hai đầu trên **cùng ảnh và cùng các bản xử lý**, chỉ khác trọng số gán cho từng bản:
- một đầu **tạo** liên hệ kích thước–nhãn theo chiều của benchmark (ảnh nhỏ là ảnh giả), ở mức mạnh định trước;
- một đầu bỏ liên hệ đó.

Hai đầu chỉ khác nhau ở đúng một điều, nên khác biệt giữa chúng là tác động của liên hệ kích thước–nhãn khi huấn luyện.

### 8.2. Đặc tả

1. **Hai bản cho mỗi ảnh train,** cả thật lẫn giả, cùng một quy trình:
   - bản 244: nếu cạnh khác 244 thì resize về 244, lưu PNG (ảnh vốn là 244 thì dùng file gốc);
   - bản 112: resize về 112, lưu PNG.
2. **Ba đầu,** cùng đặc trưng (CLS lớp cuối), cùng chuẩn hóa (thống kê của hai bản trên train, trọng số như nhau), cùng C = 1, mỗi ảnh tổng trọng số bằng 1:

| Đầu | Ảnh thật | Ảnh giả | Vai trò |
|---|---|---|---|
| Đầu gốc | File gốc | File gốc | Như mục 7.1, làm mốc |
| Đầu tạo liên hệ | 0,9 cho bản 244, 0,1 cho bản 112 | 0,1 cho bản 244, 0,9 cho bản 112 | Tạo liên hệ "ảnh nhỏ là ảnh giả" ở mức mạnh (0,9/0,1), đối chứng có kiểm soát. Không nhằm tái tạo đúng tỷ lệ của benchmark (28–51% ảnh giả nhỏ tùy lượt); so với đầu gốc cho biết nó tái hiện hành vi của đầu gốc đến đâu |
| Đầu cân bằng | 0,5 / 0,5 | 0,5 / 0,5 | Kích thước không còn mang nhãn |

3. **Đánh giá:** cả ba đầu trên đúng bốn ô kích thước của mục 7.3. FFHQ là nguồn chính; imdb_wiki là kiểm tra lặp lại.

Lưu ý: ảnh giả gốc 160 hay 200 px khi lên bản 244 vẫn là ảnh phóng to, còn ảnh thật imdb_wiki vẫn mang dấu JPEG cũ. Phép can thiệp chỉ bỏ liên hệ ở **kích thước đầu ra**, không xóa lịch sử trước đó. Viết đúng như vậy.

### 8.3. Đại lượng và quy tắc kết luận

- **Đại lượng chính — mức giảm độ nhạy:** với mỗi nhóm, |khoảng hoán đổi kích thước của đầu tạo liên hệ| − |khoảng hoán đổi kích thước của đầu cân bằng|; lấy trung bình bốn nhóm. Dùng trị tuyệt đối để một khoảng hoán đổi **đảo dấu và lớn hơn** (ví dụ từ +0,08 thành −0,12) không bị tính là giảm phụ thuộc. Dấu của khoảng hoán đổi theo từng nhóm và từng đầu vẫn được báo.
- **Đại lượng giữ khả năng phát hiện:** trung bình AUROC hai ô cùng kiểu (244 và 112) của đầu cân bằng trừ của đầu tạo liên hệ, trung bình bốn nhóm.
- **Quy tắc** (trên FFHQ; imdb_wiki chạy cùng quy tắc làm kiểm tra lặp lại):
  1. **bỏ liên hệ làm giảm độ nhạy** nếu mức giảm độ nhạy ≥ 0,05, cận dưới khoảng 95% > 0, và ít nhất 3/4 nhóm dương;
  2. **gỡ được phụ thuộc** nếu đạt 1 và khoảng hoán đổi của đầu cân bằng đạt "chênh lệch ròng nhỏ" theo mục 7.5;
  3. **giữ được khả năng phát hiện** nếu cận dưới khoảng tin cậy 90% hai phía (tức khoảng 95% một phía) của đại lượng giữ khả năng phát hiện > −0,02. Nếu không đạt, chỉ báo mức giảm AUROC quan sát được kèm khoảng, không kết luận "giữ được".
- Báo thêm: đầu gốc so với đầu tạo liên hệ, độ dịch điểm trên ảnh thật cho cả ba đầu, hiệu phía ảnh thật và phía ảnh giả (mục 7.4) cho cả ba đầu, kết quả từng nhóm.

---

## 9. Thống kê chung

- **Bốn nhóm là các đơn vị được lấy trung bình** (mỗi nhóm một nguồn PNG 244), không phải bốn mẫu độc lập. Kết quả chính luôn gồm bốn giá trị, trung bình và số nhóm cùng dấu. Yêu cầu "ít nhất 3/4 nhóm cùng dấu" chỉ là tiêu chí nhất quán về dấu trên bốn nhóm cố định này: các đầu dùng chung dữ liệu huấn luyện và bốn nhóm dùng chung ảnh FFHQ.
- **Không dùng kiểm định đổi dấu hay p-value để kết luận.** Các lượt chia dùng chung nhóm train và luân phiên vai trò val/test, nên các nhóm không độc lập dưới giả thuyết không. Kết luận dựa trên ước lượng, khoảng tin cậy bootstrap và số nhóm cùng dấu, theo các ngưỡng đã ghi (0,05 AUROC cho khoảng hoán đổi, 0,02 cho giữ khả năng phát hiện).
- **Khoảng tin cậy:** bootstrap 2.000 lần, seed 2026, khoảng phân vị 95% và 90%.
  - Lấy mẫu riêng trong từng lớp.
  - Ảnh thật FFHQ lấy theo ảnh. Ảnh thật imdb_wiki lấy theo **cụm người** (mục 3.3).
  - Ảnh giả StableDiffusion1.5 và StableDiffusion_Inpainting lấy theo khóa ảnh nguồn Wikipedia; commercial_tools và stylegan3 lấy theo ảnh.
  - **Ghép cặp:** dùng cùng một bộ chỉ số cho mọi ô, mọi yếu tố và mọi đầu, để các hiệu số có khoảng đúng. Trung bình bốn nhóm được tính trong từng lần lấy mẫu.
  - Khoảng này mô tả độ bất định do mẫu ảnh với các đầu đã fit, không gồm dao động do chọn generator hay do chia nhóm.
- **Dòng độ nhạy:** mọi kết quả chính tính thêm một lần sau khi bỏ StableDiffusion_Inpainting (đã xem ở test v1; tức bỏ nhóm 4, còn ba nhóm và yêu cầu cùng dấu thành 3/3) và mọi ảnh còn lại trùng pilot v1 theo `image_id`. FFHQ không trùng v1. Các đầu không fit lại; phép lọc làm ở phần chấm điểm, rồi tính lại trung bình và bootstrap trên đúng ba nhóm còn lại. Dòng này đổi cùng lúc tập nguồn và tập ảnh, nên nếu kết luận đổi thì chỉ nói được kết quả nhạy với **phép lọc kết hợp** này.
- **FFHQ dùng chung cho bốn nhóm:** mỗi lần bootstrap lấy mẫu lại FFHQ một lần và dùng cho cả bốn nhóm, nên bốn giá trị theo nhóm không độc lập ở phía ảnh thật.
- **Phạm vi kết luận:** bốn generator PNG 244 với cách chia này, DINOv3 ViT-B/16 lớp cuối, hai yếu tố và các mức đã chọn (JPEG 95, 112 px). Không suy ra cho mọi generator hay mọi backbone.
- Số liệu để 3 chữ số thập phân.

---

## 10. Phân tích mô tả (định trước, không kết luận)

1. **Mẫu hình theo 14 generator trên file gốc:** AUROC của đầu gốc trên từng generator khi nó là test, đặt cạnh AUROC của cây metadata (mục 4.2). Câu hỏi mô tả: detector có kém đúng ở nơi kiểu lưu không mang nhãn (STYLEGAN) không. Một ngoại lệ không đủ để quy cơ chế; chỉ báo.
2. **Ô cùng kiểu 112 cho cả 14 generator:** AUROC của đầu gốc và đầu cân bằng khi mọi ảnh test (thật và giả) đều qua bản 112. Mô tả khả năng phát hiện khi kích thước được san bằng cho mọi nguồn, kể cả các nguồn không sạch.
3. **Điểm vận hành:** APCER và BPCER ở ngưỡng BPCER 5% đã chốt trên val (mục 10.1) cho từng ô của phép thử hoán đổi. Ô ngược chiều benchmark đọc theo mô hình đe dọa ở mục 6.3: ảnh giả lọt qua và ảnh thật bị từ chối.
4. **Lối tắt còn sót ở mức file:** chạy lại bộ phân loại metadata của kiểm toán trên file của từng ô, đọc theo |AUROC − 0,5|. Ở ô cùng kiểu, định dạng và kích thước đã giống nhau nhưng dung lượng file vẫn có thể khác.

### 10.1. Ngưỡng

Ở mỗi lượt, mỗi đầu có một ngưỡng: phân vị 95% của điểm "giả" trên ảnh thật val, sau đúng tiền xử lý mà đầu đó học (file gốc cho đầu gốc và Phổ Fourier, bản 244 cho hai đầu can thiệp). Điểm lớn hơn ngưỡng là "giả". Ngưỡng chỉ dùng cho phân tích mô tả và số ảnh đổi quyết định; đại lượng chính dùng AUROC.

---

## 11. Quy tắc dùng dữ liệu và khóa thiết kế

**Vấn đề của vòng xoay:** ở lượt k, nhóm k+1 làm val, nhưng nhóm k+1 lại là test của lượt k+1. Xem val của mọi lượt là đã thấy mọi nhóm trước khi thi.

**Quy tắc:**
- **Lượt phát triển là lượt 5** (test là nhóm 5, val là nhóm 6 gồm Palette và STARGAN). Lượt 5 và nhóm 6 không tham gia phép thử sạch. Mọi việc làm bằng tay chỉ được nhìn val của lượt này và tập FFHQ phát triển: kiểm tra pipeline xử lý ảnh, kiểm tra hồi quy logistic hội tụ, đo thời gian, chạy thử phép thử hoán đổi (với STARGAN, nguồn PNG 256 gần 244 nhất, như dữ liệu thử).
- **Lượt 1–4 và 6:** không ai xem điểm detector trên val hay test của các lượt này trước khi khóa bước hai.
- Trích đặc trưng của ảnh test và FFHQ đăng ký trước, trước giờ khóa, thì được, vì trích đặc trưng không cho ra điểm số. **Tính điểm, AUROC, APCER hay BPCER trên test và FFHQ đăng ký trước chỉ làm sau khi khóa bước hai, mỗi đầu và mỗi ô đúng một lần**, bằng script đã khóa.
- **Ảnh đã dùng ở v1:** 4.451 ảnh của thiết kế chính có mặt trong pilot v1 (mục 3.3). Không tập nào trong v2 được gọi là "test độc lập hoàn toàn"; mọi kết quả chính có dòng độ nhạy (mục 9).

**Khóa hai bước:**

| Bước | Thời điểm (đề xuất) | Khóa những gì |
|---|---|---|
| Một | Tối 04/12 | Câu hỏi, dữ liệu, hai tập FFHQ (sha256), manifest có cột cụm người (sha256), các bản xử lý và ô, ba đầu và C, đại lượng, quy tắc kết luận, thống kê, dòng độ nhạy, phân tích mô tả |
| Hai | Trưa 05/12 | Mã commit của script xử lý ảnh, trích đặc trưng và chấm điểm; phiên bản Pillow, libjpeg, transformers và trọng số; kết quả kiểm tra kỹ thuật trên lượt phát triển (mục 13); thời gian chạy đo được |

- Cả hai bước ghi vào `PREREGISTRATION.md`, kèm giờ khóa và mã commit. Khi khóa, commit cả tài liệu này.
- Nếu phải đổi gì sau khi khóa, ghi rõ thay đổi, lý do và thời điểm vào `PREREGISTRATION.md`. Phần bị đổi chuyển thành khám phá.
- Nếu nhóm chọn đăng ký trên OSF, Bảo nộp một hồ sơ cho các phân tích chính của v2 sau khóa bước một và trước lần chấm chính thức. Xem mục đăng ký OSF trong `PLAN.md` để biết cách nộp và ghi nhận thời điểm.

---

## 12. Đầu ra và bố cục bài

**Đầu ra:**
- **Điểm theo từng ảnh:** mỗi dòng là một ảnh, một bản xử lý, một đầu, một lượt, gồm logit và quyết định. Cần file này để tái tạo bootstrap ghép cặp.
- **`swap_cells.csv`:** mỗi dòng là một đầu, một yếu tố, một ô, một nguồn ảnh giả, một nguồn ảnh thật, gồm AUROC, khoảng tin cậy, APCER, BPCER, ngưỡng, số ảnh.
- Mọi con số trong bài sinh tự động từ các file này, không chép tay.

**Bảng và hình dự kiến (8 trang):**

| Phần | Số trang |
|---|---|
| Mở bài, đóng góp | 0,9 |
| Bài liên quan | 0,7 |
| Thiết lập và mô hình đe dọa | 1,2 |
| Câu hỏi 1: kiểm toán | 0,6 |
| Câu hỏi 2: phép thử hoán đổi | 2,0 |
| Câu hỏi 3: can thiệp khi huấn luyện | 1,3 |
| Thảo luận, giới hạn, kết luận | 1,3 |

- **Hình 1:** sơ đồ phép thử hoán đổi (bốn ô, một khuôn mặt minh họa).
- **Bảng 1:** kiểm toán metadata (đã có số).
- **Hình 2 (hình chính):** cho mỗi yếu tố, khoảng hoán đổi và **hiệu AUROC phía ảnh thật** theo bốn generator, cho đầu gốc và Phổ Fourier; kèm APCER và BPCER ở ngưỡng đã chốt cho các ô, và độ dịch điểm trên ảnh thật. AUROC đủ bốn ô để ở bảng phụ hoặc phụ lục.
- **Bảng 2:** **đầu gốc, đầu tạo liên hệ và đầu cân bằng đặt cạnh nhau** trên bốn ô kích thước (FFHQ; imdb_wiki là kiểm tra lặp lại). Độ giống nhau giữa đầu gốc và đầu tạo liên hệ cho biết can thiệp giải thích được hành vi ban đầu đến đâu.

---

## 13. Hạ tầng và tính toán

- **Máy chạy:** trích đặc trưng trên Kaggle RTX Pro 6000, không có internet. Code, trọng số DINOv3 và dữ liệu gắn sẵn dưới dạng dataset private. Huấn luyện hồi quy logistic và thống kê chạy trên đặc trưng đã lưu.
- **Dữ liệu trên Kaggle:** `dinhbaobao/aiface-v2-raw`, `dinhbaobao/aiface-v2-raw-extra` (AI-Face và imdb_wiki), `rahulbhalley/ffhq-1024x1024` (FFHQ), `dinhbaobao/facetrace-code` (code đã commit). Ảnh nằm trong zip; đọc theo thứ tự trong archive.
- **Số lượt ảnh qua DINOv3** (khoảng 122.000):
  - 47.356 file gốc;
  - 17.000 bản 244 cho các ảnh giả không phải PNG 244 (ảnh thật imdb_wiki và ảnh giả PNG 244 dùng lại đặc trưng của file gốc, vì bản PNG của chúng có cùng điểm ảnh);
  - 47.356 bản 112;
  - 6.678 bản JPEG 244 của bốn nguồn PNG 244;
  - 3.900 bản FFHQ (1.300 ảnh × PNG 244, JPEG 244, PNG 112).
- Phổ Fourier tính trong cùng lượt. Không cần CLIP-L, không cần biến thể ngẫu nhiên hay nhiều seed.
- **Số lần fit:** 3 đầu × 6 lượt, cộng 6 đầu Phổ Fourier, tổng 24.
- **Kiểm tra kỹ thuật trước khóa bước hai** (trên lượt phát triển và FFHQ phát triển):
  - bản PNG của một ảnh JPEG cho đúng các điểm ảnh của bản JPEG đã giải mã;
  - bản JPEG 244 có bảng lượng tử và lấy mẫu màu đúng như đặc tả; ghi phiên bản Pillow và libjpeg;
  - các bản 112 và 244 có kích thước đúng;
  - vector CLS lớp cuối khớp `last_hidden_state` của `src/models/dinov3.py`;
  - hồi quy logistic với C = 1 hội tụ;
  - đo thời gian giải mã, xử lý, trích đặc trưng và ghi trên 1–2% dữ liệu, rồi nhân lên.

---

## 14. Phân công và lịch

Tỷ trọng dự kiến tính trên cả triển khai, thí nghiệm và viết bài. Xem `PLAN.md` để theo dõi đầu ra và bàn giao.

| Người | Tỷ trọng | Phụ trách |
|---|---:|---|
| Bảo | 40% | Dữ liệu, các bản xử lý ảnh, trích đặc trưng, fit và chấm, khóa bước hai, bảng kiểm toán và tích hợp bản nháp |
| Linh | 30% | Thống kê AUROC và bootstrap ghép cặp, phân tích phép hoán đổi và can thiệp, hình và bảng kết quả chính |
| Nguyên | 30% | Điểm vận hành, kiểm tra điểm và ghép kết quả, hướng dẫn tái lập, mô hình đe dọa và bài liên quan |
| Mentor | | Duyệt thiết kế, đọc bản nháp |

| Ngày | Việc |
|---|---|
| 04/12 | Nhóm duyệt thiết kế. Thêm cột cụm người vào manifest, tạo hai tập FFHQ, ghi sha256. Code các bản xử lý. **Khóa bước một tối 04/12.** Chạy thử 1–2% trên RTX offline |
| Sáng 05/12 | Kernel trích đặc trưng toàn bộ. Kiểm tra kỹ thuật trên lượt phát triển |
| Trưa 05/12 | **Khóa bước hai.** Chạy chấm điểm một lần cho mọi đầu và mọi ô |
| 06/12 | Bảng và hình từ file đầu ra. Dừng thí nghiệm 23:59 |
| 03–06/12 | Viết song song: mở bài, bài liên quan, thiết lập, kiểm toán (không phụ thuộc kết quả mới) |
| 07–09/12 | Gửi mentor tối 07/12, sửa theo góp ý, rà ẩn danh, nộp trước 12:00 ngày 09/12 |

**Nếu thiếu giờ:** cắt theo thứ tự: phân tích mô tả 2 và 4 (mục 10), rồi phần lặp lại trên imdb_wiki của câu hỏi 3. Giữ nguyên câu hỏi 2 cho cả hai yếu tố.

---

## 15. Các phương án đã cân nhắc và không chọn

| Phương án | Vì sao không chọn |
|---|---|
| Thiết kế năm bước của bản 02/12, có phép chiếu xóa hướng xử lý | Quá rộng cho 8 trang (ba kiểm định, bốn điều kiện, bảy detector, nhiều ablation). Phép chiếu chỉ có sáu nhóm để kiểm định, dễ ra chưa kết luận, và so hai quy trình tự chọn cấu hình chứ không cô lập được phép chiếu |
| Đo rủi ro an ninh: ảnh giả lưu lại, ảnh thật bị từ chối, cổng chuẩn hóa | An toàn nhưng gần các bài đã có (Grommelt, BIAS-ID, "Real Images, Fake Verdicts"); kết quả phụ thuộc vào việc APCER có tăng không. Phần an ninh được giữ dưới dạng hai ô ngược chiều của phép thử hoán đổi |
| Cổng chuẩn hóa mọi file đầu vào | Chỉ trả lời câu hỏi hẹp "lịch sử resize có sót lại không", không trả lời detector dựa vào gì |
| Hoán đổi JPEG với ảnh thật imdb_wiki | Ảnh imdb_wiki đã là JPEG; lưu PNG không đổi điểm ảnh nào, nên không phải một phép can thiệp. Thay bằng FFHQ |
| Hoán đổi trên cả 14 generator | Các nguồn không phải 244 px phải resize mới đưa về cùng kích thước, lẫn mất dấu vết với lối tắt. Chỉ giữ bốn nguồn PNG 244 cho phép thử sạch; 14 generator ở phân tích mô tả |
| Huấn luyện trên kiểu lưu rút ngẫu nhiên trong bảy kiểu của benchmark | Lịch sử trước đó vẫn khác theo nguồn; không có đối chứng cùng ảnh. Thay bằng hai đầu cùng ảnh, chỉ khác trọng số (mục 8) |
| Phân tích fairness theo thành phần nguồn (AI-Face là benchmark fairness) | Ý tưởng mạnh nhưng là một câu hỏi và một bài khác; bằng chứng chỉ là quan sát. Để cho bài sau |
| Đánh giá lại 12 checkpoint baseline của AI-Face | Phải truy cập và tái lập được số gốc trước; không kịp |
| Tấn công chuyển giao qua detector thay thế | Độ mới thấp, tốn thời gian |
| CLIP-L, DINOv3 ViT-L, nhiều lớp | Thêm một trục phân tích; kết luận giới hạn ở DINOv3 ViT-B/16 lớp cuối. Ghi vào giới hạn |
| Kiểm định đổi dấu trên các lượt chia | Các lượt chia không độc lập, p không đáng tin (xem nhận xét của GPT ngày 04/12) |

---

## 16. Rủi ro và giới hạn

| Rủi ro | Cách xử lý |
|---|---|
| Phép thử sạch chỉ có bốn generator, mỗi nhóm một | Báo đủ bốn giá trị; phạm vi kết luận ghi rõ. 14 generator ở phân tích mô tả |
| Ở ô ngược chiều, ảnh giả mất một phần dấu vết sinh ảnh khi bị nén hay thu nhỏ | Báo hai ô cùng kiểu và độ dịch điểm trên ảnh thật (ảnh thật không có dấu vết để mất) |
| FFHQ khác imdb_wiki về nội dung | Dùng AUROC (không phụ thuộc ngưỡng); nội dung giữ nguyên qua các ô; lặp lại yếu tố kích thước trên imdb_wiki |
| Kết quả về JPEG chỉ có trên FFHQ | Ghi rõ điều kiện; không suy rộng |
| Đầu gốc ra "chênh lệch ròng nhỏ" | Có giá trị nếu Phổ Fourier đạt trên cùng ô (mục 7.5): bằng chứng ủng hộ các bài về độ bền của foundation model |
| Can thiệp khi huấn luyện chỉ bỏ liên hệ ở kích thước đầu ra | Viết đúng phạm vi; lịch sử resize trước đó vẫn còn |
| Bootstrap theo `identity` có thể tách các ảnh đã gộp bằng pHash | Đã sửa: cột `person_cluster` trong manifest (mục 3.3) |
| Phải trích đặc trưng lại vì lỗi pipeline hay codec trên Kaggle | Chạy thử 1–2% từ đầu đến cuối, kiểm tra kỹ thuật ở mục 13 |
| Tính mới bị trùng với BIAS-ID, Grommelt hay "Real Images, Fake Verdicts" | Đã thu hẹp phần nhận đóng góp (mục 1.4, 5). Đã đọc trang OpenReview của "Real Images, Fake Verdicts": không trùng thiết kế; nên đọc thêm PDF trước khi nộp |
| Chỉ một backbone cỡ ViT-B | Câu hỏi là về cách đánh giá, không đua cỡ model; ghi vào giới hạn |

---

## 17. Quyết định trước khi khóa bước một

Bảo chịu trách nhiệm thiết kế và đã quyết ngày 04/12: chọn hướng "khuôn mặt hay cái file?", giữ nguyên mọi giá trị đề xuất, lấy lý do về độ chính xác đo cho ngưỡng 0,05, khóa bước một tối 04/12. Chi tiết ở `PREREGISTRATION.md`, mục "Quyết định trước khi khóa bước một". Dữ liệu (cột `person_cluster`, hai danh sách FFHQ) đã xong.

Còn lại trước khi nộp, không chặn việc khóa: đã đọc trang OpenReview của "Real Images, Fake Verdicts" ngày 04/12 và không thấy trùng thiết kế; nên đọc thêm PDF toàn văn và bài Stay-Positive (mục 5).

---

## 18. Bài liên quan cần đọc (nhóm tự xác minh trước khi trích dẫn)

| Bài | Mã arXiv | Liên quan |
|---|---|---|
| Grommelt và cộng sự, "Fake or JPEG? Revealing Common Biases in Generated Image Detection Datasets" | 2403.17608 | Thiên lệch JPEG và kích thước; FFHQ làm ảnh thật chưa nén; huấn luyện lại có ràng buộc |
| "BIAS-ID: A Framework for Analyzing Transformation Biases in AI-Generated Image Detectors" | 2605.31153 | Độ dịch điểm; liên hệ JPEG–nhãn theo hai chiều |
| Muñoz-Haro và cộng sự, "Forensic Twins" | 2609.31514 | Phụ lục 7: kích thước ảnh là lối tắt; cắt giữa không resize |
| "Real Images, Fake Verdicts: When Detectors Fail on Fake-Looking Photos" | OpenReview `mOTHJE79Be` | Lịch sử xử lý của ảnh thật làm tăng báo giả; mẫu âm khó khi huấn luyện; đã đọc trang OpenReview, **chưa đọc PDF** |
| Rajan, Lee, "Stay-Positive: A Case for Ignoring Real Image Features in Fake Image Detection" | 2502.07778 | Detector học đặc trưng của ảnh thật; khung cho phía ảnh thật của phép thử. **Chưa đọc** |
| Rajan và cộng sự, "Aligned Datasets Improve Detection of Latent Diffusion-Generated Images" (ICLR 2025) | — | Thiên lệch do khác độ phân giải giữa hai lớp |
| Guillaro và cộng sự, "A Bias-Free Training Paradigm for More General AI-Generated Image Detection" (CVPR 2025) | — | Căn chỉnh ảnh thật–giả khi huấn luyện |
| Huang và cộng sự, "Rethinking Cross-Generator Image Forgery Detection through DINOv3" | 2511.22471 | DINOv3 đóng băng tổng quát tốt |
| Zhou và cộng sự, "Simplicity Prevails" | 2602.01738 | DINOv3 cộng bộ phân loại tuyến tính trên GenImage gốc |
| Cozzolino, Poggi, Verdoliva, "Understanding Why Foundation Models Work for Diffusion-Generated Image Detection" | 2608.12155 | Độ bền với mã hóa; dữ liệu đã khử thiên lệch |
| Choi và cộng sự, "Anchor-Regularized Adaptation" (ARA) | 2608.15196 | Tổng quát dù học trên dữ liệu chưa căn chỉnh |
| Pagon và cộng sự, "What Do Deepfake Benchmarks Measure?" | 2606.26384 | Kiểm toán benchmark bằng bộ phân loại tuyến tính |
| Delibasoglu, "Cross-Domain Generalization Limits of Vision Foundation Models in Facial Deepfake Detection" | 2605.24965 | Độ phân giải thấp và ảnh mặt chỉnh sửa |
| Lin và cộng sự, "AI-Face" (CVPR 2025) | 2406.00783, kho `Purdue-M2/AI-Face-FairnessBench` | Bộ dữ liệu chính; đã thử JPEG và hậu xử lý khác |
| Nadeau, Bengio, "Inference for the Generalization Error" (2003); Bengio, Grandvalet, "No Unbiased Estimator of the Variance of K-Fold Cross-Validation" (JMLR 2004) | — | Vì sao không dùng p trên các lượt chia |

---

## 19. Nhật ký thay đổi

### 19.1. So với bản 02/12

| Nội dung | Bản 02/12 | Bản 04/12 | Lý do |
|---|---|---|---|
| Câu hỏi trung tâm | Năm bước: file lộ nhãn, detector có dùng, kẻ tấn công lợi dụng, đánh giá lại, cách sửa | Khuôn mặt hay cái file: ba câu hỏi nối nhau | Một câu chuyện, câu hỏi thách thức nhận định về foundation model |
| Phép thử chính | Đối chứng ảnh thật FFHQ (bản gốc PNG 1024 so với JPEG 244) và ngụy trang ảnh giả | Phép thử hoán đổi trên cùng ảnh, hai yếu tố, bốn ô | Bản gốc PNG 1024 gộp resize với JPEG; quy tắc cũ chỉ xét một chiều |
| Phương pháp | Phép chiếu xóa hướng xử lý | Bỏ; thay bằng can thiệp có kiểm soát khi huấn luyện | Không cô lập được phép chiếu; sáu nhóm quá ít |
| Detector | Bảy detector, CLIP-L, checkpoint công khai | Ba đầu DINOv3 cùng đặc trưng, Phổ Fourier làm đối chứng | Gọn cho 8 trang |
| Chọn cấu hình | Lưới tập lớp × k × C trên val từng lượt | C = 1 cố định | Không còn bước tinh chỉnh |
| Điều kiện test | Gốc, đồng nhất hóa, hai chuỗi xử lý chưa gặp, ngụy trang | Bốn ô cho mỗi yếu tố | Mỗi ô đổi đúng một thứ |
| Thống kê | Kiểm định đổi dấu, p xấp xỉ | Ước lượng, bootstrap, số nhóm cùng dấu; không dùng p | Các lượt chia không độc lập |
| Bootstrap | Theo cột `identity` | Theo cụm người đã gộp bằng pHash | Cột `identity` có thể tách các ảnh đã gộp |
| Tập FFHQ | Ba tập (phát triển, đăng ký trước, probe) | Hai tập; bỏ probe | Không còn chọn tham số chuẩn hóa |
| Tính toán | Khoảng 880.000 lượt ảnh, khoảng 860 lần fit | Khoảng 122.000 lượt ảnh, 24 lần fit | Bỏ biến thể ngẫu nhiên, seed, CLIP-L |
| Lịch | Khóa bước hai trưa 04/12 | Khóa bước một tối 04/12, bước hai trưa 05/12 | Đổi hướng ngày 04/12 |

### 19.2. Sửa theo nhận xét ngày 04/12 (trước khi khóa)

| Điểm | Sửa |
|---|---|
| Diễn giải khoảng hoán đổi | Bỏ câu "phần lớn khoảng hoán đổi là do file". Thêm phép tách khoảng hoán đổi thành phía ảnh thật và phía ảnh giả; phát biểu về file chỉ dựa vào phía ảnh thật (mục 7.4–7.5) |
| Đơn vị suy luận | Bốn nhóm là đơn vị lấy trung bình; 3/4 chỉ là tiêu chí nhất quán về dấu (mục 9) |
| Dòng độ nhạy | Ghi rõ không fit lại, tính lại trên ba nhóm, và chỉ nói được về phép lọc kết hợp (mục 9) |
| Đầu "theo benchmark" | Đổi tên thành đầu tạo liên hệ; ghi tỷ lệ ảnh giả nhỏ thật của từng lượt; sửa câu sai rằng nhóm 5 nằm trong train ở cả bốn lượt (mục 7.3, 8.2) |
| Ngưỡng 0,05 | Ghi rõ là ước lượng điểm; nhánh "không đáng kể" đổi tên thành "chênh lệch ròng nhỏ"; nhóm cần viết lý do |
| FFHQ 112 px | Tạo từ chính bản 244, để hai lớp cùng đi qua bước 244 → 112. FFHQ là nguồn chính của yếu tố kích thước; imdb_wiki là kiểm tra lặp lại |
| Quy tắc giảm phụ thuộc | Dùng trị tuyệt đối của khoảng hoán đổi, để khoảng đảo dấu và lớn hơn không bị tính là giảm (mục 8.3) |
| Quy tắc giữ khả năng phát hiện | Yêu cầu cận dưới khoảng 95% một phía > −0,02, thay cho ước lượng điểm (mục 8.3) |

### 19.3. Đọc lại bài liên quan ngày 04/12

| Bài | Phát hiện | Sửa |
|---|---|---|
| Grommelt, "Fake or JPEG?" | Mục 4.2 có can thiệp kích thước (chọn ảnh thật cùng cỡ); tài liệu ghi sai là "không can thiệp" | Sửa mục 5; nêu khác biệt: bài v2 giữ nguyên ảnh, chỉ đổi trọng số |
| BIAS-ID | Hình 1 đã có bảng độ chính xác theo mọi tổ hợp mức JPEG của hai lớp | Bỏ việc nhận phép thử hoán đổi là cách đánh giá mới (mục 1.4, 6.2) |
| "Real Images, Fake Verdicts" | Xử lý chỉ ảnh thật trên COCO làm tăng báo giả; probe DINOv2 cũng báo giả nhiều trên ảnh FLORIDA (phép đo riêng); đã đọc trang OpenReview, không có thiết kế hai lớp hay can thiệp vào liên hệ kiểu lưu–nhãn | Bỏ việc nhận phát hiện này; thêm vào việc cần làm trước khi nộp |
