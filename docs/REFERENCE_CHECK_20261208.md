# Kiểm tra nguồn tài liệu và rà soát ẩn danh (08/12/2026)

- **Ngày thực hiện:** 08/12/2026
- **Nhánh đối chiếu:** `nguyen-0812` (tách từ `origin/bao` tại commit `398b6f8`)
- **Phạm vi công việc:**
  1. Đọc và xác minh 8 nguồn tài liệu mới thêm vào `paper/references.bib` ngày 08/12/2026.
  2. Trả lời 3 câu hỏi chuyên sâu về quy trình đánh giá của Wang et al. (2020), Corvi et al. (2023), ENISA (2022) và CEN/TS 18099:2024.
  3. Rà soát ẩn danh trên `paper/main.pdf` (bản dựng cục bộ 24 trang, không theo dõi trong Git, biên dịch từ mã nguồn trên `nguyen-0812`), `paper/supplement.pdf` (4 trang, có theo dõi trong Git), các hình nhúng, mã nguồn `.tex`/`.bib` và liên kết OSF ẩn danh.
- **Nguyên tắc xác minh:** Với 5 bài báo học thuật và báo cáo ENISA 2022, toàn văn PDF công khai đã được tải và đọc trực tiếp. Với hai tiêu chuẩn có tường thu phí (`ISO/IEC 30107-3:2023` và `CEN/TS 18099:2024`), chỉ đọc phần mục lục/Scope công khai tại cơ quan tiêu chuẩn hóa thành viên ISO/CEN (`evs.ee`), không vượt tường thu phí và đánh dấu rõ **`Chỉ đọc được abstract/preview`**.

---

## Phần 1: Kiểm tra 8 nguồn tài liệu mới thêm (08/12/2026)

### Bảng tóm tắt kết quả đối chiếu

| Nguồn (`citekey`) | Mức truy cập đã xác minh | Vị trí gốc (`origin/bao` `398b6f8`) | Vị trí sau sửa (`nguyen-0812`) | Kết luận | Hành động xử lý |
| --- | --- | --- | --- | --- | --- |
| `carlini2020evading` | Toàn văn PDF (CVF OpenAccess + arXiv) | `paper/sections/related.tex:39-42` | `paper/sections/related.tex:39-42` | **Đúng** | Giữ nguyên câu trích trong `related.tex`. |
| `hussain2021adversarial` | Toàn văn PDF (CVF OpenAccess + arXiv) | `paper/sections/related.tex:39-40` | `paper/sections/related.tex:39-40` | **Đúng** | Giữ nguyên câu trích trong `related.tex`. |
| `stamm2011antiforensics` | Toàn văn PDF (bản công khai UMD) | `paper/sections/related.tex:42-43` | `paper/sections/related.tex:42-43` | **Đúng** | Giữ nguyên câu trích trong `related.tex`. |
| `wang2020cnn` | Toàn văn PDF (CVF OpenAccess + arXiv gồm phụ lục) | `paper/sections/related.tex:44-46` | `paper/sections/related.tex:44-46` | **Đúng** | Giữ nguyên câu trích trong `related.tex`. |
| `corvi2023detection` | Toàn văn PDF (arXiv `2211.00680v1`) + metadata CrossRef ICASSP 2023 | `paper/sections/related.tex:44-46` | `paper/sections/related.tex:44-46` | **Đúng** | Giữ nguyên câu trích trong `related.tex`. |
| `iso30107part3` | **Chỉ đọc được abstract/preview** (Scope công khai trên `evs.ee`) | `paper/sections/threat.tex:7-10` | `paper/sections/threat.tex:7-10` | **Đúng một phần** | Đã sửa tại `paper/sections/threat.tex:7-10`: giải thích đầy đủ viết tắt `APCER`/`BPCER` và nêu rõ áp dụng cho file ảnh tải lên thay vì trình diễn vật lý trước cảm biến. |
| `cen18099` | **Chỉ đọc được abstract/preview** (Scope công khai trên `evs.ee`) | `paper/sections/threat.tex:11-13` | `paper/sections/threat.tex:13-15` | **Đúng một phần** | Đã sửa tại `paper/sections/threat.tex:13-15`: thu hẹp sang bộ phát hiện mức ảnh/khung hình và dùng cụm *similar setting* + *injects synthetic media*. |
| `enisa2022remote` | Toàn văn PDF (59 trang, `enisa.europa.eu`, v1.1) | `paper/sections/threat.tex:11-13` | `paper/sections/threat.tex:13-15` | **Đúng một phần** | Đã sửa tại `paper/sections/threat.tex:13-15` cùng với `cen18099` để không đánh đồng toàn bộ quy trình eKYC với bộ lọc ảnh đơn lẻ. |

---

### Đối chiếu chi tiết từng nguồn

#### 1. `carlini2020evading` — Carlini & Farid (CVPRW 2020)

- **Mức truy cập đã xác minh:** Toàn văn PDF — CVF OpenAccess (`https://openaccess.thecvf.com/content_CVPRW_2020/papers/w39/Carlini_Evading_Deepfake-Image_Detectors_With_White-_and_Black-Box_Attacks_CVPRW_2020_paper.pdf`, 10 trang) và đối chiếu thêm bản arXiv (`https://arxiv.org/pdf/2004.00622`, 10 trang).
- **Câu đang trích trong bài (`origin/bao` `398b6f8` và `nguyen-0812`: `paper/sections/related.tex:39-42`):**
  > `Adversarial perturbations evade deepfake detectors in white- and black-box settings~\cite{carlini2020evading,hussain2021adversarial}; Carlini and Farid also cause genuine images to be classified as fake, and motivate detection with the screening of profile photos.`
- **Kết luận:** **Đúng** trên cả ba ý:
  1. *Né tránh detector trong thiết lập hộp trắng và hộp đen:* Mục 3 (PDF trang 3–6 / IEEE trang 2806–2809) trình bày bốn tấn công hộp trắng (tối thiểu hóa $\ell_2$/$\ell_0$, tối đa hóa loss, universal patch 1% diện tích, và tấn công trong không gian ẩn của StyleGAN), làm giảm AUC của Wang et al. từ 0,95–0,99 xuống 0,0005–0,17. Mục 4 (PDF trang 6–7 / IEEE trang 2809–2810, Hình 3(d)) xây dựng tấn công chuyển giao hộp đen từ mô hình thay thế ResNet-18 sang ResNet-50 của Wang et al., kéo AUC từ 0,96 xuống 0,22 mà không cần truy cập mô hình đích.
  2. *Làm ảnh thật bị gắn nhãn giả:* Mục 3.1 (đoạn *Reverse attack*, PDF trang 5 / IEEE trang 2808) và Hình 2(b) (PDF trang 4 / IEEE trang 2807) chỉ ra nhiễu $\ell_0$ hộp trắng làm 50% ảnh thật bị phân loại nhầm thành ảnh giả khi đảo bit thấp nhất của dưới 7% điểm ảnh.
  3. *Động lực từ sàng lọc ảnh hồ sơ (profile photos):* Tóm tắt (trang 1), Mục 1 và Hình 1 (trang 1–2) mở đầu bằng tài khoản Twitter giả dùng ảnh đại diện sinh bằng StyleGAN2; Mục 4 (trang 6) nhắc mạng xã hội và ứng dụng hẹn hò; Mục 5 (PDF trang 7 / IEEE trang 2810) nêu ví dụ Twitter triển khai bộ phân loại pháp y để kiểm tra ảnh hồ sơ tải lên.
- **Trích dẫn nguyên văn (< 15 từ):**
  - `"cause real images to be misclassified as fake"` (8 từ — Mục 3.1, *Reverse attack*, PDF trang 5 / IEEE trang 2808).
  - `"a black-box attack that, with no access to the target classifier"` (11 từ — Tóm tắt, PDF trang 1 / IEEE trang 2804).
  - `"using a forensic classifier to scan portrait photos for synthetically-generated content"` (11 từ — Mục 5, *Motivating the Rules*, PDF trang 7 / IEEE trang 2810).
- **Xử lý:** Giữ nguyên câu trích trong `paper/sections/related.tex:39-42`.

#### 2. `hussain2021adversarial` — Hussain et al. (WACV 2021)

- **Mức truy cập đã xác minh:** Toàn văn PDF — CVF OpenAccess (`https://openaccess.thecvf.com/content/WACV2021/papers/Hussain_Adversarial_Deepfakes_Evaluating_Vulnerability_of_Deepfake_Detectors_to_Adversarial_Examples_WACV_2021_paper.pdf`, 10 trang; phân trang kỷ yếu chính thức IEEE Xplore/CrossRef khớp `paper/references.bib:170-176` là `3347--3356`, bản PDF CVF OpenAccess in `3348--3357`, lệch +1 trang) và bản arXiv (`https://arxiv.org/pdf/2002.12749`, 10 trang).
- **Câu đang trích trong bài (`origin/bao` `398b6f8` và `nguyen-0812`: `paper/sections/related.tex:39-40`):**
  > `Adversarial perturbations evade deepfake detectors in white- and black-box settings~\cite{carlini2020evading,hussain2021adversarial};`
- **Kết luận:** **Đúng.** Bài báo đánh giá tấn công đối kháng vào detector video deepfake (XceptionNet, MesoNet theo từng khung hình và 3D-EfficientNet trên chuỗi 7 khung hình) trên FaceForensics++ HQ (4 phương pháp: DeepFakes, Face2Face, FaceSwap, NeuralTextures; Mục 4, PDF trang 5–6 / CVF trang in 3352–3353, tương ứng IEEE 3351–3352) và DFDC (200 video giả; Mục 5, PDF trang 8 / CVF trang in 3355, tương ứng IEEE 3354), theo chiều giả → thật:
  - *Hộp trắng:* I-FGSM ràng buộc $L_\infty$ ($\epsilon = 16/255$) kết hợp Expectation over Transforms (EoT) sống sót qua nén MJPEG và H.264 (Mục 3.3–3.4 và 4.1, Bảng 2, 4, 5, Hình 4).
  - *Hộp đen:* Tấn công dựa trên truy vấn xác suất bằng Natural Evolutionary Strategies (NES; Mục 3.5–3.6 và 4.2, Bảng 6–8), đạt tỉ lệ thành công 96,19%/83,94% (không nén/nén) trên XceptionNet và 88,21%/51,02% trên 3D-CNN.
  - Câu trích trong `related.tex` tách riêng phần chiều thật → giả chỉ gán cho Carlini & Farid nên hoàn toàn chính xác.
- **Trích dẫn nguyên văn (< 15 từ):**
  - `"white-box and black-box attack scenarios that can fool DNN based Deepfake detectors"` (12 từ — Tóm tắt, PDF trang 1 / CVF trang in 3348, tương ứng IEEE 3347).
- **Xử lý:** Giữ nguyên câu trích trong `paper/sections/related.tex:39-40`.

#### 3. `stamm2011antiforensics` — Stamm & Liu (IEEE TIFS 2011)

- **Mức truy cập đã xác minh:** Toàn văn PDF — bản công khai do nhóm nghiên cứu lưu tại Đại học Maryland (`http://sig.umd.edu/publications/Stamm_TIFS_201109.pdf`, 16 trang, IEEE trang 1050–1065).
- **Câu đang trích trong bài (`origin/bao` `398b6f8` và `nguyen-0812`: `paper/sections/related.tex:42-43`):**
  > `Anti-forensic processing can hide compression traces from forensic analysis~\cite{stamm2011antiforensics}.`
- **Kết luận:** **Đúng.** Mục II–V (trang 1051–1058) đề xuất khung xử lý phản pháp y cộng nhiễu dither vào hệ số lượng tử hóa DCT (JPEG) và DWT (JPEG 2000, SPIHT) kèm khử khối phản pháp y để xóa dấu vết thống kê khối 8×8. Thực nghiệm trên 1.338 ảnh UCID (Mục VI–VII, trang 1058–1063) đánh lừa 100% bộ phát hiện nén JPEG của Fan & de Queiroz (ở Q = 90, 70, 50) và 98,2% bộ phát hiện nén wavelet của Lin et al., đồng thời che giấu nén kép và giả mạo nguồn máy ảnh. Ý đối lập ngay sau đó (`related.tex:43-44`: kẻ tấn công của chúng ta chỉ cần chọn phép lưu thông thường, không cần xử lý phản pháp y chuyên biệt) hoàn toàn khớp.
- **Trích dẫn nguyên văn (< 15 từ):**
  - `"removing forensically detectable traces of image compression"` (7 từ — Tóm tắt, PDF trang 1 / IEEE trang 1050).
- **Xử lý:** Giữ nguyên câu trích trong `paper/sections/related.tex:42-43`.

#### 4. `wang2020cnn` — Wang et al. (CVPR 2020)

- **Mức truy cập đã xác minh:** Toàn văn PDF — CVF OpenAccess (`https://openaccess.thecvf.com/content_CVPR_2020/papers/Wang_CNN-Generated_Images_Are_Surprisingly_Easy_to_Spot..._for_Now_CVPR_2020_paper.pdf`, 10 trang; phân trang kỷ yếu chính thức IEEE Xplore/CrossRef khớp `paper/references.bib:188-194` là `8692--8701`, bản PDF CVF OpenAccess in `8695--8704`, lệch +3 trang) và bản arXiv có Phụ lục (`https://arxiv.org/pdf/1912.11035`, 13 trang).
- **Câu đang trích trong bài (`origin/bao` `398b6f8` và `nguyen-0812`: `paper/sections/related.tex:44-46`):**
  > `Robustness evaluations compress or resize test images~\cite{wang2020cnn,corvi2023detection} and report the loss of detection, but do not cross storage between the classes.`
- **Kết luận:** **Đúng.** Mục 4.2 (*Effect of data augmentation* / *Augmentation improves robustness*, Hình 5, PDF trang 6 / CVF trang in 8700, tương ứng IEEE 8697) nén JPEG (chất lượng 100 xuống 30) và làm mờ Gaussian ($\sigma \in [0, 4]$, mô phỏng tái lấy mẫu) trên cả ảnh thật và ảnh giả khi kiểm thử rồi báo cáo mức suy giảm AP; Phụ lục A.7 (bản arXiv, trang 12) thử thu nhỏ trực tiếp về 256 px trên bộ 1.000 thật + 1.000 giả từ `whichfaceisreal.com`. Không có phép hoán đổi kiểu lưu chéo giữa hai lớp. (Chi tiết xem Phần 2, Câu 1.)
- **Trích dẫn nguyên văn (< 15 từ):**
  - `"we blurred (simulating resampling) and JPEG-compressed the real and fake images"` (11 từ — Mục 4.2, *Augmentation improves robustness*, PDF trang 6 / CVF trang in 8700, tương ứng IEEE 8697).
- **Xử lý:** Giữ nguyên câu trích trong `paper/sections/related.tex:44-46`.

#### 5. `corvi2023detection` — Corvi et al. (ICASSP 2023)

- **Mức truy cập đã xác minh:** Toàn văn PDF — bản arXiv (`https://arxiv.org/pdf/2211.00680`, phiên bản `v1`, 6 trang định dạng 2 cột ICASSP) và xác minh metadata xuất bản ICASSP 2023 qua CrossRef (`10.1109/ICASSP49357.2023.10095167`, trang 1–5).
- **Câu đang trích trong bài (`origin/bao` `398b6f8` và `nguyen-0812`: `paper/sections/related.tex:44-46`):**
  > `Robustness evaluations compress or resize test images~\cite{wang2020cnn,corvi2023detection} and report the loss of detection, but do not cross storage between the classes.`
- **Kết luận:** **Đúng.** Mục 4 (*Generalization and robustness*, arXiv trang 3–4) và Bảng 1 (bên phải, *Resized and Compressed*) áp dụng cắt ngẫu nhiên, đổi kích thước về $200 \times 200$ px và nén JPEG chất lượng ngẫu nhiên $[65, 100]$ đồng nhất cho cả ảnh thật và ảnh giả khi kiểm thử, rồi báo cáo mức giảm Accuracy (ngưỡng 0,5) và AUC; không hoán đổi kiểu lưu chéo giữa hai lớp. (Chi tiết xem Phần 2, Câu 2.)
- **Trích dẫn nguyên văn (< 15 từ):**
  - `"where both synthetic and real images are compressed and resized"` (10 từ — Mục 4, *Generalization and robustness*, arXiv PDF trang 3).
- **Xử lý:** Giữ nguyên câu trích trong `paper/sections/related.tex:44-46`.

#### 6. `iso30107part3` — ISO/IEC 30107-3:2023

- **Mức truy cập đã xác minh:** **`Chỉ đọc được abstract/preview`** — đọc trực tiếp trang danh mục chính thức và toàn văn mục **Scope** công khai của cơ quan tiêu chuẩn hóa thành viên ISO (`https://www.evs.ee/en/iso-iec-30107-3-2023`, hiệu lực từ `10.01.2023`, thay thế bản 2017; toàn văn PDF bị khóa thu phí và không vượt tường thu phí).
- **Câu trích trước khi sửa (`origin/bao` `398b6f8`: `paper/sections/threat.tex:7-10`):**
  > `The threshold $t$ is fixed once, on validation real images in their original storage, at 5\% false rejection, and is not adapted to the input; we borrow the error names APCER and BPCER from ISO/IEC 30107-3~\cite{iso30107part3}.`
- **Kết luận:** **Đúng một phần.** Cách viết khiêm tốn (*borrow the error names*) là đúng hướng vì không nhận tuân thủ quy trình kiểm thử ISO, nhưng còn ba điểm thiếu chặt chẽ:
  1. Hai chữ viết tắt `APCER` (*attack presentation classification error rate*) và `BPCER` (*bona fide presentation classification error rate*) chưa từng được giải thích đầy đủ ở bất kỳ đâu trong bản thảo.
  2. Mục Scope công khai của ISO/IEC 30107-3:2023 giới hạn rõ phạm vi vào các cuộc tấn công diễn ra tại **thiết bị thu nhận sinh trắc học trong lúc trình diễn** (*at the biometric capture device during presentation*), khác với bối cảnh tệp ảnh tải lên của bài.
  3. Tiêu chuẩn dùng thuật ngữ *bona fide* (bài dùng *genuine*/*real*) và định nghĩa APCER theo từng loại PAI (báo cáo mức xấu nhất), trong khi bài tính trung bình đều 4 nguồn giả theo từng đường lưu và tách riêng mức xấu nhất theo nguồn.
- **Trích dẫn nguyên văn (< 15 từ):**
  - `"attacks considered in this document take place at the biometric capture device during presentation."` (14 từ — Scope công khai tại `https://www.evs.ee/en/iso-iec-30107-3-2023`, *chỉ đọc được abstract/preview*).
- **Xử lý đã áp dụng (`nguyen-0812`: `paper/sections/threat.tex:7-10`):**
  > `We borrow APCER (attack presentation classification error rate) and BPCER (bona fide presentation classification error rate) from ISO/IEC 30107-3~\cite{iso30107part3} for uploaded fake and genuine files rather than physical capture-device presentations.`

#### 7. `cen18099` — CEN/TS 18099:2024

- **Mức truy cập đã xác minh:** **`Chỉ đọc được abstract/preview`** — đọc trực tiếp trang danh mục chính thức và toàn văn mục **Scope** công khai của cơ quan tiêu chuẩn hóa thành viên CEN (`https://www.evs.ee/en/cen-ts-18099-2024`, tiêu đề *Biometric data injection attack detection*, hiệu lực `16.12.2024`; toàn văn PDF bị khóa thu phí và không vượt tường thu phí).
- **Câu trích trước khi sửa (`origin/bao` `398b6f8`: `paper/sections/threat.tex:11-13`):**
  > `Remote identity proofing reaches the same situation once an attacker has injected a file in place of a camera capture~\cite{enisa2022remote,cen18099}.`
- **Kết luận:** **Đúng một phần.** Scope công khai xác nhận CEN/TS 18099:2024 nhắm đúng vào tấn công chèn dữ liệu sinh trắc học loại 2 (*Type 2 Biometric Data Injection Attack*) trong đăng ký/xác minh và ghi nhận hệ thống PAD có thể đóng vai trò cơ chế phòng thủ trước IAI. Tuy nhiên: (i) Scope công khai nói rộng về chèn dữ liệu sinh trắc học chứ không chỉ riêng cụm *injected a file* hay *remote identity proofing*; (ii) Scope công khai loại trừ rõ *"Injection Attack Instruments rejected due to quality issues"* ra khỏi phạm vi đánh giá IAD; và (iii) không đọc được nội dung các điều khoản chi tiết bên trong.
- **Trích dẫn nguyên văn (< 15 từ):**
  - `"Injection Attack Instruments rejected due to quality issues."` (8 từ — Scope công khai, danh sách loại trừ ngoài phạm vi, `https://www.evs.ee/en/cen-ts-18099-2024`, *chỉ đọc được abstract/preview*).
  - `"Biometric Data Injection Attack use case on main biometric system hardware"` (11 từ — Scope công khai, `https://www.evs.ee/en/cen-ts-18099-2024`, *chỉ đọc được abstract/preview*).
- **Xử lý đã áp dụng (`nguyen-0812`: `paper/sections/threat.tex:13-15`):**
  > `a photo- or frame-level detector there faces a similar setting once an attacker injects synthetic media in place of live camera capture~\cite{enisa2022remote,cen18099}.`

#### 8. `enisa2022remote` — ENISA (2022)

- **Mức truy cập đã xác minh:** Toàn văn PDF — tải trực tiếp từ trang công bố chính thức của ENISA (`https://www.enisa.europa.eu/publications/remote-identity-proofing-attacks-countermeasures`, PDF v1.1 cập nhật 06/2022, 59 trang, DOI `10.2824/183066`).
- **Câu trích trước khi sửa (`origin/bao` `398b6f8`: `paper/sections/threat.tex:11-13`):**
  > `Remote identity proofing reaches the same situation once an attacker has injected a file in place of a camera capture~\cite{enisa2022remote,cen18099}.`
- **Kết luận:** **Đúng một phần.** Toàn văn ENISA xác nhận tấn công chèn dữ liệu bỏ qua camera (*video injection*) có thể đưa cả ảnh tĩnh lẫn video trực tiếp tới backend (Chương 3, trang 24 Hình 10; Mục 3.2, trang 26; Mục 3.4, trang 28; Mục 2.2, trang 17). Tuy nhiên, viết *"reaches the same situation"* như bộ lọc ảnh tải lên đơn lẻ là hơi quá mức, vì ENISA nhấn mạnh hệ thống xác minh danh tính từ xa còn thường có kiểm tra luồng video/liveness, ngưỡng chất lượng môi trường tối thiểu (bitrate/độ phân giải/framerate, Mục 4.1 trang 30) và theo dõi hành vi lặp lại qua metadata phiên. Khi thu hẹp chủ ngữ thành *a photo- or frame-level detector there* và đổi thành *faces a similar setting*, câu trở nên chính xác hoàn toàn.
- **Trích dẫn nguyên văn (< 15 từ):**
  - `"Both photo and video attacks can be delivered through video injection"` (11 từ — Chương 3, Mục 3.2, trang báo cáo 26 / PDF trang 27).
  - `"a way to circumvent the cam of the device"` (9 từ — Chương 3, trang báo cáo 24 / PDF trang 25).
- **Xử lý đã áp dụng (`nguyen-0812`: `paper/sections/threat.tex:13-15`):**
  > `a photo- or frame-level detector there faces a similar setting once an attacker injects synthetic media in place of live camera capture~\cite{enisa2022remote,cen18099}.`

---

### Ghi chú nhỏ về `paper/references.bib` (gửi Bảo, không chặn nộp)

Theo phân công ngày 08/12, file `paper/references.bib` được giữ nguyên không sửa trên nhánh này. Khi Bảo ghép bản cuối, có thể cân nhắc các chỉnh sửa nhỏ sau:

- **`enisa2022remote` (`references.bib:216-222`):** Nên bổ sung `doi = {10.2824/183066}` (in ở trang 2 của PDF v1.1). Ngoài ra, với kiểu `splncs04.bst`, việc khai báo đồng thời `author = {{European Union Agency for Cybersecurity (ENISA)}}` và `institution = {ENISA}` khiến chữ `ENISA` xuất hiện hai lần ở mục tài liệu tham khảo số 4.
- **`iso30107part3` (`references.bib:204-209`):** Đây là tiêu chuẩn liên kết ISO/IEC; trường `howpublished` hiện chỉ ghi `International Organization for Standardization, Geneva`, có thể đổi thành `{ISO/IEC, Geneva}` nếu muốn chặt chẽ hơn.
- **Phân trang IEEE vs CVF OpenAccess:** Hai mục `hussain2021adversarial` (`3347--3356` IEEE/CrossRef so với `3348--3357` in trên PDF CVF) và `wang2020cnn` (`8692--8701` IEEE/CrossRef so với `8695--8704` in trên PDF CVF) đều khớp 100% với dữ liệu CrossRef/IEEE đúng theo chú thích tại `references.bib:159`, không cần sửa.
- **`stamm2011antiforensics`, `carlini2020evading`, `corvi2023detection`, `cen18099`:** Khớp hoàn toàn với CrossRef / danh mục chuẩn.

---

## Phần 2: Trả lời 3 câu hỏi chuyên sâu bắt buộc

### Câu 1: Thí nghiệm độ bền ở Hình 5 của Wang et al. (`wang2020cnn`) có xử lý cả ảnh thật lẫn ảnh giả khi test không?

- **Trả lời:** **CÓ — xử lý CẢ HAI LỚP (cả ảnh thật lẫn ảnh giả) như nhau lúc test**, không xử lý đơn lẻ một lớp và không có phép hoán đổi kiểu lưu chéo giữa hai lớp.
- **Vị trí chính xác:** **Mục 4.2** (*Effect of data augmentation* / *Augmentation improves robustness*), **Hình 5**, PDF trang 6 / CVF trang in 8700 (IEEE 8697).
- **Quy trình thí nghiệm:** Tại mỗi mức nhiễu trên trục hoành của Hình 5 — làm mờ Gaussian ($\sigma \in [0, 4]$, dùng để mô phỏng tái lấy mẫu) ở bảng trái và nén JPEG (chất lượng từ 100 giảm xuống 30) ở bảng phải — **cả ảnh thật lẫn ảnh giả** đều chịu cùng một phép biến đổi giống nhau (`"we blurred (simulating resampling) and JPEG-compressed the real and fake images"`, PDF trang 6 / CVF trang in 8700, tương ứng IEEE 8697). Thước đo được báo cáo là **Average Precision (AP)** (Mục 4.1, PDF trang 4 / CVF trang in 8698, tương ứng IEEE 8695) — một chỉ số xếp hạng không phụ thuộc ngưỡng, gộp chung cả hai lớp.
- **Bổ sung về đổi kích thước (resize):** Hình 5 trong bài chính chỉ vẽ trục blur và JPEG; phép đổi kích thước trực tiếp nằm ở **Phụ lục A.7** của bản arXiv (*Detecting GAN images from the internet*, trang 12), nơi nhóm tác giả thu nhỏ từ 1024 px về 256 px trước khi cắt giữa 224 px trên 1.000 ảnh thật + 1.000 ảnh giả từ `whichfaceisreal.com` — cũng áp dụng đồng nhất cho **cả hai lớp**.
- **Ý nghĩa đối chiếu:** Thí nghiệm của Wang et al. đo độ bền trước suy giảm đối xứng giữa hai lớp dưới thước đo AP, không tách bạch dấu vết generator khỏi dấu vết kiểu lưu bằng hoán đổi chéo và không đo tỉ lệ lỗi từng lớp ở một ngưỡng cố định.

### Câu 2: Bảng 1 của Corvi et al. (`corvi2023detection`) có xử lý cả ảnh thật lẫn ảnh giả khi test không?

- **Trả lời:**
  - **Bảng 1 bên trái (*Uncompressed*): KHÔNG xử lý thêm lúc test.** Ảnh giả giữ nguyên định dạng PNG không nén xuất ra từ 12 generator (1.000 ảnh/generator), còn 5.000 ảnh thật (COCO, ImageNet, UCID) giữ nguyên bản gốc — nhóm tác giả chủ động lưu ý ảnh thật vốn đã mang sẵn dấu vết nén JPEG từ máy ảnh nên bài toán phân biệt ở phía bên trái dễ hơn nhiều (Mục 4, arXiv trang 3).
  - **Bảng 1 bên phải (*Resized and Compressed*): CÓ — xử lý CẢ HAI LỚP (cả ảnh thật lẫn ảnh giả)** bằng cùng một quy trình hậu xử lý.
  - **Không có phép thử hoán đổi kiểu lưu chéo giữa hai lớp.**
- **Vị trí chính xác:** **Mục 4** (*Detection Performance*, tiểu đoạn *Generalization and robustness*), **Bảng 1**, arXiv `2211.00680v1` trang **3–4**.
- **Quy trình thí nghiệm ở Bảng 1 bên phải:** Nhằm mô phỏng mạng xã hội và tránh phân cực định dạng (*"to avoid polarization"*), nhóm tác giả áp dụng quy trình của IEEE VIP Cup lên **mọi ảnh trong tập test** (cả thật lẫn giả): cắt ngẫu nhiên (kích thước lớn, vị trí ngẫu nhiên) $\rightarrow$ đổi kích thước về $200 \times 200$ px $\rightarrow$ nén JPEG với chất lượng ngẫu nhiên trong $[65, 100]$, rồi báo cáo `Acc. / AUC %` (Accuracy tại ngưỡng 0,5).
- **Ý nghĩa đối chiếu:** Quy trình của Corvi et al. san bằng khác biệt định dạng để đo suy giảm độ bền đối xứng trên mạng xã hội, nhưng không hoán đổi kiểu lưu giữa hai lớp trên cùng một tập ảnh cố định và không xét kẻ tấn công chọn đường lưu riêng cho một lớp tại ngưỡng hiệu chuẩn theo BPCER.

### Câu 3: ENISA (2022) và CEN/TS 18099:2024 có nói về kiểm tra chất lượng ảnh, giới hạn số lần thử, và tấn công chèn file thay ảnh chụp camera không?

#### 3.1 ENISA 2022 (*Remote Identity Proofing: Attacks & Countermeasures* — **toàn văn PDF**, 59 trang)

*(Số trang ghi theo định dạng `trang báo cáo / trang PDF`, vì trang PDF 1 là bìa không đánh số.)*

- **(a) Kiểm tra chất lượng ảnh/video — CÓ (biện pháp kiểm soát môi trường cơ bản):**
  - **Tóm tắt điều hành** (trang 3 / PDF 4): khuyến nghị kiểm soát môi trường cơ bản gồm bitrate video cao, độ phân giải cao, tốc độ khung hình cao và điều kiện ánh sáng tốt.
  - **Mục 2.1 — Biometrics Acquisition** (trang 14–15 / PDF 15–16, gồm **chú thích 7**): trích quy chuẩn PVID của ANSSI (Pháp) yêu cầu độ phân giải tối thiểu sau nén không thấp hơn 720p ($1280 \times 720$ ở 25 fps).
  - **Mục 2.2** (trang 16 / PDF 17) & **Mục 4.3** (trang 33 / PDF 34): nhắc kiểm tra thụ động tìm bất nhất về độ phân giải do quy trình tạo deepfake.
  - **Mục 2.3** (trang 18 / PDF 19): yêu cầu video giấy tờ đủ chất lượng cao để trích ảnh tham chiếu so khớp khuôn mặt.
  - **Mục 4.1 — Environmental Controls** (trang 30 / PDF 31, mục trọng tâm): giải thích trực tiếp rằng video chất lượng thấp có thể che giấu tấn công, nên cần quy định bitrate tối thiểu và các tiêu chí chất lượng tối thiểu để chấp nhận bằng chứng.
  - **Phụ lục B.1** (trang 49 / PDF 50): 44% nhà cung cấp công nghệ được khảo sát khuyến nghị quy định mức chất lượng âm thanh/hình ảnh tối thiểu.
  - *Lưu ý phạm vi:* ENISA tập trung vào bitrate/độ phân giải/framerate của luồng video, không đặt ngưỡng riêng cho codec ảnh tĩnh (PNG/JPEG/WebP) và không bàn việc bộ phát hiện AI học nhầm thiên lệch định dạng.
- **(b) Giới hạn số lần thử — KHÔNG đặt con số giới hạn cứng, NHƯNG CÓ cảnh báo thăm dò và khuyến nghị giám sát lặp lại:**
  - **Mục 2.5 — Face Comparison** (trang 21 / PDF 22): cảnh báo kẻ tấn công có thể thăm dò có hệ thống (*systematically probing*) mô hình so khớp khuôn mặt để vượt kiểm soát mà không cần dữ liệu huấn luyện.
  - **Mục 4.1 — Environmental Controls** (trang 30 / PDF 31): khuyến nghị tìm các mẫu lặp lại (*patterns and repetitions*, ví dụ gửi nhiều phiên bằng cùng khuôn mặt với các danh tính khác nhau) thông qua metadata phiên (định vị, IP, dấu thời gian, VPN).
  - **Tóm tắt điều hành** (trang 4 / PDF 5), **Mục 4.4** (trang 35 / PDF 36), **Mục 4.5** (trang 37 / PDF 38): đề cập từ chối khi kết quả không chắc chắn và cho phép nhân viên vận hành dừng/hủy phiên nghi ngờ, nhưng **không có quy định con số giới hạn số lần thử lại (retry cap)** trong toàn bộ 59 trang.
- **(c) Tấn công chèn file thay ảnh chụp từ camera — CÓ (mũi tấn công trung tâm của báo cáo):**
  - **Mục 1.3** (trang 10 / PDF 11): nhắc việc chèn video vào luồng camera và phần mềm camera ảo (hướng dẫn chi tiết cách thực hiện nằm ngoài phạm vi báo cáo).
  - **Mục 2.2 — Biometrics Liveness Check** (trang 16–17 / PDF 17–18): nhấn mạnh cả active lẫn passive liveness đều cần xác minh thiết bị phần cứng vật lý (không phải trình giả lập) đang ghi hình trực tiếp, và cảnh báo passive liveness có thể kém hiệu quả trước tấn công ảnh chèn (*injected photo attacks*).
  - **Chương 3 — Attacks** (trang 24 / PDF 25, kèm **Hình 10: Video Injection**): nhận định *video injection* là phương thức tấn công triển vọng nhất để bỏ qua camera thiết bị; Hình 10 minh họa bằng chứng đi vòng qua kiểm soát camera đầu cuối thẳng tới backend.
  - **Mục 3.2 — Video Replay Attack** (trang 26 / PDF 27): khẳng định rõ cả tấn công ảnh lẫn tấn công video đều có thể triển khai qua *video injection* để tránh kiểm tra tại thiết bị thu nhận.
  - **Mục 3.4 — Deepfake Attack** (trang 28 / PDF 29): nêu deepfake chỉ có hai đường vào hệ thống là trình diễn trước camera hoặc chèn trực tiếp vào luồng camera.
  - **Mục 4.1** (trang 30 / PDF 31), **Mục 4.4** (trang 36 / PDF 37), **Chương 5** (trang 38–39 / PDF 39–40) và **Phụ lục A.4** (trang 47 / PDF 48): đề xuất dùng ứng dụng chuyên biệt kiểm tra cảm biến/phần cứng chống chèn, nêu khoảng trống tiêu chuẩn kiểm thử tấn công chèn (tại thời điểm 2022), và gọi *deepfake via video injection* là tuyến tấn công khó chặn nhất.

#### 3.2 CEN/TS 18099:2024 (*Biometric data injection attack detection* — **`chỉ đọc được abstract/preview`**)

*(Mọi thông tin xác minh trực tiếp dưới đây chỉ lấy từ mục **Scope** công khai tại `https://www.evs.ee/en/cen-ts-18099-2024`; toàn văn các điều khoản bên trong bị khóa thu phí nên không suy đoán.)*

- **(a) Kiểm tra chất lượng ảnh — CÓ nhắc ở danh sách loại trừ trong Scope (`chỉ đọc được abstract/preview`):**
  - Scope công khai liệt kê rõ *"Injection Attack Instruments rejected due to quality issues"* là **nằm ngoài phạm vi** của tiêu chuẩn — tức tiêu chuẩn tách riêng các mẫu bị loại do lỗi chất lượng ra khỏi đánh giá hệ thống phát hiện tấn công chèn (IAD). Không xác minh được các điều khoản bên trong có quy định ngưỡng độ phân giải hay nén ảnh cụ thể nào không.
- **(b) Giới hạn số lần thử — KHÔNG xuất hiện trong Scope (`chỉ đọc được abstract/preview`):**
  - Văn bản Scope công khai không nhắc đến giới hạn số lần thử hay khóa tài khoản. Không xác minh được liệu các mục về giảm thiểu rủi ro (*Appropriate mitigation risk of Injection Attack Instruments*) hay kế hoạch kiểm thử bên trong có bàn vấn đề này hay không.
- **(c) Tấn công chèn file thay ảnh chụp từ camera — CÓ, là trọng tâm toàn bộ tiêu chuẩn (`chỉ đọc được abstract/preview`):**
  - Scope công khai xác định trọng tâm là *Biometric Data Injection Attack* (tấn công loại 2 / Type 2 attacks, tách biệt với Presentation Attack tại cảm biến thuộc ISO/IEC 30107) trên phần cứng hệ thống sinh trắc học cho đăng ký và xác minh, bao gồm hệ thống phát hiện IAI (định nghĩa tại 3.12), đánh giá hệ thống IAD (định nghĩa tại 3.9), khả năng dùng PAD làm cơ chế phòng thủ trước IAI, và kiểm thử *Bona Fide Presentation*. Do chỉ đọc được Scope công khai, không xác minh được các điều khoản bên trong hay Hình 1 có liệt kê cụ thể tình huống chèn tệp ảnh tĩnh riêng bên cạnh luồng video/camera ảo hay không.

---

## Phần 3: Rà soát ẩn danh (`paper/main.pdf` bản dựng cục bộ & `paper/supplement.pdf`)

Rà soát được thực hiện sau khi cập nhật `paper/sections/threat.tex` và `paper/sections/related.tex` và biên dịch cục bộ `paper/main.pdf` từ mã nguồn commit trên nhánh `nguyen-0812` bằng lệnh `cd paper && latexmk -pdf main.tex`. Lưu ý trạng thái Git (`git ls-files paper/main.pdf paper/supplement.pdf`): **`paper/main.pdf` không được theo dõi trong Git (untracked / bị `.gitignore` loại trừ)** nên chỉ tồn tại dưới dạng tệp biên dịch cục bộ, còn **`paper/supplement.pdf` có được theo dõi trong Git**.

- **Tình trạng biên dịch bản cục bộ và mã băm đối chiếu (`shasum -a 256`):**
  - `paper/main.pdf` *(untracked local build)*: **24 trang**, `510.349` byte, `CreationDate`/`ModDate` `D:20261208152446+07'00'`, SHA-256 `e9af660ccf47b298bcafbc897a1eecb5b3cc724775a1f5c893f690ca4861c353`; **0 lỗi LaTeX**, **0 cảnh báo BibTeX**, **0 tham chiếu/trích dẫn chưa định nghĩa**, **0 lỗi Overfull `\hbox`**, **0 chuỗi `[TODO]` hoặc `??`** hiển thị trong PDF. Phần thân bài cộng mục *Declaration of Generative AI Assistance* kết thúc gọn trên **trang 16** (`y = 664,66 pt` so với đáy vùng chữ `664,85 pt`), mục *References* bắt đầu ở đầu **trang 17** (`y = 116,16 pt`).
  - `paper/supplement.pdf` *(tracked trong Git)*: **4 trang**, `206.326` byte, `CreationDate`/`ModDate` `D:20261208060704+07'00'`, SHA-256 `ea9c507b3ce6eee402d737b97265f7359a21babf092c729a7acff93e177794fd`.
- **Kết luận tổng quan về ẩn danh của PDF nộp duyệt:** **ĐẠT (0 rò rỉ trực tiếp danh tính tác giả, tài khoản hay đường dẫn cục bộ)** trên cả `paper/main.pdf` (24 trang, bản dựng cục bộ) và `paper/supplement.pdf` (4 trang, tracked trong Git), kèm các mục cần kiểm tra/làm sạch trước khi nộp chính thức dưới đây.

### 1. Metadata PDF (`main.pdf`, `supplement.pdf` và 6 hình PDF nhúng)

| Tệp | `/Info` Author / Keywords | Title / Subject | `CreationDate` / `ModDate` | XMP | Ghi nhận |
| --- | --- | --- | --- | --- | --- |
| `paper/main.pdf` (24 trang, bản dựng cục bộ, untracked) | `Author=''`, `Keywords=''` | `Faces or Files? Storage Format as an Attack Surface for AI-Generated Face Detectors` / `Anonymous review draft` | `D:20261208152446+07'00'` | Không | **Không có PII.** `510.349` byte; SHA-256 `e9af660c...4861c353`. Cần lưu ý hai chi tiết mức thấp: (i) múi giờ `+07'00'` trong dấu thời gian; (ii) đối tượng `/PTEX.InfoDict` của hình `figure_attack_defense.pdf` được `pdflatex` giữ lại trong `main.pdf`. |
| `paper/supplement.pdf` (4 trang, tracked trong Git) | `Author=''`, `Keywords=''` | `Supplementary Tables` / `Anonymous supplementary tables` | `D:20261208060704+07'00'` | Không | **Không có PII.** `206.326` byte; SHA-256 `ea9c507b...177794fd`. Còn múi giờ `+07'00'`. |
| `paper/figures/figure_attack_defense.pdf` | Trống | Trống | `D:20261208142124+07'00'` | Không | Hình **duy nhất** trong 6 hình PDF chưa xóa `/Info` (`Creator: Matplotlib v3.11.2`, `Producer: Matplotlib pdf backend v3.11.2`, múi giờ `+07'00'`). Nên xóa `/Info` để đồng nhất với 5 hình còn lại (`figure1_swap_diagram`, `figure2_paper`, `figure_weight_sweep`, `figure_attack_heatmap`, `figure_fourier_appendix` đều trống sạch `{}`). |

- Quét toàn bộ văn bản trích xuất và luồng dữ liệu giải nén (raw/FlateDecode streams) của cả `paper/main.pdf` và `paper/supplement.pdf` cho **0 kết quả** với mọi tên tác giả, handle, `FaceTrace`, `AIVIETNAM`, `/Users/`, `github.com`, `kaggle.com`, `mailto:`, `@`, `[TODO]`, `??`.
- Tiêu đề tác giả/đơn vị trong PDF hiển thị đúng `Anonymous Authors`, `Anonymous Institution`, running head `Anonymous` / `Faces or Files?`.

### 2. Tên người trong comment `.tex`, tên macro và cờ `\todotrue`

- **Trong PDF biên dịch:** Không rò rỉ (comment `%` và tên macro không xuất hiện trong PDF).
- **Trong mã nguồn `.tex` (chỉ ảnh hưởng nếu nộp gói mã nguồn trước khi gỡ ẩn danh):**
  - **14 tệp `.tex` có chứa tên thành viên (`Bảo`, `Linh`, `Nguyên`), tên dự án nội bộ (`FaceTrace`) hoặc tên script chứa tên riêng (`paper_bao_numbers.py`) trong comment `%`:** `paper/main.tex` (dòng 1, 2, 4, 5), `paper/sections/intro.tex:1`, `related.tex:1`, `threat.tex:1`, `setup.tex:1`, `audit.tex:1`, `swap.tex:1`, `intervention.tex:1`, `prevalence.tex:1`, `defense.tex:1`, `discussion.tex:1,54`, `appendix.tex:108`, `paper/numbers/bao.tex:1`, `paper/numbers/audit_rows.tex:1`.
  - **Tên tệp và macro chứa tên riêng:** `paper/numbers/bao.tex` định nghĩa `155` macro dạng `\Bao*` (kèm `paper/numbers/bao_provenance.json`), được gọi tại 7 tệp `.tex` (`main.tex`, `audit_rows.tex`, `intro.tex`, `setup.tex`, `audit.tex`, `discussion.tex`, `appendix.tex`).
- **Cảnh báo vệ sinh bản dựng (gửi Bảo):** Cờ `\todotrue` vẫn đang bật tại `paper/main.tex:20`. Hiện không còn lệnh `\todo{}` nào nên chưa in chữ đỏ ra PDF, nhưng Bảo cần đổi sang `\todofalse` (hoặc xóa định nghĩa `\todo`) trước khi đóng gói bản nộp cuối.

### 3. Liên kết OSF view-only (`fb4kx`)

- **Kiểm tra cục bộ nguyên văn trong mã nguồn:** Bài chỉ chứa **01** liên kết OSF, khớp nguyên văn tại `paper/sections/setup.tex:94` (hiển thị ở trang 7 của bản dựng cục bộ `paper/main.pdf`, không xuất hiện trong `paper/supplement.pdf`):
  `https://osf.io/fb4kx/overview?view_only=2611c9477ff44c13ac45a1112149b1ee`
- **Kết quả truy vấn trực tuyến trước đó qua HTTP và OSF API v2 (ghi nhận ngày 08/12/2026): ĐẠT ẨN DANH.**
  - Metadata đăng ký với token (`GET /v2/registrations/fb4kx/?view_only=...`): `HTTP 200`, `meta.anonymous: true`, `public: false`, `withdrawn: false`, đăng ký ngày `2026-12-04T14:25:09Z`.
  - Bỏ tham số `?view_only=`: cả endpoint đăng ký lẫn `/contributors/` đều trả về `HTTP 401`, không lộ thông tin.
  - Danh sách tác giả (`/contributors/`, `/bibliographic_contributors/`): 3 bản ghi đều có `id: ""`, `links: {}`, không lộ tên, email, đơn vị hay ORCID.
  - Nhật ký hoạt động (`/logs/`), wiki, cơ quan, nút con, bình luận, định danh và nội dung biểu mẫu đăng ký (`registration_responses`, `11.692` ký tự): không có tên tác giả, handle, email, repo GitHub, tài khoản Kaggle, đường dẫn cục bộ hay tên `FaceTrace`.
  - Tệp đính kèm duy nhất trong `osfstorage` (`protocol_anon.md`, `19.264` byte, tải lên `2026-12-04T14:11:15Z`, `231` dòng): đã tải và rà toàn văn — **0** tên người, handle, email, URL, GitHub/Kaggle hay `FaceTrace` (chỉ có ghi chú múi giờ `UTC+7` ở dòng 3 và 222).
- **Hai việc quan trọng Bảo cần xử lý trên OSF trước khi nộp:**
  1. **Kiểm tra ngày hết hạn embargo (ưu tiên cao):** OSF API ở chế độ ẩn danh ẩn trường `embargo_end_date`, nên kiểm tra không đăng nhập không thể xác nhận thời điểm gỡ embargo. Chủ sở hữu đăng ký cần đăng nhập OSF kiểm tra chắc chắn ngày hết hạn embargo nằm sau thời điểm hoàn tất phản biện WISTP 2027 (nếu embargo tự động kết thúc trong lúc phản biện, OSF sẽ công khai tên đầy đủ các tác giả).
  2. **Đồng bộ mô tả phụ lục ngày 07/12 và 08/12 (`paper/sections/setup.tex:99-106`):** Bản thảo viết các phân tích khám phá được ghi trong *"a dated addendum to the registration"* và *"a second dated addendum (8 December)"*, trong khi liên kết OSF `fb4kx` hiện chỉ chứa tệp ngày `04/12` (`protocol_anon.md`; hai phụ lục đang lưu trong git nội bộ). Cần cân nhắc tải bản phụ lục đã ẩn danh lên OSF hoặc làm rõ cách diễn đạt trong `setup.tex` để phản biện mở link không thấy thiếu.

### 4. Lời cảm ơn và khai báo

- **Lời cảm ơn (Acknowledgments):** Không có trong `paper/main.tex`, `paper/sections/disclosure.tex` hay `paper/supplement.tex` (không lộ mã tài trợ, tên người hướng dẫn hay cơ quan).
- **Khai báo GenAI (`paper/sections/disclosure.tex`, trang 16):** Hoàn toàn ẩn danh, không nêu tên cá nhân, đơn vị hay công cụ định danh.
- **Đoạn đạo đức (`paper/sections/discussion.tex:48-53`, trang 16):** Chỉ viết *"We informed the authors of the three published detectors of our results before submission"* — không nêu tên người gửi hay email người nhận trong PDF (thông tin email chỉ nằm trong comment `%` dòng 54 và `paper/TODO.md`).

### 5. Đường dẫn repo GitHub, tài khoản Kaggle và đường dẫn `/Users/`

- **Trong `paper/main.pdf` (24 trang):** Tổng cộng `30` liên kết URI duy nhất — gồm `29` URL tài liệu học thuật/tiêu chuẩn (`arxiv.org`, `doi.org`, `proceedings.mlr.press`, `data.vision.ee.ethz.ch`, `enisa.europa.eu`) và `1` liên kết OSF ẩn danh (`fb4kx`). **0** liên kết GitHub, **0** tài khoản Kaggle, **0** `mailto:`, **0** đường dẫn `/Users/`.
- **Trong `paper/supplement.pdf` (4 trang):** `0` liên kết URI, `0` rò rỉ đường dẫn/tài khoản.
- **Trong toàn bộ `paper/**/*.tex` và `paper/references.bib`:** **0** lần xuất hiện `github.com`, `kaggle.com`, `/Users/`, `mailto:`, hoặc tên tài khoản của thành viên nhóm. *(Lưu ý: `paper/TODO.md` có tên đầy đủ, handle GitHub và email liên hệ tác giả bên ngoài — đây là bảng việc nội bộ, không đưa vào gói nộp.)*
- **Ghi chú kỹ thuật thêm cho Bảo (không liên quan ẩn danh):** `main.log` ghi nhận `12` cảnh báo `pdfTeX` trùng đích liên kết (`destination with the same identifier`) cho `section.1`–`4` và `table.1`–`4` trong `paper/sections/appendix.tex` do đặt lại bộ đếm bảng sau `\appendix` mà chưa đổi `\theHsection`/`\theHtable`. Thêm hai dòng `\renewcommand{\theHsection}{A\arabic{section}}` và `\renewcommand{\theHtable}{S\arabic{table}}` ngay sau `\appendix` sẽ xử lý sạch 12 cảnh báo này và giúp các siêu liên kết phụ lục trỏ đúng trang.
