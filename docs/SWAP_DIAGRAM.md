# Dựng lại Hình 1

Từ gốc repo:

```powershell
& .\.venv\Scripts\python.exe scripts/swap_diagram.py
& .\.venv\Scripts\python.exe scripts/swap_diagram.py --check
```

Renderer xuất `figure1_swap_diagram.pdf`, `.svg`, `.png` và `figure1_manifest.json` ở `results/swap/figures/`. Có thể đổi nơi xuất với `--out-dir <dir>`. `paper/sections/swap.tex` nạp PDF vào vị trí Hình 1 hiện có. Caption và diễn giải hiện là bản nháp theo yêu cầu tác giả, cần duyệt riêng; renderer không sinh nội dung đó.

Code chỉ vẽ lại bảng phân công xử lý của mục 6.1 trong `PREREGISTRATION.md`. Hàng là xử lý ảnh thật, cột là xử lý ảnh giả. Mức R/F lấy từ `FACTOR_LEVELS`, các cặp biến thể từ `CELL_VARIANTS`; trước khi vẽ, renderer kiểm tra chúng vẫn khớp đăng ký. JPEG dùng ảnh thật FFHQ ở 244 px, JPEG chất lượng 95 và 4:2:0. Yếu tố kích thước dùng FFHQ và lặp lại với IMDB-WIKI; dòng chú thích nhắc rằng bản 244 của IMDB-WIKI vẫn là JPEG gốc. `png244` là tên biến thể logic trong code, không có nghĩa mọi nguồn của phép thử kích thước đều được lưu lại thành PNG.

Biểu tượng mặt chỉ là các nét vector, không phải dữ liệu hoặc ảnh tạo sinh. Hình không biểu diễn cặp thật/giả chung danh tính. Renderer không đọc ảnh, điểm detector hoặc bảng kết quả, không chấm hoặc tính lại AUROC. Ký hiệu A trong ô theo mục 6.2 của đăng ký, không phải số liệu mới.

Khung cố định 122 × 48 mm, phù hợp chiều rộng LNCS và thấp hơn khoảng 0,3 trang trước khi thêm caption. Test kiểm tra mọi nhãn nằm trong khung. PDF dùng font nhúng, SVG giữ vector, PNG 240 dpi để xem trước. Không ghi tác giả hay thời điểm tạo vào metadata PDF; đây không thay thế bước rà ẩn danh toàn bài.

Manifest lưu cấu hình sơ đồ, phiên bản matplotlib, hash chuẩn hóa LF của đăng ký/code đầu vào và hash từng artifact. `--check` chỉ kiểm tra, không render hay ghi file: trả 0 khi khớp, 1 nếu artifact thiếu/cũ/bị thay đổi, 2 cho lỗi lệnh/đầu vào. Sau khi thay code, đăng ký hoặc matplotlib, cần đối chiếu thay đổi rồi dựng lại hình; không sửa manifest để bỏ qua kiểm tra.
