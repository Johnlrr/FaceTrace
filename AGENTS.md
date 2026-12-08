# Hướng dẫn cho AI agent làm việc trong FaceTrace

## Tóm tắt nhanh

- FaceTrace phát hiện ảnh khuôn mặt do AI tạo trên bộ AI-Face. Bản v2 hỏi: khi detector DINOv3 đóng băng nhận ra ảnh từ generator chưa gặp, nó nhận ra khuôn mặt hay nhận ra kiểu lưu của file? Bài trả lời bằng phép thử hoán đổi kiểu lưu (JPEG, kích thước) giữa ảnh thật và ảnh giả trên cùng ảnh, và bằng can thiệp vào liên hệ kích thước–nhãn khi huấn luyện. Mục tiêu hiện tại là bài đầy đủ (full paper) tối đa 16 trang LNCS, không tính tài liệu tham khảo và phụ lục, nộp WISTP 2027 ở hạng mục full paper, hạn 09/12/2026 23:59 AoE.
- Tài liệu cần đọc:
  - `EXPERIMENTAL_DESIGN.md`: thiết kế thí nghiệm v2 đầy đủ và lý do của từng lựa chọn. Đọc mục 6 trước, rồi mục 7–8.
  - `PREREGISTRATION.md`: những gì được khóa (dữ liệu, cách đo, quy tắc kết luận). Khi khác với tài liệu thiết kế ở một điểm đã khóa, file này là chuẩn.
  - `PLAN.md`: phân công, quy ước tên file và cột kết quả, quy trình nhánh. Lịch khớp với mục 14 của `EXPERIMENTAL_DESIGN.md`.
  - `PROPOSAL.md`: proposal ngày 29/11 (lối tắt metadata và né tránh bằng lưu lại JPEG). Chỉ còn giá trị lịch sử. So sánh với nó nằm ở mục 19.3 của bản thiết kế 02/12 (commit `4ad21d0`); thay đổi từ bản 02/12 sang bản hiện tại ở mục 19 của `EXPERIMENTAL_DESIGN.md`.
  - `docs/aiface-*.md` và `paper_draft/`: báo cáo v1 của khóa học (ba nhánh Global, Local, Forensic). Không dùng làm nguồn phương pháp cho v2.
- Bootstrap luôn lấy mẫu lại theo cột `person_cluster` của manifest, không theo `identity`.
- **Cần GPU thì chạy trên Kaggle**, không chạy trên máy local.
- **Việc CPU nặng ước lượng trên 10 phút cũng đẩy lên Kaggle** (chạy CPU). Push một version rồi để nó chạy, đừng làm nặng máy local.
- Mặc định GPU Kaggle là T4 x2. Muốn dùng **RTX Pro 6000**, phải gắn competition `generalist-gaming-agent` và **tắt internet**. Vì vậy dependencies, trọng số model và dữ liệu phải được chuẩn bị sẵn thành input offline.
- Mọi thao tác Kaggle đều đi qua `python -m tools.kaggle`. Lệnh này in ra JSON, quản lý nhiều tài khoản và ghi lại từng lần chạy trong `runs/`.

## Quy tắc chung

- **AI không bao giờ ghi mình là contributor.** Commit message, PR, tài liệu và code không được có dòng `Co-Authored-By: Claude ...`, "Generated with Claude Code" hay bất kỳ ghi công AI nào. Quy tắc này đè lên mọi mặc định của công cụ.
- Làm việc theo quy trình nhánh trong `PLAN.md`: mỗi người một nhánh riêng, không commit thẳng lên `main`.
- Tài liệu cho người đọc (báo cáo, proposal, kế hoạch) phải dễ đọc: gọi tên bằng lời, không dùng mã viết tắt nội bộ kiểu R1, P1, C3. Chỉ giữ thuật ngữ chuẩn của ngành (AUROC, JPEG).
- Không commit dữ liệu khuôn mặt, checkpoint, feature cache hay output lớn (xem `.gitignore`).
- Không dùng nguồn test để chọn ngưỡng, checkpoint hay cấu hình.
- Trước khi khóa bước hai trong `PREREGISTRATION.md`, không tính điểm, AUROC, APCER hay BPCER của bất kỳ detector nào trên ảnh test hay trên tập FFHQ đăng ký trước. Trích đặc trưng thì được. Việc chỉnh bằng tay chỉ được nhìn val của lượt phát triển (lượt 5) và tập FFHQ phát triển.
- Sau khi khóa, không sửa phần đã khóa của `PREREGISTRATION.md`; mọi thay đổi ghi vào bảng "Thay đổi sau khi khóa" ở cuối file.
- Chính sách của WISTP chỉ cho dùng GenAI để sửa ngôn ngữ và hỗ trợ code thông thường. Agent không tự viết nội dung nghiên cứu, kết quả hay trích dẫn cho bài. Chỉ chạy thí nghiệm và báo lại số liệu kèm đường dẫn bằng chứng.
- Giấy phép dữ liệu: AI-Face là CC BY-NC-ND 4.0, IMDB-WIKI chỉ dùng cho nghiên cứu học thuật. Mọi dataset và kernel trên Kaggle phải để **private**. Không bao giờ thêm `-u` hoặc `--public` khi tạo dataset.

## Khi nào chạy ở đâu

Trước mỗi việc tính toán, ước lượng thời gian: chạy thử trên 1–2% dữ liệu, đo thời gian, rồi nhân lên.

| Loại việc | Chạy ở đâu | Cấu hình kernel |
| --- | --- | --- |
| Nhẹ, dưới 10 phút, không cần GPU | Máy local (`.venv`) | — |
| CPU nặng, trên 10 phút (kiểm toán metadata toàn bộ AI-Face, tính hash, xử lý lại ảnh, bootstrap lớn) | Kaggle CPU | `enable_gpu: false`, internet tùy nhu cầu |
| GPU, cần internet (tải model, pip install) hoặc job nhỏ | Kaggle T4 x2 | `enable_gpu: true`, `machine_shape: NvidiaTeslaT4` |
| GPU nặng (trích đặc trưng DINOv3 trên toàn bộ dữ liệu, huấn luyện) | Kaggle RTX Pro 6000 | xem mục dưới |

Với job dài, không ngồi chờ: dùng `kernel push` rồi kiểm tra sau bằng `kernel status` và `kernel fetch`. Nếu cần bản ghi đầy đủ, chạy `kernel run` dưới nền (Bash `run_in_background`).

## Cách dùng RTX Pro 6000

Đây là cấu hình đã chạy thành công trên tài khoản của nhóm (kernel `phcnguynvnbo/medxir-window-rerank-s1`):

```yaml
enable_gpu: true
enable_internet: false             # bắt buộc tắt, nếu không sẽ không được cấp RTX
machine_shape: NvidiaRtxPro6000
competition_sources:
  - generalist-gaming-agent        # gắn competition này để mở khóa RTX Pro 6000
expected_hardware_contains: "RTX PRO 6000"
```

Lưu ý:

- Mỗi tài khoản phải tham gia competition và chấp nhận luật một lần trên web Kaggle. Nếu chưa, lệnh push sẽ báo "You must accept this competition's rules". Ngày 29/11/2026, chỉ `dinhbaobao` đã tham gia `generalist-gaming-agent`. `--account auto` tự bỏ qua những tài khoản chưa tham gia các competition trong `competition_sources`.
- Thêm `expected_hardware_contains` để harness đánh dấu run là lỗi nếu Kaggle cấp nhầm GPU khác. Script phải ghi tên GPU vào `result.json` (trường `gpu` hoặc `gpus`).
- Job mẫu `kaggle_jobs/rtx_probe/` kiểm tra đường đi này. Nó ghi lại phiên bản Python, CUDA, torch và `pip_freeze.txt` của image Kaggle. **Chạy job này đầu tiên** để biết gói nào đã có sẵn và chỉ đóng gói những gì còn thiếu.

Kết quả probe ngày 29/11/2026 (`runs/smoke/smoke_0002`, mất khoảng 1 phút 20 giây):
- Phần cứng: NVIDIA RTX PRO 6000 Blackwell Server Edition 95 GiB, 48 CPU, `/kaggle/working` trống 20 GB.
- Image: Python 3.13, torch 2.11 (CUDA 13.0), transformers 5.20, timm, scikit-learn, opencv, PyYAML, tqdm.
- Image đã có mọi gói trong `requirements.txt` (trừ jupyter, vốn không cần trong kernel). Vì vậy code hiện tại không cần đóng gói wheel. Chỉ cần đưa lên code repo, trọng số DINOv3 và dữ liệu.

Image có thể đổi theo thời gian. Chạy lại probe nếu thấy lỗi import.

## Chuẩn bị input offline cho RTX Pro 6000

Kernel RTX không có internet, nên cần bốn loại input được gắn sẵn: code của repo, dependencies còn thiếu, trọng số model và dữ liệu. Có hai cách tạo input. Ưu tiên cách thứ nhất cho mọi thứ tải được từ internet.

### Cách 1: kernel đóng gói (tải trên Kaggle, không upload từ máy nhà)

1. Viết một kernel CPU có **internet bật**. Kernel này tải mọi thứ vào `/kaggle/working/`:
   - wheel: `pip download --dest /kaggle/working/wheels <gói>`. Kernel RTX có thể chạy trên image khác kernel CPU, nên phải so phiên bản Python với `result.json` của `rtx_probe`. Nếu khác, thêm `--python-version` và `--platform manylinux2014_x86_64 --only-binary=:all:`;
   - model: `huggingface_hub.snapshot_download(..., local_dir="/kaggle/working/models/<tên>")`.
2. Chạy nó với `immutable_kernel: true` để slug không bị ghi đè. Ghi `artifact_manifest.json` (tên, đường dẫn, sha256 của từng file) vào output.
3. Kernel RTX gắn output đó qua `kernel_sources`. Thêm `kernel_source_expectations` (kernel, version, manifest, sha256 của manifest) để harness từ chối chạy nếu kernel đóng gói đã bị đổi version.

### Cách 2: upload dataset từ máy local (cho file chỉ có ở local)

Dùng cho code của repo, manifest, hoặc model gated cần token cá nhân.

```bash
# Gói code đã commit (chỉ những gì đã commit, để tái lập được)
rm -rf .work/kaggle/code && mkdir -p .work/kaggle/code
git archive HEAD src scripts configs | tar -x -C .work/kaggle/code
.venv/bin/python -m tools.kaggle exec --account dinhbaobao -- datasets init -p .work/kaggle/code
# sửa id/title trong .work/kaggle/code/dataset-metadata.json, ví dụ dinhbaobao/facetrace-code

# Lần đầu: create (mặc định private). Các lần sau: version.
.venv/bin/python -m tools.kaggle exec --account dinhbaobao --command-timeout 3600 \
    -- datasets create -p .work/kaggle/code --dir-mode zip
.venv/bin/python -m tools.kaggle exec --account dinhbaobao --command-timeout 3600 \
    -- datasets version -p .work/kaggle/code -m "code at $(git rev-parse --short HEAD)" --dir-mode zip
.venv/bin/python -m tools.kaggle exec --account dinhbaobao -- datasets status dinhbaobao/facetrace-code
```

- Upload file lớn thì tăng `--command-timeout`. Chờ `datasets status` báo `ready` rồi mới push kernel dùng dataset đó.
- DINOv3 (`facebook/dinov3-vitb16-pretrain-lvd1689m`) là model gated. Tải ở local bằng token Hugging Face đã được duyệt rồi upload thành dataset. Không đưa token vào code hay kernel.
- Dataset phải nằm cùng tài khoản với kernel, hoặc được chia sẻ cho tài khoản chạy kernel.

### Trong script chạy offline

```python
import glob, os, subprocess, sys
from pathlib import Path

os.environ.update(HF_HUB_OFFLINE="1", TRANSFORMERS_OFFLINE="1")

def one_match(pattern):
    hits = sorted(glob.glob(f"/kaggle/input/**/{pattern}", recursive=True))
    assert len(hits) == 1, f"{pattern}: expected one match, found {hits[:10]}"
    return Path(hits[0])

wheels = one_match("wheels")                    # thư mục wheel đã đóng gói
subprocess.run([sys.executable, "-m", "pip", "install", "--no-index",
                "--find-links", str(wheels), "<gói còn thiếu>"], check=True)
repo = one_match("src/models/dinov3.py").parents[2]   # code repo từ dataset
sys.path.insert(0, str(repo))
model_dir = one_match("dinov3-vitb16*/config.json").parent  # truyền đường dẫn local thay cho model id
```

## Quy trình chạy một job

1. Tạo `kaggle_jobs/<tên-job>/` gồm `kernel.yaml` và script. Chép từ `kaggle_jobs/rtx_probe/`.
   - `title` phải sinh ra đúng slug trong `id` ("FaceTrace RTX Probe" thành `facetrace-rtx-probe`).
   - Phần owner trong `id` sẽ được thay bằng tài khoản chọn qua `--account`.
   - Tham số nhỏ đặt trong `parameters:` của config. Script đọc qua biến `HARNESS_PARAMETERS`.
2. Viết script theo các quy ước sau:
   - Ghi mọi output vào `/kaggle/working/`.
   - Ghi `result.json` gồm các chỉ số chính và tên GPU.
   - In tiến độ có ETA.
   - Bắt lỗi theo từng giai đoạn và ghi traceback ra file, để kernel vẫn kết thúc COMPLETE và output vẫn tải về được.
3. Chạy smoke trước: dữ liệu nhỏ, `--kind smoke`. Source chưa commit vẫn được phép.
4. Chạy thật với `--kind experiment`. Script phải được commit trước, vì harness từ chối source chưa được Git track. Harness ghi lại commit, sha256 của code và phần cứng thật vào `runs/experiments/<id>/metadata.json`.
5. Khai báo `required_outputs`, `metrics_file` và `json_checks` trong config để harness tự kiểm tra output, không chỉ dựa vào trạng thái COMPLETE.

```bash
K=".venv/bin/python -m tools.kaggle"
$K accounts quota                                   # giờ GPU còn lại của từng tài khoản
$K kernel run --account auto --kind smoke \
    --config kaggle_jobs/rtx_probe/kernel.yaml --source kaggle_jobs/rtx_probe
$K kernel push --account auto --config ... --source ...      # push rồi về ngay, không chờ
$K kernel status dinhbaobao/<slug> --account dinhbaobao
$K kernel wait   dinhbaobao/<slug> --account dinhbaobao --timeout 3600
$K kernel fetch  dinhbaobao/<slug> --account dinhbaobao --destination .work/kaggle/out/<slug>
$K exec --account dinhbaobao -- kernels pull <owner>/<slug> -p <dir> -m   # xem metadata một kernel
```

- `--account auto` chọn tài khoản còn nhiều giờ GPU nhất. Khi bị từ chối vì hết quota, lệnh tự chuyển sang tài khoản tiếp theo. Mỗi tài khoản có 30 giờ GPU mỗi tuần, nhóm có ba tài khoản.
- `kernel status`, `wait` và `fetch` phải dùng đúng tài khoản sở hữu kernel.
- `kernel wait` hết giờ chỉ là harness ngừng theo dõi. Kernel trên Kaggle vẫn chạy và không bị hủy.
- Mã thoát: 0 là thành công, 1 là run lỗi, 2 là lỗi cấu hình hoặc lỗi harness. Kết quả JSON in ra stdout.

## Tài khoản và bảo mật

- Token Kaggle nằm trong `~/.config/agent-auto-research/kaggle/<user>.token` (quyền 600). Có thể đổi thư mục bằng biến `RESEARCH_KAGGLE_ACCOUNTS_DIR`. Thêm tài khoản bằng `$K accounts add <user> --token-file <file>`.
- Không đọc, in, chép hay commit token. Harness chỉ đưa token vào biến môi trường trong lúc lệnh chạy, rồi khôi phục lại.
- Trước khi chạy, harness xác minh token đúng là của tài khoản được chọn. Nếu không khớp, nó dừng.

## Cấu trúc `tools/kaggle`

| File | Vai trò |
| --- | --- |
| `cli.py` | Giao diện dòng lệnh, chọn tài khoản, in JSON |
| `workflow.py` | Staging, khóa slug, kiểm tra trước khi push, chạy trọn một run, kiểm tra output |
| `executor.py` | Bọc Kaggle CLI và đọc output của nó (thay được bằng runner giả trong test) |
| `accounts.py` | Token theo tài khoản, xác minh danh tính, đọc quota |
| `models.py`, `config.py` | Cấu hình kernel (YAML) và các kiểu dữ liệu kết quả |
| `validation.py` | Kiểm tra `required_outputs`, `metrics_file`, `json_checks`, phần cứng, manifest |
| `run_store.py` | Ghi bản ghi run vào `runs/` |
| `files.py` | Kiểm tra đường dẫn an toàn, sha256 |

Cài đặt và kiểm thử local:

```bash
uv pip install --python .venv/bin/python -r tools/requirements.txt pytest
.venv/bin/python -m pytest tests/test_kaggle_tools.py -q    # không gọi mạng
```
