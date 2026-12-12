# Web RL-YOLO

Web demo nhận diện bệnh lá cây. **React + TypeScript** (giao diện) gọi **FastAPI** (REST API) bọc quanh các service Python; CSDL SQLite.

## Chạy

Tất cả các file và lệnh dưới đây đều nằm trong thư mục **`D:\DoAn\RL-YOLO\do_an\web`**.

Giống React + Node: hệ thống có **2 phần chạy riêng**, mỗi phần một terminal, cả hai **tự cập nhật khi sửa code**.

| Phần | Bên React + Node | Ở đây |
|---|---|---|
| Giao diện | `npm run dev` (Vite) | `npm run dev` (Vite), y hệt |
| Backend | `nodemon server.js` | `uvicorn ... --reload` |

### Cách chạy chính: gõ 2 lệnh (dùng terminal của VS Code)

**Terminal 1, backend** (sửa file `.py` trong `api`, `services`, `db`, `ai` là server tự khởi động lại):

```powershell
cd D:\DoAn\RL-YOLO\do_an\web
.venv\Scripts\python.exe -m uvicorn api.main:app --port 8010 --reload --reload-dir api --reload-dir services --reload-dir db --reload-dir ai
```

**Terminal 2, giao diện** (sửa file trong `frontend\src` là trình duyệt tự cập nhật, không cần F5):

```powershell
cd D:\DoAn\RL-YOLO\do_an\web\frontend
npm run dev
```

Mở **http://localhost:5173**. Vite tự chuyển các lời gọi `/api` sang backend ở cổng 8010. Tắt: bấm Ctrl+C ở mỗi terminal.

Lỗi `address already in use` ở Terminal 1 nghĩa là còn một backend cũ đang chạy (thường do quên tắt): đóng terminal/cửa sổ cũ đó, hoặc chạy một file `.bat` bên dưới (nó tự tắt backend cũ).

### Không muốn gõ lệnh: file .bat (tùy chọn)

File `.bat` chỉ gõ hộ các lệnh ở trên, không làm gì thêm. Chạy bằng cách gõ trong terminal (VS Code: Ctrl+`), đứng ở `D:\DoAn\RL-YOLO\do_an\web`: `.\chay_web.bat` hoặc `.\chay_dev.bat`. (Bấm đúp chỉ chạy được trong File Explorer của Windows; bấm đúp trong VS Code chỉ mở file ra đọc.)

- **`chay_dev.bat`**: chạy đúng 2 lệnh trên (2 cửa sổ đen), mở http://localhost:5173.
- **`chay_web.bat`**: mọi thứ ở một địa chỉ **http://localhost:8010**: backend `--reload` + giao diện tự build lại vào `frontend\dist` mỗi khi sửa (đợi vài giây rồi F5). Dùng khi demo hoặc khi muốn đúng như bản triển khai.

Cả hai file đều tự tắt backend RL-YOLO cũ đang chiếm cổng 8010 trước khi chạy. Tắt: đóng các cửa sổ đen.

### Cài đặt lần đầu (máy mới)

Cần Python 3.11 và Node.js 22+. Mở PowerShell:

```powershell
cd D:\DoAn\RL-YOLO\do_an\web
python -m venv --system-site-packages .venv
.venv\Scripts\python.exe -m pip install --use-feature=truststore -r requirements.txt
cd frontend
npm install
npm run build
```

Ghi chú:
- `--use-feature=truststore` tránh lỗi SSL khi cài gói trên máy này.
- Nếu chưa có torch thì cài bản CPU: `.venv\Scripts\python.exe -m pip install --use-feature=truststore --index-url https://download.pytorch.org/whl/cpu torch torchvision "numpy<2.4"`.
- Nếu chạy server báo lỗi `Router.__init__() got an unexpected keyword argument 'on_startup'` thì cài thêm: `.venv\Scripts\python.exe -m pip install --use-feature=truststore "starlette<0.51"`.
- Lần đầu chạy, web tự tạo CSDL `data\rl_yolo.db` với 28 lớp bệnh và hai tài khoản thử.

### Đăng nhập

Mở trang Đăng nhập (nút "Đăng nhập" trên thanh điều hướng).

| Tài khoản | Mật khẩu | Vai trò | Đăng nhập ở đâu |
|---|---|---|---|
| demo | demo1234 | Người dùng | Form đăng nhập thường |
| admin | admin123 | Quản trị viên | Bấm nút "Đăng nhập quản trị viên" dưới form, đăng nhập xong vào thẳng trang Quản trị |

### Kiểm thử tự động

```powershell
cd D:\DoAn\RL-YOLO\do_an\web
.venv\Scripts\python.exe -m pytest tests -q
```

Test chạy trên CSDL tạm, không đụng dữ liệu thật. Test nào cần model sẽ tự bỏ qua nếu chưa có file model.

### Khác

- Tài liệu API: http://localhost:8010/docs (khi server đang chạy).
- Chạy thử mà không đụng dữ liệu thật: trước khi chạy server, đặt `$env:RLYOLO_DB="D:\tam\test.db"` và `$env:RLYOLO_UPLOADS="D:\tam\uploads"`.
- Trang trắng hoặc giao diện cũ: chưa build lại, hoặc trình duyệt giữ bản cũ, bấm Ctrl+F5.
- Báo cổng 8010 đang bị dùng: còn cửa sổ server cũ chưa tắt, đóng nó đi.

## Model

Web chỉ chạy **một model: model cuối Hybrid** (TPE trial 2 tốt nhất → fine-tune DPO). Quy trình train: TPE train lại YOLOv8n 8 lần từ `yolov8n.pt` (trial 0 dùng cấu hình của S0); best của TPE (trial 2) là đầu vào của DPO. S0 (37,82) là model train thường của KB1, chỉ dùng làm mốc so sánh. Các model trung gian chênh nhau ít nên không đưa lên demo; so sánh xem ở trang **Kết quả thực nghiệm** (hình).

Web tìm file model theo thứ tự:

1. biến môi trường `RLYOLO_MODEL`,
2. `D:\DoAn\weights\yolov8n\hybrid_best.pt`,
3. `best.pt` ở thư mục gốc repo.

File `.pt` không đưa lên GitHub (`.gitignore` có `*.pt`). File Hybrid là state_dict của KB2 (không phải checkpoint Ultralytics đầy đủ): web dựng khung từ `yolov8n.yaml` với 28 lớp rồi nạp trọng số với `strict=True`.

Kiểm tra trên cả 239 ảnh `test/` (conf 0,25, NMS 0,60, khớp cùng lớp IoU ≥ 0,5): TP 563, FP 556, FN 500, precision 0,503, recall 0,53 — gần số validation trong báo cáo (0,526 / 0,543). Trên CPU laptop AMD, trung vị khoảng 73 ms / ảnh (lô 8 ảnh mẫu khoảng 0,7 giây); lần đầu chậm hơn vài giây vì phải nạp model.

Ảnh mẫu trong `samples/` là 8 ảnh chọn từ tập **test** (kèm nhãn `.txt` cùng tên), nhiều loại cây, có cả ảnh đúng hết lẫn ảnh có báo nhầm / bỏ sót.

## Hình kết quả thực nghiệm

Trang **Kết quả thực nghiệm** hiển thị mọi file PNG / JPG / SVG trong `figures/`, theo thứ tự tên file. Tiêu đề và chú thích lấy từ `figures/captions.yaml`:

```yaml
01_ten_hinh.png:
  title: "Tiêu đề"
  text: "Một hai câu giải thích hình."
```

Hiện để tạm 8 hình SVG từ `docs/report_final/assets/hybrid_training_curves_20261113/`. Muốn thay: xóa các file đó, chép hình mới vào, sửa `captions.yaml`, tải lại trang.

## Các trang

| Trang | Ai thấy | Use case |
|---|---|---|
| Trang chủ, Kết quả thực nghiệm, Lớp bệnh, Phương pháp (`/`, `/ket-qua`, `/lop-benh`, `/phuong-phap`) | Mọi người | UC01, UC05–UC07 |
| Nhận diện: ảnh mẫu, tải ảnh, **chụp ảnh bằng camera**; người đăng nhập chọn vườn và có khung **phản hồi** sau khi lưu | Mọi người | UC02–UC04, UC14, UC15 |
| **Nhận diện hàng loạt**: nhiều ảnh hoặc file ZIP (≤ 100 ảnh), bảng tổng hợp, biểu đồ bệnh, tải CSV | Mọi người | UC13 |
| **Vườn của tôi**: tạo vườn, biểu đồ tỉ lệ lá bệnh theo thời gian, cảnh báo khi tăng ≥ 10 điểm % | Người dùng | UC17 |
| Lịch sử nhận diện: lọc theo vườn, cột Lá bệnh / Phản hồi / Lô, xem lại và phản hồi | Người dùng | UC10, UC15 |
| Quản trị: Người dùng, Lớp bệnh, **Dữ liệu phản hồi** (tải `phan_hoi_yolo.zip` và `cap_giu_bo.jsonl`) | Quản trị viên | UC11, UC12, UC16 |

Giao diện dùng nền tối, font Mona Sans + Geist Mono và một màu nhấn `#9fc7b8` (token trong `frontend/src/styles.css`, cấu hình Ant Design ở `frontend/src/theme.ts`).
## Cấu trúc

`api/` (FastAPI), `services/` (nghiệp vụ), `ai/` (model), `db/` (CSDL), `frontend/` (React), `tests/`.

| Thư mục / file | Vai trò |
|---|---|
| `chay_web.bat`, `chay_dev.bat` | Gõ hộ lệnh chạy (xem mục Chạy) |
| `api/` | FastAPI: `main.py` (ứng dụng, phục vụ giao diện đã build), `routers/` (các endpoint), `deps.py` (kiểm đăng nhập, quyền) |
| `services/` | Nghiệp vụ: auth, inference, matching, history, batch, gardens, feedback, diseases, admin |
| `ai/model_registry.py` | Nạp model Hybrid, giữ trong bộ nhớ, suy luận |
| `db/` | `models.py` (8 bảng), `session.py` (kết nối, tạo bảng), `seed.py` (28 lớp bệnh, 2 tài khoản thử) |
| `frontend/` | React + TypeScript + Vite; `src/pages` (các trang), `src/components`, `src/api.ts` (gọi backend) |
| `figures/`, `assets/classes/`, `samples/` | Hình kết quả thực nghiệm, ảnh ví dụ 28 lớp, ảnh mẫu |

CSDL từ bản cũ (5 bảng) không cần xóa: lần chạy đầu của bản mới tự tạo 3 bảng mới và thêm các cột còn thiếu, giữ nguyên lịch sử. Bản sao lưu trước khi nâng cấp: `data/rl_yolo.backup.db`.

## Giới hạn đã biết

- Phiên đăng nhập hết hạn sau 12 giờ; bộ đếm khóa đăng nhập và các công việc hàng loạt nằm trong bộ nhớ nên khởi động lại server là xóa.
- Chưa có lọc lịch sử theo ngày.
- Camera chỉ mở được qua `localhost` hoặc HTTPS. Điện thoại vào bằng `http://<IP máy>` thì dùng "Tải ảnh lên" (trên điện thoại nút này cho chụp ảnh).
- Chưa có chống CSRF riêng (cookie SameSite=Lax); cần bổ sung nếu mở cho người dùng thật.
- Vài ảnh mẫu trong `samples/` lấy từ dataset có chữ watermark của trang ảnh gốc; trang giới thiệu đã chọn ảnh không có watermark.
- Tỉ lệ lá bệnh ở trang lô và trang vườn tính theo dự đoán của model, không phải nhãn chuyên gia.
