# RL-YOLO: Phát hiện bệnh trên lá cây bằng YOLOv8n, TPE-HPO và DPO

## Giới thiệu đề tài

Đề tài nghiên cứu cách cải thiện mô hình phát hiện đối tượng **YOLOv8n** trên dữ liệu **PlantDoc** thông qua hai giai đoạn: tối ưu siêu tham số bằng **TPE-HPO** và fine-tune bằng **DPO**. Dữ liệu hiện tại có 28 lớp, gồm các loại lá cây khỏe và lá có bệnh; mỗi đối tượng được gán bounding box và nhãn lớp.

Ở giai đoạn đầu, TPE (*Tree-structured Parzen Estimator*) tìm learning rate và weight decay phù hợp. Mỗi lượt thử huấn luyện lại từ cùng pretrained, sau đó các checkpoint được so sánh bằng cùng bộ đánh giá trên validation.

Ở giai đoạn tiếp theo, checkpoint thắng của TPE được dùng để khởi tạo cả model cần học (*policy*) và model tham chiếu đóng băng (*reference*). Pipeline tạo các cặp quyết định **giữ/bỏ candidate detection**, dùng nhãn thật (*ground truth*, GT) để xác định quyết định được ưu tiên, rồi fine-tune theo DPO (*Direct Preference Optimization*):

```text
L_total = L_detection + λ × L_DPO
```

Trong DPO hiện tại, chỉ nhánh classification `cv3` được học; backbone, neck, regression và thống kê BatchNorm được đóng băng. Đánh giá gồm mAP50–95, mAP50, precision, recall, F1 và các thống kê TP/FP/FN.

```text
PlantDoc đã chuẩn bị + YOLOv8n pretrained
    → TPE-HPO: tìm lr0 và weight_decay
    → Chọn checkpoint thắng trên validation
    → Tạo preference bank từ model TPE và GT train
    → Fine-tune bằng detection loss + DPO loss
    → Chọn checkpoint trên validation
    → Đánh giá model đã chốt trên test
```

## Cấu trúc repo

| Đường dẫn | Vai trò |
|---|---|
| `kb3_hyperparameter_optimization/` | TPE-HPO, huấn luyện YOLO từ pretrained và chọn winner |
| `kb3_hyperparameter_optimization/configs/` | Config dữ liệu, recipe huấn luyện và search space |
| `kb2_preference_optimization/` | Sinh preference, fine-tune DPO với LR cố định hoặc lịch giảm LR |
| `common/` | Dataloader, canonical evaluation, postprocessing và kiểm nguồn dữ liệu/môi trường |
| `scripts/` | Entry point chạy DPO, đánh giá checkpoint và chuyển đổi preference bank |
| `pre-data/data/v2i_cleanned/` | Dataset đang sử dụng |
| `notebooks/` | Notebook phân tích và vẽ quá trình huấn luyện |
| `do_an/` | Slide và tài liệu thiết kế đồ án |
| `docs/report_final/assets/` | Bằng chứng thực nghiệm, bảng metric và tài nguyên báo cáo/notebook |
| `artifacts/` | Metadata bàn giao, baseline đối chiếu và archive artifact cũ |

Config đã được chuyển từ KB1 sang KB3. Pipeline mới chạy bằng code trong KB3, KB2 và `common/`.

## Chuẩn bị môi trường và dữ liệu

### Môi trường Python

Các lệnh bên dưới dùng Bash trên Linux/WSL, chạy từ **root repo**. Môi trường đã kiểm tra dùng Python 3.10. Trên máy mới có `uv`, cài dependencies bằng:

```bash
uv sync --locked --python 3.10 --extra dev
```

`uv.lock` sử dụng index PyTorch CUDA 12.1. Khi dùng `requirements.txt`, cần chọn bản PyTorch phù hợp phần cứng. Pipeline đang cố định `ultralytics==8.4.163`, `albumentations==2.0.8` và `optuna==4.5.0` để giữ API và khả năng kiểm lại artifact.

Môi trường Linux có sẵn trong workspace là `.venv-ubuntu`; Python nền của nó nằm trong `.kb1-tools`, nên cần giữ cả hai nếu tiếp tục dùng môi trường này. Chọn Python cho các lệnh tiếp theo:

```bash
if [ -x .venv-ubuntu/bin/python ]; then
  RL_YOLO_PYTHON=".venv-ubuntu/bin/python"
else
  RL_YOLO_PYTHON=".venv/bin/python"
fi

export NO_ALBUMENTATIONS_UPDATE=1
```

### Dataset và pretrained

Chuẩn bị dataset theo cấu trúc:

```text
pre-data/data/v2i_cleanned/
├── train/
│   ├── images/    # Ảnh .jpg
│   └── labels/    # Nhãn YOLO .txt, cùng tên với ảnh
├── valid/
│   ├── images/
│   └── labels/
└── test/
    ├── images/
    └── labels/

yolov8n.pt         # Pretrained đặt tại root repo
```

Mỗi dòng nhãn có dạng `class_id center_x center_y width height`, tọa độ chuẩn hóa về `[0, 1]`. Danh sách 28 lớp và các split nằm trong `kb3_hyperparameter_optimization/configs/pest.yaml`. Dataset, pretrained và checkpoint cần được mang theo riêng khi bàn giao; chúng không được đóng gói vào wheel.

## Chạy full pipeline

Ví dụ này dùng **8 trial TPE → 15.000 update DPO**, GPU số 0, λ=0,03 và background weight=0,5. Chạy lần lượt các bước trong cùng một terminal để giữ các biến đường dẫn.

### 1. Tạo tên output cho lượt chạy mới

```bash
RL_YOLO_RUN_ID="full_run_$(date +%Y%m%d_%H%M%S)"
RL_YOLO_TPE_DIR="kb3_hyperparameter_optimization/checkpoint_hyperparameter_optimization/$RL_YOLO_RUN_ID/yolov8n"
RL_YOLO_DPO_DIR="kb2_preference_optimization/outputs/$RL_YOLO_RUN_ID"
```

Mỗi lượt chạy mới dùng thư mục output riêng. Giữ lại hai đường dẫn này để đánh giá đúng checkpoint sau khi train.

### 2. Kiểm tra và chạy TPE-HPO

Kiểm tra dependencies, dataset, pretrained, thiết bị và config trước khi huấn luyện:

```bash
"$RL_YOLO_PYTHON" -m kb3_hyperparameter_optimization.quality.tpe_pipeline \
  --model yolov8n \
  --device 0 \
  --trials 8 \
  --output-dir "$RL_YOLO_TPE_DIR" \
  --check-only
```

Khi preflight thành công, chạy HPO:

```bash
"$RL_YOLO_PYTHON" -m kb3_hyperparameter_optimization.quality.tpe_pipeline \
  --model yolov8n \
  --device 0 \
  --trials 8 \
  --output-dir "$RL_YOLO_TPE_DIR"
```

Mỗi trial khởi tạo lại từ `yolov8n.pt`, dùng tối đa **200 epoch**, native patience **30**, batch **16**, input **640** và detector seed **0** theo `configs/train_yolov8n.yaml`. TPE chỉ tìm `lr0` và `weight_decay`; momentum và augmentation giữ theo recipe.

`trial_0000` là cấu hình gốc. Native trainer chọn checkpoint tốt nhất trong mỗi trial; TPE xếp các checkpoint đó bằng **canonical validation mAP50–95**. Winner và checkpoint hash được ghi vào `$RL_YOLO_TPE_DIR/evaluation.json`.

### 3. Tạo preference bank và fine-tune DPO

Sau khi HPO hoàn tất thành công, kiểm tra nguồn TPE cho DPO:

```bash
"$RL_YOLO_PYTHON" -m scripts.run_kb2_dpo \
  --tpe-root "$RL_YOLO_TPE_DIR" \
  --device cuda:0 \
  --check-only
```

Chạy DPO với recipe có lịch giảm LR:

```bash
"$RL_YOLO_PYTHON" -m scripts.run_kb2_dpo \
  --tpe-root "$RL_YOLO_TPE_DIR" \
  --device cuda:0 \
  --steps 15000 \
  --seed 42 \
  --dpo-weight 0.03 \
  --beta 0.1 \
  --background-weight 0.5 \
  --lr 0.000001 \
  --lr-drop-step 1000 \
  --lr-drop-factor 0.1 \
  --eval-interval 1000 \
  --early-eval-interval 250 \
  --early-eval-until 2000 \
  --output-root "$RL_YOLO_DPO_DIR"
```

Pipeline tự lấy winner của **run TPE vừa chạy**, tạo preference bank mới từ tập train, rồi fine-tune. Lệnh full pipeline chủ động bỏ `--preferences` để sinh bank phù hợp với winner mới. Nếu bỏ `--tpe-root`, CLI sẽ dùng run TPE lịch sử được cấu hình trong code.

LR giữ ở `1e-6` đến hết update 1.000 và giảm còn `1e-7` từ update 1.001. Validation chạy mỗi 250 update đến mốc 2.000, sau đó mỗi 1.000 update. Chọn `best.pt` theo validation mAP50–95; checkpoint TPE tại step 0 cũng là một ứng viên.

### 4. Đánh giá model đã chốt trên test

Sau khi DPO hoàn tất và đã chốt `best.pt`, chạy:

```bash
"$RL_YOLO_PYTHON" -m scripts.evaluate_pipeline \
  --tpe-root "$RL_YOLO_TPE_DIR" \
  --checkpoint "$RL_YOLO_DPO_DIR/dpo/best.pt" \
  --split test \
  --device cuda:0 \
  --output "$RL_YOLO_DPO_DIR/test.json"
```

File `test.json` chứa metric, split, checkpoint hash và dataset identity. Test được dùng để đánh giá model đã chốt; việc chọn trial và checkpoint diễn ra trên validation.

## Đầu ra của pipeline

```text
<TPE_DIR>/
├── manifest.json
├── evaluation.json                 # Winner TPE và bảng điểm các trial
├── comparison.csv
└── tpe/
    ├── trial_0000/
    │   ├── trial_spec.json
    │   ├── result.json
    │   └── selected_best.pt
    └── trial_XXXX/                 # Các trial tiếp theo

<DPO_DIR>/
├── preferences/                    # Preference bank của winner TPE
├── dpo/
│   ├── best.pt                     # Checkpoint được chọn trên validation
│   ├── last.pt                     # Checkpoint sau update cuối
│   └── metrics.jsonl
├── comparison.json                 # So sánh TPE và DPO; thêm S0 nếu có baseline
├── completed.json
├── run.log
└── test.json                       # Được tạo ở bước đánh giá test
```

Checkpoint DPO được lưu dưới dạng `state_dict`; dùng `scripts.evaluate_pipeline` cùng `--tpe-root` để nạp lại trên đúng kiến trúc/reference TPE.

## Cấu hình và tùy chọn

| File hoặc tùy chọn | Ý nghĩa |
|---|---|
| `configs/pest.yaml` trong KB3 | Đường dẫn dataset, split và tên lớp |
| `configs/train_yolov8n.yaml` trong KB3 | Recipe gốc đã chuyển từ config supervised KB1 |
| `configs/kb3_tpe.yaml` trong KB3 | Ngân sách TPE, sampler seed và phạm vi tìm cục bộ |
| `configs/kb3_default.yaml` trong KB3 | Bounds và giá trị gốc của search space |
| TPE `--trials N` | Tổng ngân sách trial; mặc định 4, ví dụ full pipeline dùng 8 |
| DPO `--steps N` | Số optimizer update; mặc định 15.000 |
| DPO `--dpo-weight` | Trọng số λ; CLI mặc định 0,1, hướng dẫn trên chọn rõ 0,03 |
| DPO `--lr-drop-step`, `--early-eval-interval` | Bật lịch LR/lịch đánh giá; mặc định CLI không bật |
| DPO `--preferences PATH` | Dùng lại bank đã xác minh với cùng source TPE, dữ liệu và code |

Các CLI hỗ trợ `--device cpu` khi cần kiểm tra trên CPU. Các launcher tương đương là `bash kb3_hyperparameter_optimization/run_all_kb3.sh ...` và `bash kb2_preference_optimization/run_hybrid_kb3_kb2.sh ...`.

### Tiếp tục HPO

Với run được tạo bởi cùng code/config/dữ liệu/môi trường, có thể tiếp tục hoặc tăng tổng ngân sách TPE:

```bash
"$RL_YOLO_PYTHON" -m kb3_hyperparameter_optimization.quality.tpe_pipeline \
  --model yolov8n \
  --device 0 \
  --trials 8 \
  --output-dir "$RL_YOLO_TPE_DIR" \
  --resume
```

Fingerprint của run TPE trước đợt dọn repo vẫn được giữ nguyên; dùng output mới khi chạy HPO bằng code hiện tại. DPO hiện chưa hỗ trợ resume; một lượt DPO mới cần output riêng.

## Kiểm thử

Chạy bộ test liên quan pipeline:

```bash
"$RL_YOLO_PYTHON" -m pytest \
  kb2_preference_optimization/tests \
  kb3_hyperparameter_optimization/tests
```

Chạy smoke TPE trên dữ liệu tổng hợp nhỏ để kiểm tra pretrained transfer, 4 trial, resume và xuất kết quả:

```bash
OMP_NUM_THREADS=4 "$RL_YOLO_PYTHON" \
  -m kb3_hyperparameter_optimization.tests.tpe_smoke
```

Smoke là kiểm tra kỹ thuật. Kết quả kiểm tra sau khi dọn repo nằm trong [cleanup_verification.json](artifacts/cleanup_verification.json).

Xem [ghi chú bàn giao](docs/HANDOVER.md) để tìm artifact hiện có, sử dụng bank đã chuyển đổi và hiểu các giới hạn tương thích của kết quả lịch sử.
