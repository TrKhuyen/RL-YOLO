# KB3: TPE-HPO cho YOLOv8n

Entry point: `python -m kb3_hyperparameter_optimization.quality.tpe_pipeline`.

Config thuộc HPO:

- `configs/pest.yaml`: 28 class và dataset split.
- `configs/train_yolov8n.yaml`: recipe huấn luyện gốc, gồm pretrained, SGD, epochs=200, patience=30, seed=0, batch=16, input=640 và augmentation.
- `configs/kb3_tpe.yaml`: ngân sách TPE, sampler seed và phạm vi tìm cục bộ.
- `configs/kb3_default.yaml`: bounds và giá trị gốc của search space.

Mỗi trial nạp lại cùng pretrained; chỉ `lr0` và `weight_decay` thay đổi. Momentum, augmentation và cách chọn native best giữ nguyên. TPE xếp các checkpoint bằng canonical validation mAP50–95. `--device cpu` hoặc `--device 0` đổi thiết bị thực thi. Không yêu cầu checkpoint/code KB1 để tìm kiếm mới.

`--trials N` là tổng ngân sách; `--resume` chỉ tiếp tục run có code/data/config/dependencies khớp. Pipeline hiện chỉ hỗ trợ YOLOv8n. Các nhánh PPO/bandit/random-search/segmented training đã được loại.

Tên protocol và một số khóa `kb1_*` còn giữ để đọc artifact lịch sử; chúng không phải import hoặc phụ thuộc vào thư mục KB1.

Xem [README root](../README.md) và [ghi chú bàn giao](../docs/HANDOVER.md).
