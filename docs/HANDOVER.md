# Bàn giao pipeline TPE-HPO → DPO

Repo đã bỏ code KB1 và các nhánh nghiên cứu ngoài pipeline YOLOv8n. `do_an/` và `notebooks/` giữ nguyên. Các file trong `docs/report_final/assets/` và bốn SVG mà slide đang dùng được giữ để notebook/slide tiếp tục tìm được nguồn cũ.

## Config và code dùng chung

`kb3_hyperparameter_optimization/configs/train_yolov8n.yaml` kế thừa recipe từ `kb1_reward_guided_training/checkpoint_based/yolov8n/args.yaml`. Các giá trị huấn luyện, native early stopping, seed, batch, loss và augmentation được giữ nguyên; đường dẫn được chuyển về repo. `configs/pest.yaml` thuộc HPO.

`common/` chứa canonical evaluator, dataloader, adapter/postprocessing và provenance. Không còn runtime import KB1. Baseline supervised chỉ dùng để đối chiếu khi artifact có mặt; một TPE search mới và DPO từ winner không yêu cầu code hoặc checkpoint KB1.

Dataset identity lịch sử bao gồm bytes YAML cũ. `artifacts/baseline/data_config.yaml` giữ nguyên bản đó. `common.provenance` chỉ giữ identity khi config mới khác đường dẫn root; thay đổi class/split/config khác sẽ tạo identity khác và bị artifact cũ từ chối. Không thay hash trong manifest lịch sử.

## Artifact được giữ

- `artifacts/baseline/yolov8n/`: `weights/best.pt`, `args.yaml`, `supervised_manifest.json` để đối chiếu S0.
- `artifacts/archive/kb1/`: các thư mục checkpoint/result KB1 đã chuyển nguyên vẹn khỏi thư mục code. Archive được loại khỏi Git/package.
- `kb3_hyperparameter_optimization/checkpoint_hyperparameter_optimization/quality/tpe_kb1_pretrained_v2/yolov8n/`: TPE lịch sử, winner trial 2.
- `kb2_preference_optimization/outputs/yolov8n_hybrid_schedule_s42_20261106_trial3/`: model được chọn trong báo cáo, best tại step 500.
- `kb2_preference_optimization/outputs/yolov8n_hybrid_schedule_s42_lambda003_60000_20261202/`: lượt 60k mới hơn và kết quả đánh giá liên quan.
- Các output cũ khác, dataset, pretrained root, môi trường `.venv*` và `.kb1-tools/` được giữ.

Code, dataset và artifact là các phần riêng. File `.pt`, dữ liệu ảnh và output lớn không được đóng gói vào wheel. Cần mang chúng theo nếu muốn chạy lại từ dữ liệu/checkpoint hiện có.

## Preference bank sau khi chuyển code

Fingerprint code đã thay đổi nên bank cũ không được gắn nhãn lại trong cùng thư mục. Đã tạo bản mới:

```text
kb2_preference_optimization/outputs/handover_preferences_v1/
```

Nguồn là `outputs/yolov8n_hybrid_tpe2_s42_20261105_180813_658387/preferences/`. Công cụ đã kiểm reference model hash, dataset identity, runtime, hash pairs/contexts, rồi replay **toàn bộ 773 cặp** bằng reference TPE và GT judge. Sai lệch logit lớn nhất trên CPU: `1.8298625946044922e-05`, nhỏ hơn ngưỡng replay cũ `0.002`. Manifest mới lưu provenance cũ và kết quả kiểm lại; bank gốc không bị chỉnh sửa.

Dùng bản mới với TPE run lịch sử:

```bash
bash kb2_preference_optimization/run_hybrid_kb3_kb2.sh --device cuda --steps 15000 --dpo-weight 0.03 --background-weight 0.5 --lr-drop-step 1000 --early-eval-interval 250 --early-eval-until 2000 --preferences kb2_preference_optimization/outputs/handover_preferences_v1
```

Để chuyển bank khác:

```bash
.venv-ubuntu/bin/python -m scripts.migrate_preferences --bank PATH_TO_OLD_BANK --output PATH_TO_NEW_BANK --device cpu
```

Công cụ chỉ chấp nhận cùng source TPE, dữ liệu, objective và runtime. Nếu chúng thay đổi, tạo bank mới từ winner TPE. Không dùng bank của một TPE run cho winner của run khác.

## Kiểm tra sau khi dọn

- Test cho dữ liệu/metric, keep/drop DPO, background loss, sampler, source/hash, CLI, lịch LR, TPE proposals/resume và pretrained trainer.
- TPE smoke: 4 trial, tổng 12 epoch trên dữ liệu tổng hợp; khởi tạo pretrained giống nhau; resume từ 2 lên 4 trial; evaluate không train lại; từ chối snapshot bị chỉnh sửa.
- DPO smoke: LR cố định với bank mới sinh từ 16 ảnh train, và scheduled LR với bank 773 cặp; mỗi luồng 2 update và validation giới hạn 2 ảnh. Frozen state/reference không đổi; checkpoint được lưu.
- So trước/sau trên 2 ảnh validation: preprocessing và prediction của S0/TPE/DPO bằng nhau từng giá trị. AST của vòng optimizer ở hai trainer DPO không đổi.
- Preflight TPE/DPO và launcher shell chạy trên CPU; package wheel có `common`, config HPO và các entrypoint cần thiết, không mang nhánh legacy, runs hoặc weights.

Các smoke là kiểm tra kỹ thuật, không phải kết quả chất lượng mới. Phiên dọn code không có CUDA nên chưa chạy lại integration GPU hoặc huấn luyện dài. Kết quả kiểm tra được ghi trong `artifacts/cleanup_verification.json`; danh sách xóa/chuyển nằm trong `artifacts/cleanup_changes.json`.

## Giới hạn tương thích

Run TPE lịch sử vẫn giữ fingerprint trước khi dọn, vì vậy không resume nó bằng code mới. Dùng output mới khi chạy lại HPO. Các checkpoint cũ vẫn được đọc bằng `scripts.evaluate_pipeline`; chương trình kiểm source TPE, dataset và frozen state của checkpoint DPO.

Các tên protocol/khóa metadata như `kb1_*` được giữ để đọc artifact lịch sử. Chúng không yêu cầu thư mục KB1. Các tài liệu thiết kế trong `do_an/` có thể nhắc đường dẫn KB1 cũ; code/model hiện dùng các vị trí đã nêu ở trên.
