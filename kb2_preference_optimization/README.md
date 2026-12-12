# KB2: DPO sau TPE-HPO

Entry point: `python -m scripts.run_kb2_dpo`, hoặc `bash kb2_preference_optimization/run_hybrid_kb3_kb2.sh`.

- `hybrid/`: resolve winner TPE theo trial ID/hash, tạo preference bank, train/evaluate với LR cố định.
- `hybrid_schedule/`: cùng pipeline với lịch LR và lịch validation dày ở đầu run.
- `conditional/`: policy Bernoulli keep/drop, GT judge, sampler và validation diagnostics dùng chung.
- `conditional_bg/loss.py`: giữ foreground loss và điều chỉnh trọng số background.
- `conditional_strength/selection.py`: báo các checkpoint Pareto theo AP/precision/recall.
- `adapter.py`, `data.py`, `metrics.py`, `artifacts.py`, `diagnostics.py`, `quality.py`: thành phần nền tảng còn dùng.

Chỉ chạy nhánh DPO khởi tạo từ TPE. Không có native-only hoặc S0-only launcher. Loss vẫn là native detection + λDPO; backbone/neck/regression và BN statistics đóng băng.

`--tpe-root` chọn một TPE run hoàn tất. `--preferences` dùng bank đã có fingerprint khớp code hiện tại; bỏ cờ để tạo bank mới. Artifact lịch sử không bị đổi nội dung. Có thể chuyển bank bằng `python -m scripts.migrate_preferences`; công cụ tạo bản mới và replay toàn bộ cặp trước khi chấp nhận.

Lệnh chạy và cấu hình trong [README root](../README.md); artifact và kết quả kiểm tra trong [ghi chú bàn giao](../docs/HANDOVER.md).
