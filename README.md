# NFL Big Data Bowl 2027 — Combine to NFL Performance (Beyond the Stopwatch)

Dự án phân tích dữ liệu và học máy liên kết dữ liệu cảm biến 10 Hz tại **NFL Scouting Combine** với hiệu suất thi đấu thực tế tại **NFL Regular Season (2023–2025)**.

## Cấu trúc thư mục dự án

```text
nfl_bdb_2027/
├── data_raw/                  # Đặt 9 file CSV từ Kaggle (~2.31 GB, KHÔNG commit lên Git)
├── data_processed/            # target_players, combine_features, nfl_performance, master_table (.parquet hoặc .csv.gz)
├── src/
│   ├── __init__.py
│   ├── io_utils.py            # Dual-Format I/O (.parquet <-> .csv.gz)
│   ├── day1_schema_probe.py   # Script kiểm tra UNV-01..UNV-10 & tạo target_players
│   ├── combine_kinematics.py  # TV1: PLAYER-only, Centered MA + np.gradient
│   ├── nfl_etl_metrics.py     # TV2: Streaming ETL (DuckDB/Polars hoặc pandas+sqlite3)
│   └── lodo_modeling.py       # TV3: LODO-CV, UDFAImputer, Bootstrap, SHAP, Leakage Audit
├── tests/
│   ├── __init__.py
│   └── test_data_contract_and_leakage.py
├── notebooks/
│   └── final_submission.ipynb # Public Kaggle Notebook Gate #2
├── figures/                   # Lưu < 10 biểu đồ chuẩn Kaggle & hình báo cáo lớp
├── outputs/                   # summary.json, model_comparison.csv, oof_predictions.csv
├── .gitignore
└── requirements.txt
```

## Phân công nhánh Git (3 thành viên)

| Thành viên | Nhánh Git | Phụ trách chính |
| :--- | :--- | :--- |
| **TV 1** | `feat/tv1-combine` | Làm sạch & trích xuất động học Combine 10 Hz (`src/combine_kinematics.py`) |
| **TV 2** | `feat/tv2-nfl-etl` | Streaming ETL dữ liệu NFL & chuẩn hóa chỉ số thực chiến (`src/nfl_etl_metrics.py`) |
| **TV 3** | `feat/tv3-modeling` | LODO-CV, mô hình hóa, SHAP, kiểm định & biên tập Notebook (`src/lodo_modeling.py`, `notebooks/final_submission.ipynb`) |

## Quy tắc bắt buộc cho cả nhóm

1. **Dữ liệu gốc (`data_raw/`):** Tải 9 file CSV từ cuộc thi [NFL Big Data Bowl 2027](https://www.kaggle.com/competitions/nfl-big-data-bowl-2027) và đặt vào `data_raw/`. Tuyệt đối không commit file `.csv`, `.parquet`, `.sqlite`, `.csv.gz` dung lượng lớn lên Git (đã được chặn trong `.gitignore`).
2. **Quy trình Git hàng ngày:**
   ```powershell
   git fetch origin
   git merge origin/main
   ```
   Làm việc trên đúng nhánh `feat/tvX-...` được giao và tạo Pull Request về `main` tại các mốc đồng bộ.
3. **Tài liệu hướng dẫn chi tiết:** Xem toàn bộ bộ cẩm nang triển khai A–Z, kiểm định chéo và tiêu chí nghiệm thu trong thư mục [`docs/`](docs/).
