# 04. Cẩm Nang Triển Khai Chi Tiết Từ A–Z Cho TV1, TV2, TV3 (Chuẩn Y3–Y4 DS)

> **Tài liệu:** `04_cam_nang_trien_khai_az_tv1_tv2_tv3.md` (Milestone M3A — Đáp ứng Yêu cầu R4 Phần A)  
> **Đối tượng sử dụng:** Nhóm 3 sinh viên năm 3–4 ngành Khoa học Dữ liệu (**TV1, TV2, TV3**) triển khai đồ án & dự thi **NFL Big Data Bowl 2027** (Open & University Track, hạn nộp `06/01/2027`).  
> **Nguồn chuẩn đã đồng bộ bắt buộc (`01_...md`, `02_...md`, `03_...md`):**
> - **Hướng đề tài khóa:** Chính = **Wide Receiver (`WR`, `n ~ 106`)** | Dự phòng #1 = **DL/EDGE (`n ~ 113`)** | Loại `DB` (`n ~ 113`, cắt cụt drill `6.0s` năm `2024`) | `OL` (`n ~ 121`) dự phòng cuối.
> - **5 Chỉ thị đồng bộ (`XREF-01..XREF-05`):**
>   1. **`XREF-01` (UDFA):** Không đưa `draft_overall_pick` vào `SimpleImputer(strategy="median")`; điền tất định bên trong Train fold bằng `max_pick_in_train + 5` (vd `265`, sau Vòng 7) kèm biến cờ `is_udfa = 1`.
>   2. **`XREF-02` (Shrinkage vs Unshrunk Target):** Chấm `LODO-CV` hoàn toàn trên tỷ lệ Layer-1 thực tế **chưa co rút** (`n_routes >= 50` `[CHƯA XÁC THỰC / CẦN KIỂM TRA TRÊN DATA THỰC]`, kiểm tra độ nhạy `30/50/75`), truyền `sample_weight = clip(sqrt(n_routes))` trong `.fit()`; công thức Empirical Shrinkage $\hat{\theta}_i$ chỉ dùng cho bảng xếp hạng Case Study (`05_...md`).
>   3. **`XREF-03` (Cổng Pivot M2 3 vùng):** **GO** (`Δρ > 0`, `OOF Spearman ρ >= 0.25`, `CI_low > -0.02` và $P(\text{win}) \ge 75\%$); **VÙNG XÁM** ($50\% \le P(\text{win}) < 75\%$ hoặc `CI_low <= -0.02` $\to$ kiểm tra `game_tracking` tốc độ `p95`/burst trong `<= 1 ngày`); **HARD PIVOT** (`OOF R² < 0.02`, `OOF ρ < 0.15`, $P(\text{win}) < 50\%$ trên mọi mô hình $\to$ chuyển `DL/EDGE`).
>   4. **`XREF-04` (Chống p-hacking):** Bước 0 chốt **1 Target WR chính** (`avg_separation_at_pass_forward`, dự phòng nội WR `yards_per_route_run`) dựa hoàn toàn vào kiểm tra non-null Ngày 1–2 trước khi chạy mô hình, và **1 Metric chính duy nhất (`OOF Spearman ρ`)** (báo cáo kèm `OOF RMSE`, `OOF R²`).
>   5. **`XREF-05` (Bộ mô hình chuẩn Y3–Y4 DS):** Chỉ sử dụng `Baseline_Ridge` (Draft+Stopwatch), `Kinematics_Only_Ridge` (`cb_*` only), và 5 mô hình đầy đủ: `Linear_Ridge`, `ElasticNet`, `Spline_Ridge` (`SplineTransformer(degree=2, n_knots=3, include_bias=False)` + `Ridge`), `RandomForestRegressor(max_depth=3, min_samples_leaf=10)`, `LGBMRegressor(max_depth=3, num_leaves=7, min_child_samples=12)` + `SHAP` + `permutation_importance` (`seed=42`). Toàn bộ các kỹ thuật hậu đại học/hộp đen đã loại bỏ theo `03_...md`.
> - **Môi trường & Chống tự bịa:** Python `3.12.2` cục bộ đã cài `numpy`, `pandas`, `scipy`, `sklearn`, `matplotlib`, `seaborn`, `sqlite3`, `lightgbm`, `xgboost`, `shap`, `statsmodels`, `torch`, nhưng **thiếu `duckdb`, `polars`, `pyarrow`, `fastparquet`**. Toàn bộ script ETL hỗ trợ cả Kaggle (`DuckDB`/`Polars`/`.parquet`) lẫn local fallback (`pandas(chunksize=200_000) + sqlite3 + .csv.gz`). SLA `< 2 phút` của PDF trang 5 gắn nhãn `[CHƯA XÁC THỰC / CẦN KIỂM TRA TRÊN DATA THỰC]`.

---

## 1. Bước 0 (Ngày 1–2 — Cả Nhóm): Khởi Tạo Hạ Tầng, Kiểm Chứng 10 Giả Định `UNV-01..UNV-10` & Tạo `target_players`

Trước khi TV1, TV2, TV3 tách nhánh làm việc song song, cả nhóm bắt buộc hoàn thành **4 thao tác khóa Bước 0** trong 2 ngày đầu tiên.

### 1.1. Thiết lập cấu trúc thư mục & Git 3 nhánh (`main` + 3 nhánh thành viên)

Tổ chức cây thư mục đúng Data Contract v2 (`01_...md` §6.1):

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

Lệnh thiết lập Git trên PowerShell:

```powershell
git init
# Thêm data_raw/, data_processed/*.sqlite, __pycache__/ vào .gitignore trước khi commit
git checkout -b main
git add .gitignore requirements.txt src/__init__.py tests/__init__.py
git commit -m "chore: init repo structure and Data Contract v2"

# Tạo 3 nhánh song song cho 3 thành viên
git checkout -b feat/tv1-combine main
git checkout -b feat/tv2-nfl-etl main
git checkout -b feat/tv3-modeling main
git checkout main
```

> **Quy tắc merge Git:** Mọi nhánh chỉ được merge vào `main` sau khi qua kiểm tra chéo (TV1 viết test cho contract; TV2/TV3 review PR) và `python -m unittest discover -s tests -v` pass 100%.

---

### 1.2. Kiểm tra môi trường thực tế & cấu hình Dual-Format I/O

Chạy đoạn lệnh sau trên máy cá nhân (và trên Kaggle Notebook) để biết môi trường đang hỗ trợ `.parquet`/`DuckDB`/`Polars` hay chạy chế độ fallback `sqlite3` + `.csv.gz`:

```powershell
python -c "import importlib.util, sys; pkgs=['numpy','pandas','scipy','sklearn','lightgbm','shap','sqlite3','duckdb','polars','pyarrow','fastparquet']; print('Python:', sys.version.split()[0]); print({p: importlib.util.find_spec(p) is not None for p in pkgs})"
```

- **Trên Kaggle Notebook (nếu `pyarrow=True`, `duckdb=True`):** Dùng `.parquet` và đọc `game_tracking_*.csv` bằng `DuckDB`/`Polars`.
- **Trên máy Windows Python `3.12.2` cục bộ (`duckdb=False`, `polars=False`, `pyarrow=False`):** Sử dụng tự động hàm `save_table()` / `load_table()` trong `src/io_utils.py` (Mục 3.1) để đọc/ghi `.csv.gz` và xử lý streaming qua `pandas.read_csv(..., chunksize=200_000)` + `sqlite3`.

---

### 1.3. Chạy `src/day1_schema_probe.py` kiểm định `UNV-01..UNV-10` & tạo `target_players`

Do workspace hiện chưa chứa 9 file CSV gốc (~2.31 GB), `10` thông số chi tiết được liệt kê trong Sổ đăng ký `[CHƯA XÁC THỰC / CẦN KIỂM TRA TRÊN DATA THỰC]` (`02_...md` §4: `UNV-01` đến `UNV-10`) **bắt buộc phải được kiểm chứng ngay Ngày 1–2** bằng script chỉ-đọc dưới đây.

```python
"""src/day1_schema_probe.py
Kiem tra toan bo UNV-01..UNV-10 tren du lieu BDB 2027 thuc te va tao target_players.
Chay: python -m src.day1_schema_probe --data-dir data_raw --out-dir data_processed
"""

from __future__ import annotations

import argparse
import importlib.util
import json
import time
import tracemalloc
from pathlib import Path

import numpy as np
import pandas as pd

from src.io_utils import save_table


def check_environment() -> dict[str, bool]:
    pkgs = ["duckdb", "polars", "pyarrow", "fastparquet", "sqlite3", "lightgbm", "shap"]
    return {p: importlib.util.find_spec(p) is not None for p in pkgs}


def probe_unverified_items(data_dir: Path, out_dir: Path) -> dict:
    report: dict = {"env": check_environment(), "checks": {}}

    players = pd.read_csv(data_dir / "players.csv")
    combine_res = pd.read_csv(data_dir / "combine_results.csv")
    games = pd.read_csv(data_dir / "games.csv")
    pp = pd.read_csv(data_dir / "player_play.csv")
    pcs = pd.read_csv(data_dir / "player_career_successes.csv")
    ct_header = pd.read_csv(data_dir / "combine_tracking.csv", nrows=0)
    ct_all_cols = ct_header.columns.tolist()
    report["checks"]["UNV-07_combine_tracking_columns"] = ct_all_cols
    attempt_col = next((c for c in ["attempt_id", "attempt", "rep", "trial"] if c in ct_all_cols), None)
    ct_usecols = ["nfl_id", "entity_type", "drill_name", "frame_id", "x", "y"]
    if attempt_col:
        ct_usecols.append(attempt_col)
    ct_head = pd.read_csv(data_dir / "combine_tracking.csv", usecols=ct_usecols)

    # UNV-01: Ty le non-null separation_at_pass_forward & cushion theo vi tri
    pp_pos = pp.merge(players[["nfl_id", "position"]], on="nfl_id", how="left")
    unv01 = {}
    for pos in ["WR", "TE", "DB", "CB", "S"]:
        sub = pp_pos[pp_pos["position"] == pos]
        if len(sub) > 0:
            cols = [c for c in ["separation_at_pass_forward", "cushion"] if c in sub.columns]
            unv01[pos] = {
                "n_rows": int(len(sub)),
                "non_null_rate": {c: float(sub[c].notna().mean()) for c in cols},
            }
    report["checks"]["UNV-01_receiver_metrics"] = unv01

    # UNV-02: Schema player_career_successes.csv (9 cot, 510 dong)
    report["checks"]["UNV-02_career_schema"] = {
        "shape": list(pcs.shape),
        "columns": pcs.columns.tolist(),
        "unique_nfl_id": int(pcs["nfl_id"].nunique()) if "nfl_id" in pcs.columns else None,
    }

    # UNV-03: Ten cot loc REG, rookie season va penalty huy pha
    report["checks"]["UNV-03_games_and_penalty_cols"] = {
        "games_cols": games.columns.tolist(),
        "games_season_types": games["season_type"].value_counts(dropna=False).to_dict()
        if "season_type" in games.columns
        else "MISSING_season_type_col",
        "pp_row_count": int(len(pp)),
        "pp_candidate_filter_cols": [
            c
            for c in pp.columns
            if any(k in c.lower() for k in ["season", "week", "penalt", "null", "route", "snap", "blitz", "press"])
        ],
    }

    # UNV-04 & UNV-09: 497/510 active, is_udfa, Combine PLAYER opt-out MNAR
    active_ids = set(pp["nfl_id"].dropna().unique())
    ct_player = ct_head[ct_head["entity_type"] == "PLAYER"]
    ct_player_ids = set(ct_player["nfl_id"].dropna().unique())

    tp = players.copy()
    tp["is_nfl_active"] = tp["nfl_id"].isin(active_ids).astype(int)
    tp["is_udfa"] = tp["draft_overall_pick"].isna().astype(int)
    tp["has_combine_tracking"] = tp["nfl_id"].isin(ct_player_ids).astype(int)

    # Ghep them co MNAR tu combine_results (neu co cot forty/three_cone/shuttle)
    merge_cols = [c for c in ["nfl_id", "forty", "three_cone", "cone", "shuttle", "vertical", "broad_jump"] if c in combine_res.columns]
    if "nfl_id" in merge_cols and len(merge_cols) > 1:
        tp = tp.merge(combine_res[merge_cols].drop_duplicates("nfl_id"), on="nfl_id", how="left")
    for c in ["forty", "three_cone", "cone", "shuttle"]:
        if c in tp.columns:
            tp[f"has_{c}"] = tp[c].notna().astype(int)

    cohort_summary = {}
    for pos in ["WR", "DL", "EDGE", "DE", "DT", "DB", "CB", "S", "OL", "OT", "OG", "C"]:
        sub = tp[tp["position"] == pos]
        if len(sub) > 0:
            cohort_summary[pos] = {
                "total": int(len(sub)),
                "active_nfl": int(sub["is_nfl_active"].sum()),
                "has_combine_player": int(sub["has_combine_tracking"].sum()),
                "both_active_and_combine": int(((sub["is_nfl_active"] == 1) & (sub["has_combine_tracking"] == 1)).sum()),
                "udfa_count": int(sub["is_udfa"].sum()),
            }
    report["checks"]["UNV-04_09_cohort_and_mnar"] = cohort_summary

    # UNV-06: Kiem tra phan phoi so route WR va 2.497 / 1.750 lech khoa tren tap player_play CHUA LOC
    if "was_running_route" in pp_pos.columns:
        wr_routes = (
            pp_pos[(pp_pos["position"] == "WR") & (pp_pos["was_running_route"] == 1)]
            .groupby("nfl_id")
            .size()
        )
        report["checks"]["UNV-06_wr_route_quantiles"] = wr_routes.quantile([0.1, 0.25, 0.5, 0.75, 0.9]).to_dict()

    pp_all_keys = set(zip(pp["game_id"], pp["play_id"], pp["nfl_id"]))
    wr_te_fb_ids = set(players.loc[players["position"].isin(["WR", "TE", "FB"]), "nfl_id"])
    gt_wr_te_fb_keys: set[tuple[int, int, int]] = set()
    gt_all_keys: set[tuple[int, int, int]] = set()
    for yr in (2023, 2024, 2025):
        gt_p = data_dir / f"game_tracking_{yr}.csv"
        if not gt_p.exists():
            continue
        for chunk in pd.read_csv(gt_p, usecols=["game_id", "play_id", "nfl_id"], chunksize=200_000):
            keys_chunk = list(zip(chunk["game_id"], chunk["play_id"], chunk["nfl_id"]))
            gt_all_keys.update(keys_chunk)
            sub_wt = chunk.loc[chunk["nfl_id"].isin(wr_te_fb_ids)]
            gt_wr_te_fb_keys.update(zip(sub_wt["game_id"], sub_wt["play_id"], sub_wt["nfl_id"]))
    report["checks"]["UNV-06_unfiltered_join_audit"] = {
        "unfiltered_pp_rows": int(len(pp_all_keys)),
        "pp_missing_tracking_global": int(len(pp_all_keys - gt_all_keys)),          # Doi chieu moc 1.750
        "wr_te_fb_tracking_missing_from_pp": int(len(gt_wr_te_fb_keys - pp_all_keys)),  # Doi chieu moc 2.497
    }

    # UNV-07: Kiem tra thoi luong drill theo tung attempt doc lap (khong gop frame giua cac attempt)
    ct_wr = ct_player.merge(players[["nfl_id", "position", "draft_year"]], on="nfl_id", how="inner")
    ct_wr = ct_wr[ct_wr["position"] == "WR"].copy()
    if not ct_wr.empty:
        ct_wr = ct_wr.sort_values(["nfl_id", "drill_name"], kind="mergesort")
        if attempt_col and attempt_col in ct_wr.columns:
            ct_wr["_attempt_seg"] = ct_wr[attempt_col]
        else:
            ct_wr["_attempt_seg"] = ct_wr.groupby(["nfl_id", "drill_name"], sort=False)["frame_id"].transform(
                lambda s: (s.diff().fillna(1) <= 0).cumsum()
            )
        dur = (
            ct_wr.groupby(["draft_year", "drill_name", "nfl_id", "_attempt_seg"], as_index=False)["frame_id"]
            .count()
            .assign(duration_s=lambda d: d["frame_id"] * 0.1)
        )
        dur_summary = (
            dur.groupby(["draft_year", "drill_name"])["duration_s"]
            .agg(["count", "median", "min", "max"])
            .reset_index()
            .to_dict(orient="records")
        )
        report["checks"]["UNV-07_wr_combine_durations"] = dur_summary

    # UNV-08: Benchmark doc chunked game_tracking_2025.csv (975.20 MB)
    gt25_path = data_dir / "game_tracking_2025.csv"
    if gt25_path.exists():
        tracemalloc.start()
        t0 = time.perf_counter()
        n_rows = 0
        matched_keys = set()
        for chunk in pd.read_csv(gt25_path, usecols=["game_id", "play_id", "nfl_id"], chunksize=200_000):
            n_rows += len(chunk)
            sub_k = chunk[chunk["nfl_id"].isin(set(tp.loc[tp["position"] == "WR", "nfl_id"]))]
            matched_keys.update(zip(sub_k["game_id"], sub_k["play_id"], sub_k["nfl_id"]))
        elapsed_s = time.perf_counter() - t0
        _, peak_bytes = tracemalloc.get_traced_memory()
        tracemalloc.stop()
        report["checks"]["UNV-08_gt2025_chunked_benchmark"] = {
            "rows_read": int(n_rows),
            "elapsed_seconds": round(elapsed_s, 2),
            "peak_python_mb": round(peak_bytes / (1024 * 1024), 2),
            "wr_tracking_keys_2025": int(len(matched_keys)),
        }

    # UNV-05: Kiem tra quy uoc goc o, dir tren 2 pha mau (play_direction right vs left)
    if gt25_path.exists():
        sample_gt = pd.read_csv(gt25_path, nrows=50_000)
        angle_cols = [c for c in ["play_direction", "x", "y", "s", "dir", "o", "frame_id"] if c in sample_gt.columns]
        report["checks"]["UNV-05_sample_tracking_cols"] = angle_cols

    # UNV-09 (bo sung): Logic DL/EDGE 3 trang thai tren player_play
    dl_cols = [c for c in ["blitzing", "pass_result", "quick_pressure", "time_to_pressure", "player_get_off"] if c in pp.columns]
    report["checks"]["UNV-09_dl_col_values"] = {
        c: pp[c].value_counts(dropna=False).head(10).to_dict() for c in dl_cols
    }

    # Luu target_players & bao cao probe
    out_dir.mkdir(parents=True, exist_ok=True)
    save_table(tp, out_dir / "target_players")
    (out_dir / "day1_probe_report.json").write_text(
        json.dumps(report, indent=2, default=str, ensure_ascii=False),
        encoding="utf-8",
    )
    print(f"[OK] Saved target_players ({len(tp)} rows) and day1_probe_report.json to {out_dir}")
    return report


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--data-dir", type=Path, default=Path("data_raw"))
    parser.add_argument("--out-dir", type=Path, default=Path("data_processed"))
    args = parser.parse_args()
    probe_unverified_items(args.data_dir, args.out_dir)
```

---

### 1.4. Biên bản chốt Target & Metric chính ngay cuối Ngày 2 (`XREF-04`)

Ngay khi `day1_probe_report.json` sinh ra (và **tuyệt đối trước khi chạy bất kỳ mô hình nào**):
1. **Kiểm tra `UNV-01` trên WR:**
   - Nếu tỷ lệ non-null của `separation_at_pass_forward` trên các pha WR chạy route đạt chuẩn (ví dụ `>= 60%` `[CHƯA XÁC THỰC]` và có mặt trên đại đa số pha ném bóng tới WR/coverage chứ không chỉ bị khuyết nặng), **chốt `avg_separation_at_pass_forward`** làm **Target chính duy nhất của WR**.
   - Nếu `separation_at_pass_forward` bị thiếu nặng hoặc chỉ ghi nhận khi WR là mục tiêu ném bóng trực tiếp (gây lệch chọn mẫu), **chốt ngay dự phòng nội WR là `yards_per_route_run`** (`total_receiving_yards / total_routes_run`).
2. **Chốt `1` Metric chính duy nhất (`XREF-04`):** **`OOF Spearman ρ`** trên `LODO-CV` (`2023 / 2024 / 2025`), kèm `OOF RMSE` và `OOF R²` làm chỉ số phụ trợ.
3. **Kiểm tra sớm Cổng A (`01_...md` §3.3):** Nếu tổng số WR vừa có `is_nfl_active == 1` vừa có `has_combine_tracking == 1` nhỏ hơn `60` (hoặc `< 15` ở bất kỳ năm draft nào), kích hoạt chuyển sang **DL/EDGE (`n ~ 113`)** ngay từ Ngày 2 thay vì chờ Tuần 2.

---

## 2. Lộ Trình 4 Tuần (M1–M4) — 12 Thẻ Công Việc 5 Trường Chuẩn Y3–Y4 DS

Cấu trúc chuẩn 5 trường (`Mục tiêu`, `Lý thuyết nền tảng`, `Hành động cụ thể`, `Đầu vào`, `Đầu ra`) kế thừa trực tiếp từ chuẩn `credit_scoring_capstone_y3_ds/.../GUIDE_3_WEEKS.md`, tái cân bằng khối lượng công việc thực tế về mức **~33% cho mỗi thành viên TV1, TV2, TV3**.

## Tuần 1: Nền Tảng Dữ Liệu, Data Contract v2 & Chống Bẫy Kỹ Thuật (M1)

### Tuần 1 — TV1: Làm Sạch Combine Tracking (`PLAYER` vs `BALL`), Tạo `target_players` & MNAR Audit (`src/combine_kinematics.py`, `tests/`)
- **Mục tiêu:** Khóa sạch bộ mẫu `target_players` (`497/510` active, cờ `is_udfa`, cờ opt-out MNAR), tách triệt để dòng `BALL` khỏi `combine_tracking.csv` (`463.189` dòng / `6.310` attempts), kiểm định sai số lượng tử hóa `1/60 yd` (`2023–2024` vs `2025`), và dựng bộ `unittest` khóa Data Contract v2.
- **Lý thuyết nền tảng:** Bẫy #2 (`discussion/747108`) cho thấy `551` attempts `BALL` trên `54` WR/TE năm `2025` vẫn mang `nfl_id` của cầu thủ; nếu `groupby("nfl_id")` trực tiếp sẽ trộn vận tốc bóng bay vào động học cơ thể. Bẫy #8 chỉ ra tọa độ Combine `2023–2024` bị lượng tử hóa `1/60 yd` còn `2025` thì không, và 40-yd dash tracking không có timestamp xuất phát nên không khớp trực tiếp `forty`. Bẫy #9 cảnh báo opt-out mang cơ chế MNAR (cầu thủ top đầu hoặc chấn thương bỏ bài tập không ngẫu nhiên).
- **Hành động cụ thể:**
  1. Chạy `day1_schema_probe.py` cùng nhóm để tạo `target_players` (`is_nfl_active`, `is_udfa`, `has_combine_tracking`, `has_forty`, `has_3cone`, `has_shuttle`), đồng thời ghi log lý do vắng mặt của `13` cầu thủ không active (`UNV-09`).
  2. Lọc `combine_tracking.csv` theo `entity_type == 'PLAYER'`; tách `entity_type == 'BALL'` (`551` attempts năm `2025`) sang bảng phụ `combine_ball_2025_aux` và cấm đưa vào feature `LODO-CV` 2023–2025.
  3. Viết bảng audit độ dài các drill WR và kiểm tra bước nhảy tọa độ `(x, y)` giữa `2023–2024` (`1/60 yd`) vs `2025` (`UNV-07`); loại bỏ ý định tính tổng thời gian `forty` từ chuỗi tracking 40-yd dash.
  4. Khởi tạo `tests/test_data_contract_and_leakage.py` với test kiểm tra lọc `PLAYER`-only khi `BALL` có cùng `nfl_id` và kiểm tra tính duy nhất khóa chính `nfl_id`.
- **Đầu vào:** `players.csv` (`510` dòng, `10` cột), `combine_results.csv` (`18` cột), `combine_tracking.csv` (`463.189` dòng, `14` cột, không có cột `o`), `day1_probe_report.json`.
- **Đầu ra:** `data_processed/target_players` (`.parquet`/`.csv.gz`), bảng `mnar_opt_out_audit.csv`, bảng `combine_ball_2025_aux`, và các unit test Data Contract đầu tiên pass 100%.

### Tuần 1 — TV2: Xây Dựng Dual-Format Streaming ETL Cho `player_play.csv` & `game_tracking_2023..2025.csv` (`src/nfl_etl_metrics.py`)
- **Mục tiêu:** Dựng pipeline streaming chống tràn RAM (`DuckDB`/`Polars` trên Kaggle và `pandas(chunksize=200_000) + sqlite3` trên local Python `3.12.2`), lọc chuẩn Regular Season bỏ penalty hủy, kiểm chứng đảo tọa độ và góc `o`/`dir` khi `play_direction == 'left'`, và kiểm soát 2 tập khóa lệch (`2.497` & `1.750`).
- **Lý thuyết nền tảng:** Bộ `game_tracking_2023/2024/2025.csv` tổng cộng ~`22.65` triệu dòng (`12` cột, có đủ `o` và `dir`, nhưng chỉ chứa tân binh cohort `510` người nên `< 22` cầu thủ/pha bóng — tuyệt đối không tính khoảng cách liên cầu thủ). `player_play.csv` có `64` cột và `314.197` dòng thực tế (khác số `316.338` trong Data Description, không có `plays.csv`). Khi thực hiện `LEFT JOIN` từ `player_play_filtered`, ta giữ toàn bộ `1.750` dòng không có tracking (để tính chỉ số play-level) và loại khỏi target chính `2.497` khóa tracking WR/TE/FB không có trong `player_play.csv`.
- **Hành động cụ thể:**
  1. Cài đặt chế độ Dual-Engine trong `src/nfl_etl_metrics.py`: ưu tiên `DuckDB` nếu `importlib.util.find_spec("duckdb")` hợp lệ, tự động chuyển sang `pandas.read_csv(..., chunksize=200_000) + sqlite3` khi thiếu `duckdb`/`polars`.
  2. Nối `player_play.csv` với `games.csv` (`1.002` trận, `7` cột) để giữ `season_type == 'REG'`, lọc bỏ pha penalty hủy hiệu lực (theo tên cột xác thực ở `UNV-03`), và lọc **chỉ mùa tân binh** khớp `draft_year` của từng cầu thủ.
  3. Vẽ đồ thị kiểm chứng 2 pha bóng mẫu (`play_direction == 'right'` vs `'left'`) để xác nhận công thức đảo tọa độ `(120 - x, 53.3 - y)` và đảo góc `o`, `dir` (`(angle + 180) % 360`) khớp với vector vận tốc $(\Delta x, \Delta y)$ (`UNV-05`).
  4. Thực hiện đối chiếu kiểm toán lệch khóa toàn cục (`2.497` khóa `WR/TE/FB` và `1.750` dòng `player_play`) trên tập `player_play.csv` **chưa lọc** (khớp `day1_schema_probe.py`), sau đó thực hiện `LEFT JOIN` từ `player_play_reg_rookie` sang bảng tracking đã gom theo `(game_id, play_id, nfl_id)` và ghi file `etl_join_audit.json` (`UNV-06`).
- **Đầu vào:** `player_play.csv` (`140.07 MB`), `games.csv`, `game_tracking_2023/2024/2025.csv` (`319.92 / 684.69 / 975.20 MB`), `data_processed/target_players`.
- **Đầu ra:** Bộ đọc/lọc streaming chạy sạch trên Python `3.12.2` không OOM, hình kiểm chứng góc `o`/`dir` (`UNV-05`), và `etl_join_audit.json` (đo thời gian thực tế để đối chiếu SLA `< 2 phút` `[CHƯA XÁC THỰC]`).

### Tuần 1 — TV3: Thiết Kế Khung `LODO-CV`, `UDFAImputer` (`XREF-01`), Baseline Stopwatch & Chốt Target (`XREF-04`) (`src/lodo_modeling.py`)
- **Mục tiêu:** Khóa kiến trúc `LODO-CV` 3 folds (`2023/2024/2025`) không rò rỉ dữ liệu, cài đặt chuẩn `XREF-01` xử lý UDFA trong Train fold, dựng mô hình `Baseline_Ridge` (Draft + Stopwatch), và lập biên bản chốt 1 Target WR + 1 Metric chính (`XREF-04`).
- **Lý thuyết nền tảng:** Theo `XREF-01`, nếu đưa `draft_overall_pick` (null ở UDFA) vào `SimpleImputer(strategy="median")`, UDFA sẽ bị gán thành lượt chọn Vòng 4 (~120–130), làm sai thứ tự đánh giá tài năng. Do đó phải tách riêng nhánh UDFA vào custom transformer `UDFAImputer` fit trong fold để điền bằng `max_pick_in_train + 5` (sau Vòng 7) kết hợp biến nhị phân `is_udfa`. Toàn bộ `SimpleImputer(strategy="median", add_indicator=True)` (chỉ cho biến Combine) và `StandardScaler` phải bọc trong `ColumnTransformer` bên trong `sklearn.pipeline.Pipeline`.
- **Hành động cụ thể:**
  1. Kiểm tra `day1_probe_report.json` (`UNV-01`, `UNV-04`), họp cùng TV2 chốt chính thức **1 Target WR chính** (`avg_separation_at_pass_forward`, hoặc `yards_per_route_run` nếu `UNV-01` không đạt) và **1 Metric chính (`OOF Spearman ρ`)** trước khi bất kỳ mô hình nào được huấn luyện (`XREF-04`).
  2. Cài đặt lớp `UDFAImputer(offset=5)` kế thừa `BaseEstimator, TransformerMixin` và cấu hình `ColumnTransformer` 3 nhánh (`udfa_pick`, `num_combine` với `add_indicator=True`, `spline_kinematics`).
  3. Viết hàm `run_lodo_cv` chạy 3 folds theo `draft_year` (`2023`, `2024`, `2025`), thu thập OOF predictions cho `Baseline_Ridge` (chỉ dùng `draft_overall_pick_filled`, `is_udfa`, `forty`, `vertical`, `broad_jump`, `cone`, `shuttle`).
  4. Chạy kiểm định thống kê độ lệch MNAR: so sánh phân phối `draft_overall_pick` và `is_udfa` giữa nhóm có Combine tracking vs nhóm opt-out để chuẩn bị phần biện luận thiên lệch chọn mẫu.
- **Đầu vào:** `data_processed/target_players`, `combine_results.csv`, `day1_probe_report.json`.
- **Đầu ra:** Biên bản chốt Target & Metric (`XREF-04`), module `src/lodo_modeling.py` phần khung Baseline + `UDFAImputer` + `LODO-CV`, và bảng `mnar_draft_comparison.csv`.

---

## Tuần 2: Trích Xuất Đặc Trưng Động Học, Target Layer-1/3 & Cổng Quyết Định Pivot M2 (M2)

### Tuần 2 — TV1: Trích Xuất Đặc Trưng Động Học Combine 10 Hz & Kiểm Định Độ Nhạy (`src/combine_kinematics.py`)
- **Mục tiêu:** Cài đặt pipeline làm mượt trung bình trượt có tâm (`W=3` và `W=5`) + sai phân trung tâm (`np.gradient(..., 0.1)`) trên `(x, y)`, tạo bộ đặc trưng phân pha `cb_*`, và xuất bảng `combine_features` kèm `feature_dictionary.md`.
- **Lý thuyết nền tảng:** Dữ liệu Combine 10 Hz có nhiễu vị trí `15–23 cm` và không có cột `o`. Cột `dis` bị lệch `~1/3` quãng đường `(x, y)` (`discussion/751545`, `764565`), còn cột `a >= 0` không phân biệt được tăng tốc vs hãm phanh (`discussion/761103`). Phép trung bình trượt có tâm (`center=True`) đảm bảo không trễ pha (zero phase shift) và làm mượt lưới `1/60 yd` (`2023–2024`), giúp `np.gradient` thu được vận tốc $s_t$ và gia tốc có dấu $a_{\text{signed}, t}$ tin cậy mà tuyệt đối không dùng cột `dis` hay công thức `Δa/Δt` thô.
- **Hành động cụ thể:**
  1. Cài đặt `compute_combine_kinematics(df, window=3)` trên tập `entity_type == 'PLAYER'` (tách riêng từng attempt theo `attempt_id`/reset `frame_id` để không trộn frame giữa các lần chạy), tính: `cb_burst_speed_1s` (pha xuất phát `0–1s`), `cb_peak_speed_p95`, `cb_peak_accel_p95`, `cb_time_to_peak_s`, `cb_peak_decel_p05` (hãm phanh trên bài COD), và `cb_cod_speed_retention` (gán `NaN` ở bài chạy thẳng không đổi hướng $\ge 45^\circ$, chỉ lấy trung bình trên các bài COD hợp lệ; lấy `max` cho tốc độ/gia tốc/burst và `min` cho `time_to_peak`).
  2. Chạy biến thể `window=5` để kiểm tra tương quan thứ hạng Spearman giữa `W=3` và `W=5` (`UNV-07`), chứng minh đặc trưng bền vững trước nhiễu `10 Hz` và lượng tử hóa `1/60 yd`.
  3. Chuẩn bị hàm phụ trợ tính chỉ số đối xứng gương (tốc độ, góc đổi hướng tuyệt đối $|\Delta \theta_t|$) cho `PASS_RUSH_DRILL` / `PASS_RUSH_DROP` phòng trường hợp Cổng M2 kích hoạt Pivot sang `DL/EDGE`.
  4. Xuất `data_processed/combine_features` (`1 dòng/nfl_id`) và viết `feature_dictionary.md` ghi rõ đơn vị (`yd/s`, `yd/s²`), công thức, và tiền tố `cb_`.
- **Đầu vào:** `combine_tracking.csv` (`PLAYER`-only), `data_processed/target_players`.
- **Đầu ra:** `data_processed/combine_features` (`.parquet`/`.csv.gz`), `feature_dictionary.md`, và bảng `combine_window_sensitivity_w3_w5.csv`.

### Tuần 2 — TV2: Tính Target Layer-1 (`WR` & Nhánh Dự Phòng `DL/EDGE`), Tracking NFL `p95` & Chuẩn Hóa Layer-3 (`src/nfl_etl_metrics.py`)
- **Mục tiêu:** Xuất `nfl_performance` (`1 dòng/nfl_id`) chứa Target Layer-1 mùa tân binh **chưa co rút** (`XREF-02`) cho `WR`, chỉ số tốc độ/burst từ `game_tracking` trên sân NFL (Gate #1), Target Layer-3 đã chuẩn hóa `tenure_seasons`, và code sẵn nhánh fallback `DL/EDGE`.
- **Lý thuyết nền tảng:** Theo `XREF-02`, nhãn mục tiêu đánh giá trên Train và Test (`y_true`) phải là tỷ lệ hiệu suất thực tế **chưa co rút** sau ngưỡng exposure tối thiểu (vd `n_routes >= 50` `[CHƯA XÁC THỰC]`) để không làm sai lệch tập Test `LODO-CV`; các cầu thủ ít cơ hội được xử lý qua `sample_weight` khi `.fit()`. Trên `player_career_successes.csv` (Regular Season theo `discussion/752544`), khóa `2023` có `3` mùa còn `2025` có `1` mùa nên bắt buộc chia theo số mùa/trận đã chơi. Với nhánh dự phòng `DL/EDGE`, bắt buộc áp dụng Bẫy #7: lọc `blitzing == True`, `pass_result != ""`, `player_get_off`, và phân biệt logic 3 trạng thái của `quick_pressure`/`time_to_pressure` (`discussion/746678`, `750096`).
- **Hành động cụ thể:**
  1. Tính trên `player_play_filtered` (chỉ mùa tân binh WR, `REG`, bỏ penalty hủy): `avg_separation_at_pass_forward`, `avg_cushion`, `yards_per_route_run`, `receptions_per_route`, và `n_routes_rookie`; tạo bảng độ nhạy cỡ mẫu & phân phối target tại 3 ngưỡng `n_routes >= 30 / 50 / 75`.
  2. Từ `game_tracking_2023/2024/2025.csv` (đã đảo tọa độ/góc `o`, `dir`), tổng hợp ở cấp cầu thủ mùa tân binh: `nfl_peak_speed_p95`, `nfl_burst_speed_max`, và `nfl_tracking_coverage_rate` (phục vụ kiểm tra liên kết vật lý Combine 10 Hz $\to$ NFL Gate #1 và Vùng Xám của `XREF-03`).
  3. Chuẩn hóa `player_career_successes.csv` (`UNV-02`) bằng cách chia chỉ số tích lũy cho số mùa active của từng khóa draft (`tenure_seasons`: `3` cho `2023`, `2` cho `2024`, `1` cho `2025` hoặc cột số mùa thực tế) làm biến kiểm chứng phụ Layer-3.
  4. Cài đặt hàm tách biệt `build_dl_edge_targets()` (3 trạng thái `quick_pressure`, `blitzing == True`, `pass_result != ""`) sẵn sàng kích hoạt ngay nếu Cổng M2 chuyển hướng sang `DL/EDGE`.
- **Đầu vào:** `player_play.csv`, `games.csv`, `game_tracking_2023..2025.csv`, `player_career_successes.csv`, `data_processed/target_players`.
- **Đầu ra:** `data_processed/nfl_performance` (`.parquet`/`.csv.gz`), `exposure_threshold_sensitivity_30_50_75.csv`, và hàm `build_dl_edge_targets()` đã kiểm tra schema.

### Tuần 2 — TV3: Ghép `master_table`, Huấn Luyện 5 Mô Hình Y3–Y4, Kiểm Toán Rò Rỉ & Chủ Trì Cổng Pivot M2 (`src/lodo_modeling.py`)
- **Mục tiêu:** Tạo `master_table` (`1 dòng/nfl_id`), huấn luyện đủ 5 mô hình chuẩn Y3–Y4 (`XREF-05`) trên `LODO-CV`, thực hiện Paired Bootstrap 95% CI (`B=1000..2000`) + `Wilcoxon`, đối chứng Leakage Audit (`Random KFold` vs `LODO-CV`), và chấm **Cổng Quyết Định Pivot M2 (`XREF-03`)**.
- **Lý thuyết nền tảng:** Trên $n \approx 106$ WR (~`70` mẫu train, ~`35` mẫu test mỗi fold), việc kiểm soát phương sai đòi hỏi giới hạn độ sâu cây (`max_depth=3`, `min_samples_leaf=10` cho `RandomForest`; `max_depth=3, num_leaves=7, min_child_samples=12` cho `LightGBM`) và giới hạn bậc/nút spline (`SplineTransformer(degree=2, n_knots=3)` + `Ridge`). Để phòng tránh ảo giác hiệu năng từ tương quan cùng khóa draft, ta chạy thêm `Naive Random 3-Fold` chỉ nhằm mục đích đối chứng rò rỉ (không dùng chọn mô hình).
- **Hành động cụ thể:**
  1. Nối `target_players` + `combine_results` + `combine_features` (`cb_*`) + `nfl_performance` (`nfl_*`) thành `data_processed/master_table`; áp dụng ngưỡng `n_routes >= 50` `[CHƯA XÁC THỰC]` (trên tập lọc) và truyền `sample_weight = np.sqrt(n_routes).clip(upper=p90_train)` trong `.fit()`.
  2. Chạy `LODO-CV` (`seed=42`) cho bộ 7 mô hình đồng bộ với `05_...md`: `Baseline_Ridge` (Model 0: Draft+Stopwatch), `Kinematics_Only_Ridge` (Model 1: `cb_*` only), và 5 mô hình đầy đủ (`Linear_Ridge`, `ElasticNet`, `Spline_Ridge`, `RandomForest`, `LGBMRegressor`).
  3. Gom toàn bộ dự báo OOF (`N` cầu thủ có target hợp lệ), tính `OOF Spearman ρ` (Metric chính), `OOF RMSE`, `OOF R²`, **Paired Bootstrap 95% CI (`B=1000..2000`)** cho hiệu số $\Delta \rho$ và $\Delta \text{RMSE}$ so với `Baseline_Ridge`, và kiểm định `Wilcoxon signed-rank` trên sai số tuyệt đối ghép cặp.
  4. Họp 3 thành viên chấm **Cổng M2 (`XREF-03`)**:
     - **Cổng A (Data Validity):** Đạt khi $N \ge 60$, mỗi fold $\ge 15$, tỷ lệ missing target $\le 40\%$.
     - **Cổng B (3 vùng):** **GO** (`Δρ > 0`, `ρ >= 0.25`, `CI_low > -0.02` và $P(\text{win}) \ge 75\%$) $\to$ giữ WR; **VÙNG XÁM** ($50\% \le P(\text{win}) < 75\%$ hoặc `CI_low <= -0.02`) $\to$ kiểm tra ngay Target `nfl_peak_speed_p95` trên `game_tracking` trong `<= 1 ngày`; **HARD PIVOT** (`R² < 0.02`, `ρ < 0.15`, $P(\text{win}) < 50\%$ trên cả Layer-1 lẫn Tracking NFL) $\to$ chuyển sang `DL/EDGE`.
- **Đầu vào:** `data_processed/target_players`, `data_processed/combine_features`, `data_processed/nfl_performance`, `combine_results.csv`.
- **Đầu ra:** `data_processed/master_table`, `outputs/model_comparison.csv`, `outputs/oof_predictions.csv`, `outputs/m2_pivot_decision.json`, và `outputs/leakage_audit_random_vs_lodo.csv`.

---

## Tuần 3: Giải Thích Mô Hình (`SHAP`), Phân Tích 4 Scenarios & Kiểm Định Bền Vững (M3)

### Tuần 3 — TV1: Kiểm Định Độ Nhạy MNAR/Window, Vẽ Quỹ Đạo 10 Hz & Bổ Sung `unittest` (`tests/`)
- **Mục tiêu:** Hoàn thiện phân tích độ nhạy giữa mẫu đầy đủ (`has_combine_tracking` indicator) vs tập con đủ dữ liệu (*complete-case*), trực quan hóa minh chứng làm mượt 10 Hz (`W=3` vs thô), và khóa bộ `unittest` kiểm tra toàn bộ pipeline (bao gồm nhánh `DL/EDGE` nếu có Pivot).
- **Lý thuyết nền tảng:** Để thuyết phục giảng viên rằng việc điền khuyết kết hợp cờ chỉ báo MNAR không làm méo kết quả, cần so sánh trực tiếp độ ổn định của các hệ số và `OOF Spearman ρ` trên 2 nhóm (*Full cohort với cờ thiếu* vs *Complete-case*). Đồng thời, biểu đồ quỹ đạo `(x, y)` trước và sau làm mượt 3–5 frames giúp giám khảo Kaggle (Data Viz 20%) thấy ngay vì sao phải bỏ `dis` và `Δa/Δt` thô.
- **Hành động cụ thể:**
  1. Phối hợp TV3 chạy đối chứng `complete-case` (chỉ các WR có đủ Combine tracking) vs `full cohort` (có cờ `has_combine_tracking`, `has_forty`, ...).
  2. Tạo hình trực quan chất lượng cao (lưu `figures/`) minh họa chuỗi tốc độ/gia tốc thô 10 Hz bị nhiễu `15–23 cm` so với đường cong mượt Centered Moving Average `W=3..5` cho `1–2` WR tiêu biểu.
  3. Bổ sung vào `tests/test_data_contract_and_leakage.py` các test kiểm tra: `XREF-01` UDFA imputer fit trong Train fold, `XREF-02` `y_test` không co rút, streaming chunked khớp non-chunked, và (nếu Pivot) logic 3 trạng thái `DL/EDGE`.
- **Đầu vào:** `data_processed/combine_features`, `data_processed/master_table`, `outputs/oof_predictions.csv`.
- **Đầu ra:** Bảng `mnar_complete_case_sensitivity.csv`, biểu đồ minh họa khử nhiễu 10 Hz (`figures/fig_combine_smoothing_demo.png`), và bộ `unittest` đạt 100% pass.

### Tuần 3 — TV2: Kiểm Chứng Gate #1 (Combine $\to$ NFL Tracking) & Thực Thi Nhánh Pivot (Nếu M2 Kích Hoạt)
- **Mục tiêu:** Chứng minh định lượng mối liên kết vật lý từ Combine 10 Hz sang sân NFL Regular Season (`game_tracking` tốc độ `p95` / burst) để vượt qua Pass/Fail Gate #1 của Kaggle, hoàn thiện biểu đồ miền bóng bầu dục NFL, hoặc thực thi tái trích xuất `DL/EDGE` trong vòng `<= 2 ngày` nếu M2 kích hoạt Pivot.
- **Lý thuyết nền tảng:** Cổng Pass/Fail #1 của BDB 2027 yêu cầu ánh xạ trực tiếp từ Combine 10 Hz sang **NFL regular-season**. Mối liên hệ giữa `cb_peak_speed_p95` / `cb_burst_speed_1s` với `nfl_peak_speed_p95` (từ `game_tracking` Regular Season) là cầu nối vật lý trực tiếp nhất, ít chịu ảnh hưởng từ chiến thuật đồng đội hơn so với thống kê tổng hợp cuối mùa.
- **Hành động cụ thể:**
  1. *(Nếu M2 = GO trên WR):* Chạy kiểm định tương quan giữa `cb_*` và `nfl_peak_speed_p95` trên mùa tân binh, vẽ biểu đồ phân tán kèm đường xu hướng giữa khả năng giảm tốc/COD tại Combine và `avg_separation_at_pass_forward` trên sân NFL, kèm bảng kiểm định nhạy ngưỡng `n_routes >= 30 / 50 / 75`.
  2. *(Nếu M2 = Vùng Xám hoặc Hard Pivot sang DL/EDGE):* Kích hoạt ngay `build_dl_edge_targets()` (bẫy #7: `blitzing == True`, `pass_result != ""`, 3 trạng thái `quick_pressure`/`time_to_pressure`, `player_get_off`), chạy lại `LODO-CV` trên `DL/EDGE` và cập nhật `nfl_performance`.
  3. Tạo biểu đồ chuyển hóa động học Combine $\to$ NFL Regular Season (`figures/fig_combine_to_nfl_transfer.png`) phục vụ cả Writeup Kaggle lẫn Báo cáo lớp.
- **Đầu vào:** `data_processed/nfl_performance`, `data_processed/master_table`, `outputs/m2_pivot_decision.json`.
- **Đầu ra:** Bảng `combine_to_nfl_tracking_correlation.csv`, `exposure_sensitivity_results.csv`, biểu đồ NFL transfer (`figures/fig_combine_to_nfl_transfer.png`), hoặc `master_table` phiên bản `DL/EDGE` (nếu Pivot).

### Tuần 3 — TV3: Giải Thích `SHAP` + `permutation_importance` & Triển Khai 4 Scenarios Case Studies
- **Mục tiêu:** Chạy `SHAP` (`LinearExplainer` / `TreeExplainer`) + `permutation_importance` trên OOF, đồng thời lựa chọn khách quan các cầu thủ cho **4 Scenarios** (*Ngọc Ẩn*, *Workout Warrior*, *Cá nhân hóa Training Camp*, *Báo cáo M2 Pivot*) dựa trên phần dư OOF.
- **Lý thuyết nền tảng:** Tuyệt đối tránh *cherry-picking* (chọn bằng mắt) các cầu thủ nổi tiếng cho Case Study. Theo `01_...md` §3.1 và `XREF-02`, cầu thủ *Ngọc Ẩn* được xác định từ hiệu số dự đoán $\hat{y}_i^{\text{OOF, Full}} - \hat{y}_i^{\text{OOF, Base}}$ dương lớn kết hợp `is_udfa == 1` hoặc `draft_overall_pick` muộn, còn bảng xếp hạng minh họa hiệu suất có thể áp dụng Empirical Shrinkage $\hat{\theta}_i = w_i \bar{y}_i + (1-w_i)\mu_0$ (với $\mu_0$ tính trên Train fold) để không vinh danh nhầm người chỉ chạy vài chục route. Toàn bộ khuyến nghị *Training Camp* phải diễn đạt dưới dạng phân tích tương quan điểm mạnh–yếu, không khẳng định nhân quả.
- **Hành động cụ thể:**
  1. Tính `shap.TreeExplainer` (cho `LightGBM`/`RandomForest`) hoặc `LinearExplainer` (cho `Ridge`), vẽ `SHAP summary bar/beeswarm` và `SHAP dependence plot` (trực quan hóa phi tuyến cho 2 biến động học hàng đầu thay thế hoàn toàn biểu đồ mượt phức tạp).
  2. Chạy `sklearn.inspection.permutation_importance(..., n_repeats=30, random_state=42)` trên các fold OOF của `LODO-CV` để đối chứng thứ hạng đặc trưng với `SHAP`.
  3. Trích xuất top 3–5 hồ sơ *Ngọc Ẩn* và *Workout Warrior* từ bảng `oof_predictions.csv` (kèm chỉ số Empirical Shrinkage cho phần minh họa Case Study ở `05_...md`), và thiết kế ma trận phân nhóm hồ sơ điểm mạnh–yếu cho *Cá nhân hóa Training Camp*.
  4. Tổng hợp toàn bộ số liệu thực nghiệm vào `outputs/summary.json` (nguồn sự thật duy nhất cho mọi bảng biểu trong báo cáo).
- **Đầu vào:** `data_processed/master_table`, `outputs/oof_predictions.csv`, các pipeline đã khớp trong `LODO-CV`.
- **Đầu ra:** `figures/fig_shap_summary.png`, `figures/fig_shap_dependence.png`, `outputs/oof_permutation_importance.csv`, `outputs/case_studies_4_scenarios.csv`, và `outputs/summary.json`.

---

## Tuần 4: Kiểm Thử Toàn Diện, Đóng Gói Public Kaggle Notebook Gate #2 & Hoàn Thiện Báo Cáo (M4)

### Tuần 4 — TV1: Kiểm Định Chéo Toàn Bộ Code, Khóa Tái Lập `seed=42` & Chuẩn Hóa Phụ Lục Đặc Trưng
- **Mục tiêu:** Đảm bảo 100% mã nguồn vượt qua `unittest`, chạy lại toàn bộ pipeline từ dữ liệu sạch với `seed=42` ra kết quả khớp từng chữ số thập phân trong `outputs/summary.json`, và hoàn thiện tài liệu đặc trưng Combine.
- **Lý thuyết nền tảng:** Tiêu chí tái lập (*determinism*) theo `credit_scoring_capstone_y3_ds/tests/test_repo_integrity.py` yêu cầu mọi lần chạy lại với cùng `seed=42` không đổi kết quả, không có đường dẫn tuyệt đối cá nhân (vd `C:\Users\...`), và không để sót file tạm hay biến vượt phạm vi.
- **Hành động cụ thể:**
  1. Chạy `python -m unittest discover -s tests -v` và kiểm tra kết quả `OK` toàn bộ test suite.
  2. Chạy 2 lần độc lập pipeline tạo `combine_features` và `lodo_modeling` (`seed=42`), kiểm tra sai khác số học `== 0.0`.
  3. Rà soát lại toàn bộ ký hiệu, đơn vị đo (`yd/s`, `yd/s²`, `s`) trong `feature_dictionary.md` và biểu đồ Combine gửi TV3 chọn lọc đưa vào bộ `< 10` visuals.
- **Đầu vào:** Toàn bộ thư mục `src/`, `tests/`, `data_processed/`, `figures/`.
- **Đầu ra:** Log kiểm thử `tests_pass_log.txt`, `feature_dictionary.md` bản cuối, xác nhận tái lập `seed=42`.

### Tuần 4 — TV2: Xác Thực Chạy Sạch Trên Kaggle Environment, Đo SLA Thực Tế & Đóng Sổ `UNV-01..UNV-10`
- **Mục tiêu:** Chạy thử nghiệm `nfl_etl_metrics.py` trực tiếp trên môi trường Kaggle (`/kaggle/input/...`), ghi nhận thời gian thực thi thực tế để đóng nhãn `[CHƯA XÁC THỰC]` của SLA `< 2 phút` (`UNV-08`), và xuất bảng tổng kết kết quả kiểm chứng toàn bộ `UNV-01..UNV-10`.
- **Lý thuyết nền tảng:** Môi trường Kaggle có cấu hình RAM/CPU và sẵn gói `DuckDB`/`Polars`/`PyArrow` khác với máy Windows Python `3.12.2` cục bộ. Việc đo trực tiếp trên Kaggle đảm bảo Notebook nộp bài không bị lỗi `MemoryError` hoặc `Timeout` khi ban giám khảo chấm Gate #2.
- **Hành động cụ thể:**
  1. Upload hoặc chuyển `src/io_utils.py`, `src/combine_kinematics.py`, `src/nfl_etl_metrics.py` lên Kaggle Notebook; trỏ đường dẫn đọc tự động `/kaggle/input/...` (hoặc `data_raw/` khi chạy local).
  2. Chạy đo thời gian thực tế toàn bộ bước ETL Combine + NFL (`UNV-08`) và ghi nhận giá trị thật (ví dụ `X giây` với DuckDB vs `Y giây` với fallback `pandas+sqlite3`).
  3. Điền đầy đủ cột "Kết quả đo thực tế trên Kaggle CSV" cho toàn bộ `UNV-01..UNV-10` vào `outputs/unverified_resolution_log.json` để làm bằng chứng liêm chính khoa học khi bảo vệ trước giảng viên.
- **Đầu vào:** `src/*.py`, 9 file CSV trên Kaggle Input.
- **Đầu ra:** `outputs/unverified_resolution_log.json` (đã xác thực 10/10 mục), xác nhận chạy sạch không tràn RAM trên Kaggle.

### Tuần 4 — TV3: Lắp Ráp `final_submission.ipynb` (Gate #2), Biên Tập Writeup Kaggle `<= 2.000` Từ & Tổng Duyệt Vấn Đáp
- **Mục tiêu:** Hoàn thiện Public Kaggle Notebook chạy sạch **Top-to-Bottom** (`Gate #2`), cắt gọt bài viết Kaggle Writeup đúng giới hạn **`<= 2.000` từ** và **`< 10` bảng/biểu đồ**, hoàn thiện Báo cáo Kỹ thuật nộp giảng viên (`05_...md`), và tổng duyệt 10 câu hỏi vấn đáp (`03_...md`).
- **Lý thuyết nền tảng:** Theo luật BDB 2027 (`ORIGINAL_REQUEST.md`), bài nộp chính bị loại nếu vượt quá `2.000` từ hoặc `>= 10` bảng/biểu đồ, hoặc Public Kaggle Notebook bị lỗi khi chạy lại từ đầu. Cần tách rạch ròi phần kể chuyện súc tích trên Kaggle (ẩn code boilerplate qua Kaggle Utility Script hoặc collapsed cells) với phần Phụ lục kiểm toán chi tiết dành cho giảng viên trên lớp.
- **Hành động cụ thể:**
  1. Dựng `notebooks/final_submission.ipynb` đọc trực tiếp dữ liệu từ `/kaggle/input/...`, gọi các hàm chuẩn từ `src/` (hoặc Kaggle Utility Script), tái tạo đầy đủ bảng `summary.json` và đúng `<= 7` biểu đồ + `<= 2` bảng tóm tắt (`<= 9 < 10`).
  2. Thực hiện lệnh **Restart & Run All** trên Kaggle trước hạn nộp `06/01/2027` ít nhất `3` ngày, kiểm tra 100% số liệu trên Writeup khớp `outputs/summary.json`.
  3. Tổ chức buổi tổng duyệt 3 thành viên trả lời 10 câu hỏi hóc búa (chống `dis`/`jerk`, `W=3..5` vs `1/60 yd`, `UDFAImputer` `XREF-01`, `LODO-CV` unshrunk `XREF-02`, Cổng Pivot M2 `XREF-03`, MNAR opt-out).
- **Đầu vào:** `outputs/summary.json`, `figures/*.png`, toàn bộ `src/*.py` và `tests/*.py`, khung hướng dẫn trong `05_...md`.
- **Đầu ra:** `notebooks/final_submission.ipynb` (Public Kaggle Notebook chạy sạch Top-to-Bottom), Kaggle Writeup (`<= 2.000` từ, `< 10` visuals), và Bộ hồ sơ báo cáo bảo vệ đồ án trên lớp.

---

## 3. Bộ Code Mẫu Cốt Lõi & `unittest` Kiểm Định Hợp Đồng Dữ Liệu + Zero-Leakage

Toàn bộ các đoạn mã dưới đây viết bằng **Python `3.12.2`** chỉ dùng các thư viện đã xác nhận cài sẵn (`numpy`, `pandas`, `scipy`, `sklearn`, `lightgbm`, `shap`, `sqlite3`, `unittest`) và tự động tương thích khi có thêm `pyarrow` / `duckdb`.

### 3.1. `src/io_utils.py` — Dual-Format I/O (`.parquet` trên Kaggle & `.csv.gz` Fallback Local)

```python
"""src/io_utils.py
Ho tro doc/ghi Dual-Format: uu tien .parquet neu co pyarrow/fastparquet,
tu dong fallback sang .csv.gz tren moi truong local khong co pyarrow.
"""

from __future__ import annotations

import importlib.util
from pathlib import Path

import pandas as pd


def has_parquet_engine() -> bool:
    return (
        importlib.util.find_spec("pyarrow") is not None
        or importlib.util.find_spec("fastparquet") is not None
    )


def save_table(df: pd.DataFrame, stem_path: Path) -> Path:
    stem_path = Path(stem_path)
    stem_path.parent.mkdir(parents=True, exist_ok=True)
    if has_parquet_engine():
        out = stem_path.with_suffix(".parquet")
        df.to_parquet(out, index=False)
        return out
    out = stem_path.with_suffix(".csv.gz")
    df.to_csv(out, index=False, compression="gzip")
    return out


def load_table(stem_path: Path) -> pd.DataFrame:
    stem_path = Path(stem_path)
    pq_path = stem_path.with_suffix(".parquet")
    gz_path = stem_path.with_suffix(".csv.gz")
    if pq_path.exists() and has_parquet_engine():
        return pd.read_parquet(pq_path)
    if gz_path.exists():
        return pd.read_csv(gz_path)
    if pq_path.exists():
        raise ImportError(
            f"Tim thay {pq_path} nhung may thieu pyarrow/fastparquet; "
            "hay cai pyarrow hoac xuat ban fallback .csv.gz."
        )
    raise FileNotFoundError(f"Khong tim thay {pq_path} hoac {gz_path}")
```

### 3.2. `src/combine_kinematics.py` — Động Học 10 Hz (`PLAYER`-Only, Tách Attempt, Centered MA + `np.gradient`)

```python
"""src/combine_kinematics.py
TV1: Trich xuat dac trung dong hoc 10 Hz tu combine_tracking.csv.
- Bat buoc loc entity_type == 'PLAYER' (loai 551 attempts BALL nam 2025).
- Tach dung tung attempt (theo cot attempt_id/rep/trial hoac reset frame_id) truoc khi lam muot.
- Cam tuyet doi cot dis (lech ~1/3) va cong thuc tho delta_a/delta_t.
- Dung Trung binh truot co tam (W=3 hoac W=5) + sai phan trung tam np.gradient.
"""

from __future__ import annotations

import numpy as np
import pandas as pd


KINEMATIC_COLS = [
    "cb_peak_speed_p95",
    "cb_peak_accel_p95",
    "cb_burst_speed_1s",
    "cb_time_to_peak_s",
    "cb_peak_decel_p05",
    "cb_cod_speed_retention",
]


def _assign_attempt_segments(players_only: pd.DataFrame) -> pd.DataFrame:
    """Gan _attempt_seg khong tron lan frame giua nhieu lan chay cung drill."""
    out = players_only.copy()
    attempt_col = next((c for c in ("attempt_id", "attempt", "rep", "trial") if c in out.columns), None)
    if attempt_col is not None:
        out["_attempt_seg"] = out[attempt_col]
    else:
        # Giu nguyen thu tu dong trong file de phat hien reset frame_id <= 0
        out = out.sort_values(["nfl_id", "drill_name"], kind="mergesort")
        out["_attempt_seg"] = out.groupby(["nfl_id", "drill_name"], sort=False)["frame_id"].transform(
            lambda s: (s.diff().fillna(1) <= 0).cumsum()
        )
    return out.sort_values(["nfl_id", "drill_name", "_attempt_seg", "frame_id"], kind="mergesort")


def compute_combine_kinematics(
    df: pd.DataFrame,
    window: int = 3,
    dt: float = 0.1,
    speed_thresh: float = 1.0,
) -> pd.DataFrame:
    if "entity_type" not in df.columns:
        raise KeyError("Thieu cot bat buoc 'entity_type' trong combine_tracking")

    players_only = df.loc[df["entity_type"] == "PLAYER"].copy()
    if players_only.empty:
        return pd.DataFrame(columns=["nfl_id", *KINEMATIC_COLS])

    players_only = _assign_attempt_segments(players_only)
    rows: list[dict] = []

    for (nfl_id, drill_name, attempt_seg), grp in players_only.groupby(
        ["nfl_id", "drill_name", "_attempt_seg"], sort=False
    ):
        if len(grp) < 5:
            continue

        # 1. Trung binh truot co tam (zero phase shift) lam muot nhieu 15-23 cm & 1/60 yd
        x_s = grp["x"].rolling(window=window, center=True, min_periods=1).mean().to_numpy(dtype=float)
        y_s = grp["y"].rolling(window=window, center=True, min_periods=1).mean().to_numpy(dtype=float)

        # 2. Sai phan trung tam (Central Difference)
        vx = np.gradient(x_s, dt)
        vy = np.gradient(y_s, dt)
        speed = np.hypot(vx, vy)
        a_signed = np.gradient(speed, dt)
        ax = np.gradient(vx, dt)
        ay = np.gradient(vy, dt)
        a_total = np.hypot(ax, ay)

        # 3. Dac trung phan pha truc quan (khong dung o, khong phu thuoc nhan trai/phai)
        active_idx = np.flatnonzero(speed >= speed_thresh)
        start_idx = int(active_idx[0]) if len(active_idx) > 0 else 0
        burst_end = min(len(speed), start_idx + int(round(1.0 / dt)) + 1)
        burst_1s = float(np.max(speed[start_idx:burst_end]))

        peak_p95 = float(np.percentile(speed, 95))
        accel_p95 = float(np.percentile(a_total, 95))
        peak_val = float(np.max(speed[start_idx:])) if len(speed) > start_idx else 0.0
        ge90_idx = np.flatnonzero(speed[start_idx:] >= 0.9 * peak_val) if peak_val > 1e-6 else np.array([])
        time_to_peak_s = float(int(ge90_idx[0]) * dt) if len(ge90_idx) > 0 else np.nan

        # Goc doi huong doi xung guong giua vector van toc cach nhau `step` frame (0.2s-0.4s)
        # Do rolling(window) + np.gradient lam muot goc ngoat 90 deg qua nhieu frame lien tiep
        v_norm = np.maximum(speed, 1e-6)
        ux, uy = vx / v_norm, vy / v_norm
        step = min(max(2, window - 1), max(1, len(ux) - 1))
        dots = np.clip(ux[:-step] * ux[step:] + uy[:-step] * uy[step:], -1.0, 1.0)
        turn_deg = np.degrees(np.arccos(dots))
        cut_mask = (turn_deg >= 45.0) & (speed[:-step] >= speed_thresh) & (speed[step:] >= speed_thresh)
        if np.any(cut_mask) and peak_p95 > 1e-6:
            # Lay toc do nho nhat quanh cac cua ngoat >= 45 deg
            cut_indices = np.flatnonzero(cut_mask)
            min_cut_speed = float(min(np.min(speed[idx : idx + step + 1]) for idx in cut_indices))
            cod_ret = float(min_cut_speed / peak_p95)
            cod_decel_p05 = float(np.percentile(a_signed, 5))
        else:
            # Bai chay thang (vd 40-yd dash) khong co goc cat >= 45 deg -> de NaN, cam gan 1.0
            cod_ret = np.nan
            cod_decel_p05 = np.nan

        rows.append(
            {
                "nfl_id": int(nfl_id),
                "drill_name": str(drill_name),
                "attempt_seg": attempt_seg,
                "cb_peak_speed_p95": peak_p95,
                "cb_peak_accel_p95": accel_p95,
                "cb_burst_speed_1s": burst_1s,
                "cb_time_to_peak_s": time_to_peak_s,
                "cb_peak_decel_p05": cod_decel_p05,
                "cb_cod_speed_retention": cod_ret,
            }
        )

    per_attempt = pd.DataFrame(rows)
    if per_attempt.empty:
        return pd.DataFrame(columns=["nfl_id", *KINEMATIC_COLS])

    # Tong hop theo tung drill truoc, sau do tong hop dung ngu nghia tung nhom dac trung:
    # - max cho peak speed/accel/burst; min cho time_to_peak;
    # - mean chi tren cac drill COD co gia tri non-NaN cho cod_retention & decel_p05.
    per_drill = per_attempt.groupby(["nfl_id", "drill_name"], as_index=False)[KINEMATIC_COLS].mean()
    agg = per_drill.groupby("nfl_id", as_index=False).agg(
        cb_peak_speed_p95=("cb_peak_speed_p95", "max"),
        cb_peak_accel_p95=("cb_peak_accel_p95", "max"),
        cb_burst_speed_1s=("cb_burst_speed_1s", "max"),
        cb_time_to_peak_s=("cb_time_to_peak_s", "min"),
        cb_peak_decel_p05=("cb_peak_decel_p05", "mean"),
        cb_cod_speed_retention=("cb_cod_speed_retention", "mean"),
    )
    return agg
```

### 3.3. `src/nfl_etl_metrics.py` — Bounded-RAM Streaming (`pandas(chunksize) + sqlite3`) & Layer-1 Unshrunk Target

```python
"""src/nfl_etl_metrics.py
TV2: Streaming ETL cho game_tracking_2023..2025.csv (bounded RAM),
loc REG + mua tan binh, LEFT JOIN log, tinh Layer-1 unshrunk WR
va nhanh fallback DL/EDGE (3 trang thai).
"""

from __future__ import annotations

import importlib.util
import sqlite3
from pathlib import Path

import numpy as np
import pandas as pd


def normalize_tracking_coords_and_angles(df: pd.DataFrame) -> pd.DataFrame:
    """Chuan hoa pha tan cong ve chieu right (can xac thuc UNV-05 tren 2 pha mau)."""
    out = df.copy()
    if "play_direction" not in out.columns:
        return out
    is_left = out["play_direction"].astype(str).str.lower() == "left"
    if "x" in out.columns:
        out.loc[is_left, "x"] = 120.0 - out.loc[is_left, "x"]
    if "y" in out.columns:
        out.loc[is_left, "y"] = 53.3 - out.loc[is_left, "y"]
    for ang_col in ("o", "dir"):
        if ang_col in out.columns:
            out.loc[is_left, ang_col] = (out.loc[is_left, ang_col] + 180.0) % 360.0
    return out


def stream_nfl_tracking_sqlite(
    csv_paths: list[Path],
    valid_nfl_ids: set[int],
    db_path: Path,
    chunksize: int = 200_000,
    game_batch_size: int = 50,
) -> pd.DataFrame:
    """Stream dong da loc vao SQLite theo chunk, danh chi muc va tinh p95 CHINH XAC theo tung pha day du."""
    db_path.parent.mkdir(parents=True, exist_ok=True)
    conn = sqlite3.connect(db_path)
    try:
        conn.execute("DROP TABLE IF EXISTS raw_tracking_filtered")
        conn.execute(
            """
            CREATE TABLE raw_tracking_filtered (
                game_id INTEGER,
                play_id INTEGER,
                nfl_id INTEGER,
                s REAL
            )
            """
        )
        usecols = ["game_id", "play_id", "nfl_id", "s"]
        for path in csv_paths:
            if not Path(path).exists():
                continue
            for chunk in pd.read_csv(path, usecols=usecols, chunksize=chunksize):
                sub = chunk.loc[chunk["nfl_id"].isin(valid_nfl_ids), usecols]
                if not sub.empty:
                    sub.to_sql("raw_tracking_filtered", conn, if_exists="append", index=False)

        conn.execute("CREATE INDEX IF NOT EXISTS idx_raw_gpn ON raw_tracking_filtered (game_id, play_id, nfl_id)")
        game_ids = [r[0] for r in conn.execute("SELECT DISTINCT game_id FROM raw_tracking_filtered ORDER BY game_id")]
        if not game_ids:
            return pd.DataFrame(
                columns=["game_id", "play_id", "nfl_id", "nfl_play_speed_p95", "nfl_play_speed_max", "n_frames"]
            )

        play_parts: list[pd.DataFrame] = []
        for i in range(0, len(game_ids), game_batch_size):
            batch = game_ids[i : i + game_batch_size]
            placeholders = ",".join("?" for _ in batch)
            df_batch = pd.read_sql_query(
                f"SELECT game_id, play_id, nfl_id, s FROM raw_tracking_filtered WHERE game_id IN ({placeholders})",
                conn,
                params=batch,
            )
            grp = df_batch.groupby(["game_id", "play_id", "nfl_id"], as_index=False).agg(
                nfl_play_speed_p95=("s", lambda x: float(np.percentile(x, 95))),
                nfl_play_speed_max=("s", "max"),
                n_frames=("s", "count"),
            )
            play_parts.append(grp)

        return pd.concat(play_parts, ignore_index=True)
    finally:
        conn.close()


def stream_nfl_tracking_auto(
    csv_paths: list[Path],
    valid_nfl_ids: set[int],
    db_path: Path,
    chunksize: int = 200_000,
) -> pd.DataFrame:
    """Tu dong chon DuckDB (neu co tren Kaggle) hoac SQLite chunked (fallback local)."""
    if importlib.util.find_spec("duckdb") is not None and len(valid_nfl_ids) > 0:
        import duckdb  # type: ignore

        existing = [Path(p).as_posix() for p in csv_paths if Path(p).exists()]
        if not existing:
            return pd.DataFrame(columns=["game_id", "play_id", "nfl_id", "nfl_play_speed_p95", "nfl_play_speed_max", "n_frames"])
        ids_df = pd.DataFrame({"nfl_id": sorted(valid_nfl_ids)})
        con = duckdb.connect()
        con.register("valid_ids", ids_df)
        files_sql = ", ".join(f"'{p}'" for p in existing)
        query = f"""
            SELECT t.game_id, t.play_id, t.nfl_id,
                   QUANTILE_CONT(t.s, 0.95) AS nfl_play_speed_p95,
                   MAX(t.s) AS nfl_play_speed_max,
                   COUNT(*) AS n_frames
            FROM read_csv_auto([{files_sql}], union_by_name=True) AS t
            INNER JOIN valid_ids v ON t.nfl_id = v.nfl_id
            GROUP BY t.game_id, t.play_id, t.nfl_id
        """
        return con.execute(query).df()

    return stream_nfl_tracking_sqlite(csv_paths, valid_nfl_ids, db_path, chunksize=chunksize)


def compute_wr_layer1_targets(
    player_play_reg_rookie: pd.DataFrame,
    tracking_play_agg: pd.DataFrame,
    min_routes: int = 50,
) -> tuple[pd.DataFrame, dict]:
    """XREF-02: Tinh ty le Layer-1 WR mua tan binh CHUA CO RUT va log do phu tracking.
    Luu y: Doi chieu moc toan cuc 2.497 / 1.750 duoc thuc hien tren player_play.csv CHUA LOC
    tai day1_schema_probe.py (UNV-06), con o day la do phu rieng tap WR mua tan binh.
    """
    pp_keys = set(zip(player_play_reg_rookie["game_id"], player_play_reg_rookie["play_id"], player_play_reg_rookie["nfl_id"]))
    tr_keys = set(zip(tracking_play_agg["game_id"], tracking_play_agg["play_id"], tracking_play_agg["nfl_id"]))

    join_audit = {
        "n_wr_rookie_pp_rows": int(len(pp_keys)),
        "n_tracking_play_rows": int(len(tr_keys)),
        "wr_rookie_tracking_not_in_pp_reg": int(len(tr_keys - pp_keys)),
        "wr_rookie_pp_missing_tracking": int(len(pp_keys - tr_keys)),
    }

    # LEFT JOIN giu nguyen player_play_reg_rookie
    merged = player_play_reg_rookie.merge(
        tracking_play_agg,
        on=["game_id", "play_id", "nfl_id"],
        how="left",
    )

    routes = merged[merged["was_running_route"] == 1].copy()
    wr_agg = routes.groupby("nfl_id", as_index=False).agg(
        n_routes_rookie=("play_id", "count"),
        avg_separation_at_pass_forward=("separation_at_pass_forward", "mean"),
        avg_cushion=("cushion", "mean"),
        total_receiving_yards=("receiving_yards", "sum"),
        nfl_peak_speed_p95=("nfl_play_speed_p95", lambda x: float(np.nanpercentile(x.dropna(), 95)) if x.notna().any() else np.nan),
        nfl_tracking_coverage_rate=("nfl_play_speed_p95", lambda x: float(x.notna().mean())),
    )
    wr_agg["yards_per_route_run"] = wr_agg["total_receiving_yards"] / wr_agg["n_routes_rookie"]
    wr_agg["meets_min_routes"] = (wr_agg["n_routes_rookie"] >= min_routes).astype(int)
    return wr_agg, join_audit
```

### 3.4. `src/lodo_modeling.py` — `UDFAImputer` (`XREF-01`), `ColumnTransformer` In-Fold, `LODO-CV` & M2 Pivot Gate (`XREF-03`)

```python
"""src/lodo_modeling.py
TV3: Pipeline chuan Y3-Y4 DS (Baseline + Kinematics_Only + 5 Full Models),
chong ro ri tuyet doi trong LODO-CV, Paired Bootstrap 95% CI, Wilcoxon/Spearman,
va Cong Pivot M2 3 vung (XREF-03).
"""

from __future__ import annotations

import numpy as np
import pandas as pd
from lightgbm import LGBMRegressor
from scipy.stats import spearmanr, wilcoxon
from sklearn.base import BaseEstimator, TransformerMixin
from sklearn.compose import ColumnTransformer
from sklearn.ensemble import RandomForestRegressor
from sklearn.impute import SimpleImputer
from sklearn.linear_model import ElasticNet, Ridge
from sklearn.metrics import mean_squared_error, r2_score
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import SplineTransformer, StandardScaler


SEED = 42


class UDFAImputer(BaseEstimator, TransformerMixin):
    """XREF-01: Dien khuyet draft_overall_pick cho UDFA bang (max_pick_in_train + offset) trong fold Train."""

    def __init__(self, offset: int = 5):
        self.offset = offset

    def fit(self, X, y=None):
        arr = np.asarray(X, dtype=float).ravel()
        valid = arr[~np.isnan(arr)]
        self.fill_value_ = float(np.max(valid) + self.offset) if len(valid) > 0 else 265.0
        return self

    def transform(self, X):
        arr = np.asarray(X, dtype=float).copy()
        arr[np.isnan(arr)] = self.fill_value_
        return arr.reshape(-1, 1)


def build_preprocessor(
    udfa_pick_col: list[str] | None,
    combine_num_cols: list[str],
    spline_cols: list[str] | None = None,
) -> ColumnTransformer:
    """Dong goi ColumnTransformer khong trung lap cot giua nhanh num va nhanh spline."""
    transformers = []
    if udfa_pick_col:
        transformers.append(
            (
                "udfa_pick",
                Pipeline([("imp", UDFAImputer(offset=5)), ("scaler", StandardScaler())]),
                udfa_pick_col,
            )
        )

    spline_set = set(spline_cols or [])
    num_only_cols = [c for c in combine_num_cols if c not in spline_set]
    if num_only_cols:
        transformers.append(
            (
                "num",
                Pipeline(
                    [
                        ("imp", SimpleImputer(strategy="median", add_indicator=True)),
                        ("scaler", StandardScaler()),
                    ]
                ),
                num_only_cols,
            )
        )
    if spline_cols:
        transformers.append(
            (
                "spline",
                Pipeline(
                    [
                        ("imp", SimpleImputer(strategy="median")),
                        ("spline", SplineTransformer(degree=2, n_knots=3, include_bias=False)),
                        ("scaler", StandardScaler()),
                    ]
                ),
                spline_cols,
            )
        )
    return ColumnTransformer(transformers=transformers, remainder="drop")


def get_y3_y4_models(
    base_cols: list[str],
    kinematics_cols: list[str],
    full_cols: list[str],
    spline_cols: list[str],
) -> dict[str, Pipeline]:
    """XREF-05: Dong bo 7 mo hinh chuan Y3-Y4 DS voi 05_...md, seed=42."""
    return {
        "Baseline_Ridge": Pipeline(
            [
                ("prep", build_preprocessor(["draft_overall_pick"], base_cols)),
                ("model", Ridge(alpha=10.0)),
            ]
        ),
        "Kinematics_Only_Ridge": Pipeline(
            [
                ("prep", build_preprocessor(None, kinematics_cols)),
                ("model", Ridge(alpha=20.0)),
            ]
        ),
        "Linear_Ridge": Pipeline(
            [
                ("prep", build_preprocessor(["draft_overall_pick"], full_cols)),
                ("model", Ridge(alpha=20.0)),
            ]
        ),
        "ElasticNet": Pipeline(
            [
                ("prep", build_preprocessor(["draft_overall_pick"], full_cols)),
                ("model", ElasticNet(alpha=0.05, l1_ratio=0.5, random_state=SEED, max_iter=5000)),
            ]
        ),
        "Spline_Ridge": Pipeline(
            [
                ("prep", build_preprocessor(["draft_overall_pick"], full_cols, spline_cols=spline_cols)),
                ("model", Ridge(alpha=20.0)),
            ]
        ),
        "RandomForest": Pipeline(
            [
                ("prep", build_preprocessor(["draft_overall_pick"], full_cols)),
                (
                    "model",
                    RandomForestRegressor(
                        n_estimators=200,
                        max_depth=3,
                        min_samples_leaf=10,
                        random_state=SEED,
                    ),
                ),
            ]
        ),
        "LightGBM": Pipeline(
            [
                ("prep", build_preprocessor(["draft_overall_pick"], full_cols)),
                (
                    "model",
                    LGBMRegressor(
                        max_depth=3,
                        num_leaves=7,
                        min_child_samples=12,
                        learning_rate=0.04,
                        n_estimators=100,
                        subsample=0.8,
                        colsample_bytree=0.8,
                        reg_lambda=1.0,
                        random_state=SEED,
                        verbosity=-1,
                    ),
                ),
            ]
        ),
    }


def run_lodo_cv(
    df: pd.DataFrame,
    target_col: str,
    models: dict[str, Pipeline],
    exposure_col: str = "n_routes_rookie",
) -> pd.DataFrame:
    """LODO-CV 3 folds (2023/2024/2025) danh gia tren y_true hop le, chua co rut (XREF-02)."""
    valid_df = df.loc[df[target_col].notna()].reset_index(drop=True)
    if valid_df.empty:
        raise ValueError(f"Khong co dong nao co gia tri non-null cho target '{target_col}'")

    oof = pd.DataFrame(
        {
            "nfl_id": valid_df["nfl_id"].to_numpy(),
            "draft_year": valid_df["draft_year"].to_numpy(),
            "y_true": valid_df[target_col].to_numpy(dtype=float),
        }
    )
    for name in models:
        oof[f"pred_{name}"] = np.nan

    for test_year in sorted(valid_df["draft_year"].unique()):
        train_mask = valid_df["draft_year"] != test_year
        test_mask = valid_df["draft_year"] == test_year
        X_train = valid_df.loc[train_mask]
        y_train = valid_df.loc[train_mask, target_col].to_numpy(dtype=float)
        X_test = valid_df.loc[test_mask]

        # sample_weight tinh hoan toan tu tap Train (cat tran o p90 cua Train)
        w_raw = np.sqrt(np.nan_to_num(valid_df.loc[train_mask, exposure_col].to_numpy(dtype=float), nan=1.0))
        p90_w = float(np.percentile(w_raw, 90))
        w_train = np.clip(w_raw, a_min=1.0, a_max=max(1.0, p90_w))

        for name, pipe in models.items():
            pipe.fit(X_train, y_train, model__sample_weight=w_train)
            oof.loc[test_mask, f"pred_{name}"] = pipe.predict(X_test)

    return oof


def paired_bootstrap_spearman(
    y_true: np.ndarray,
    pred_base: np.ndarray,
    pred_new: np.ndarray,
    n_boot: int = 1000,
    seed: int = SEED,
) -> dict:
    """Paired Bootstrap 95% CI cho Delta Spearman rho va Wilcoxon tren sai so tuyet doi."""
    y_arr = np.asarray(y_true, dtype=float)
    b_arr = np.asarray(pred_base, dtype=float)
    n_arr = np.asarray(pred_new, dtype=float)
    valid = np.isfinite(y_arr) & np.isfinite(b_arr) & np.isfinite(n_arr)
    y_v, b_v, n_v = y_arr[valid], b_arr[valid], n_arr[valid]
    if len(y_v) < 3:
        raise ValueError("Can toi thieu 3 mau huu han de tinh Spearman va Bootstrap")

    rng = np.random.default_rng(seed)
    n = len(y_v)
    deltas = np.empty(n_boot, dtype=float)
    for b in range(n_boot):
        idx = rng.integers(0, n, size=n)
        rho_new = spearmanr(y_v[idx], n_v[idx]).statistic
        rho_base = spearmanr(y_v[idx], b_v[idx]).statistic
        deltas[b] = (0.0 if np.isnan(rho_new) else rho_new) - (0.0 if np.isnan(rho_base) else rho_base)

    rho_new_oof = float(spearmanr(y_v, n_v).statistic)
    rho_base_oof = float(spearmanr(y_v, b_v).statistic)
    delta_rho = rho_new_oof - rho_base_oof
    r2_new_oof = float(r2_score(y_v, n_v))
    rmse_new_oof = float(np.sqrt(mean_squared_error(y_v, n_v)))

    err_diff = np.abs(y_v - b_v) - np.abs(y_v - n_v)
    wilcoxon_p = 1.0 if np.allclose(err_diff, 0.0) else float(wilcoxon(np.abs(y_v - b_v), np.abs(y_v - n_v)).pvalue)

    ci_low, ci_high = np.quantile(deltas, [0.025, 0.975])
    p_win = float(np.mean(deltas > 0.0))

    # XREF-03: Cong Pivot M2 3 vung (bat buoc delta_rho > 0 va dat tat ca dieu kien GO)
    if delta_rho > 0.0 and rho_new_oof >= 0.25 and ci_low > -0.02 and p_win >= 0.75:
        gate_zone = "GO"
    elif r2_new_oof < 0.02 and rho_new_oof < 0.15 and p_win < 0.50:
        gate_zone = "HARD_PIVOT_CHECK"
    else:
        gate_zone = "GREY_ZONE_CHECK_NFL_TRACKING"

    return {
        "n_eval": int(n),
        "oof_spearman_rho": round(rho_new_oof, 4),
        "delta_spearman_rho": round(delta_rho, 4),
        "oof_r2": round(r2_new_oof, 4),
        "oof_rmse": round(rmse_new_oof, 4),
        "delta_rho_ci_95": [round(float(ci_low), 4), round(float(ci_high), 4)],
        "p_boot_win_baseline": round(p_win, 4),
        "wilcoxon_abs_err_p": round(wilcoxon_p, 4),
        "m2_gate_zone": gate_zone,
    }
```

### 3.5. `tests/test_data_contract_and_leakage.py` — Bộ `unittest` Kiểm Định Hợp Đồng, Biên Dữ Liệu & Zero-Leakage

```python
"""tests/test_data_contract_and_leakage.py
Bo kiem thu tu dong cho Data Contract v2, XREF-01..05, Zero-Leakage va Streaming ETL.
Chay: python -m unittest discover -s tests -v
"""

from __future__ import annotations

import tempfile
import unittest
from pathlib import Path

import numpy as np
import pandas as pd

from src.combine_kinematics import compute_combine_kinematics
from src.lodo_modeling import (
    UDFAImputer,
    build_preprocessor,
    get_y3_y4_models,
    paired_bootstrap_spearman,
    run_lodo_cv,
)
from src.nfl_etl_metrics import (
    compute_wr_layer1_targets,
    normalize_tracking_coords_and_angles,
    stream_nfl_tracking_sqlite,
)


class TestDataContractAndLeakage(unittest.TestCase):
    def test_01_player_only_excludes_ball_and_separates_multi_attempts(self) -> None:
        t = np.arange(1, 11)
        df_player_att1 = pd.DataFrame(
            {
                "nfl_id": 101,
                "drill_name": "GAUNTLET",
                "entity_type": "PLAYER",
                "frame_id": t,
                "x": np.linspace(0.0, 5.0, 10),
                "y": np.zeros(10),
            }
        )
        # Attempt 2 reset frame_id ve 1..10: khong duoc tron lan frame giua 2 attempt
        df_player_att2 = pd.DataFrame(
            {
                "nfl_id": 101,
                "drill_name": "GAUNTLET",
                "entity_type": "PLAYER",
                "frame_id": t,
                "x": np.linspace(20.0, 26.0, 10),
                "y": np.zeros(10),
            }
        )
        df_ball = pd.DataFrame(
            {
                "nfl_id": 101,  # Bay #2: BALL van mang nfl_id cau thu
                "drill_name": "GAUNTLET",
                "entity_type": "BALL",
                "frame_id": t,
                "x": np.linspace(0.0, 40.0, 10),
                "y": np.zeros(10),
            }
        )
        res = compute_combine_kinematics(
            pd.concat([df_player_att1, df_player_att2, df_ball], ignore_index=True)
        )
        self.assertEqual(len(res), 1)
        # Neu bi interleave x=0,20,0.5,20.6... van toc gia se nhay vot > 50 yd/s; tach dung phai < 8 yd/s
        self.assertLess(res.loc[0, "cb_peak_speed_p95"], 8.0)

    def test_02_straight_line_drill_does_not_inflate_cod_retention(self) -> None:
        t = np.arange(1, 13)
        # Drill 1: chay thang 40-yd -> khong co goc cat >= 45 deg -> cod_ret = NaN
        straight = pd.DataFrame(
            {
                "nfl_id": 202,
                "drill_name": "FORTY_TRACK",
                "entity_type": "PLAYER",
                "frame_id": t,
                "x": np.linspace(0.0, 11.0, 12),
                "y": np.zeros(12),
            }
        )
        # Drill 2: chay 6 frame sang +X roi ngoat gap 90 deg sang +Y (co goc cat >= 45 deg giua 2 frame lien tiep)
        x_cut = np.array([0.0, 1.0, 2.0, 3.0, 4.0, 4.5, 4.5, 4.5, 4.5, 4.5, 4.5, 4.5])
        y_cut = np.array([0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 1.0, 2.2, 3.4, 4.6, 5.8, 7.0])
        cut_drill = pd.DataFrame(
            {
                "nfl_id": 202,
                "drill_name": "THREE_CONE",
                "entity_type": "PLAYER",
                "frame_id": t,
                "x": x_cut,
                "y": y_cut,
            }
        )
        only_cut = compute_combine_kinematics(cut_drill)
        both_drills = compute_combine_kinematics(pd.concat([straight, cut_drill], ignore_index=True))
        self.assertTrue(np.isfinite(float(only_cut.loc[0, "cb_cod_speed_retention"])))
        self.assertAlmostEqual(
            float(both_drills.loc[0, "cb_cod_speed_retention"]),
            float(only_cut.loc[0, "cb_cod_speed_retention"]),
            places=6,
        )
        self.assertLess(float(both_drills.loc[0, "cb_cod_speed_retention"]), 0.95)
        self.assertGreaterEqual(
            float(both_drills.loc[0, "cb_peak_speed_p95"]),
            float(only_cut.loc[0, "cb_peak_speed_p95"]),
        )

    def test_03_xref01_udfa_and_non_collinear_spline_preprocessor(self) -> None:
        train_df = pd.DataFrame(
            {
                "draft_overall_pick": [10.0, 50.0, 254.0, np.nan],
                "is_udfa": [0, 0, 0, 1],
                "forty": [4.38, 4.45, np.nan, 4.52],
                "cb_peak_speed_p95": [8.5, 8.2, 7.9, 8.1],
            }
        )
        test_df = pd.DataFrame(
            {
                "draft_overall_pick": [262.0, np.nan],  # Gia tri cao hon o Test KHONG duoc ro ri vao Train
                "is_udfa": [0, 1],
                "forty": [4.41, np.nan],
                "cb_peak_speed_p95": [8.4, 8.0],
            }
        )
        imp = UDFAImputer(offset=5)
        imp.fit(train_df[["draft_overall_pick"]])
        self.assertEqual(imp.fill_value_, 259.0)
        self.assertEqual(float(imp.transform(test_df[["draft_overall_pick"]])[1, 0]), 259.0)

        prep = build_preprocessor(
            udfa_pick_col=["draft_overall_pick"],
            combine_num_cols=["is_udfa", "forty", "cb_peak_speed_p95"],
            spline_cols=["cb_peak_speed_p95"],
        )
        X_tr = prep.fit_transform(train_df)
        X_te = prep.transform(test_df)
        # cb_peak_speed_p95 chi duoc phep xuat hien o nhanh spline (khong trung lap vao nhanh num)
        cols_by_branch = {name: cols for name, _, cols in prep.transformers_}
        self.assertEqual(cols_by_branch["num"], ["is_udfa", "forty"])
        self.assertEqual(cols_by_branch["spline"], ["cb_peak_speed_p95"])
        self.assertEqual(X_tr.shape[1], X_te.shape[1])
        self.assertTrue(np.all(np.isfinite(X_te)))

    def test_04_chunked_sqlite_boundary_matches_non_chunked_exact_p95(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            tmp_dir = Path(tmp)
            csv_path = tmp_dir / "game_tracking_boundary.csv"
            db_path = tmp_dir / "etl.sqlite"
            rng = np.random.default_rng(42)
            # 1 pha gom 20 frame bi cat ngang giua chunksize=18 (18 + 2 frames)
            s_vals = np.concatenate([rng.uniform(4.0, 6.0, size=18), np.array([9.5, 10.0])])
            df = pd.DataFrame(
                {
                    "game_id": 1,
                    "play_id": 10,
                    "nfl_id": 101,
                    "s": s_vals,
                }
            )
            df.to_csv(csv_path, index=False)
            out = stream_nfl_tracking_sqlite([csv_path], {101}, db_path, chunksize=18)
            expected_p95 = float(np.percentile(s_vals, 95))
            self.assertEqual(len(out), 1)
            self.assertAlmostEqual(float(out.loc[0, "nfl_play_speed_p95"]), expected_p95, places=10)
            self.assertAlmostEqual(float(out.loc[0, "nfl_play_speed_max"]), 10.0, places=10)
            self.assertEqual(int(out.loc[0, "n_frames"]), 20)

    def test_05_normalize_tracking_coords_and_angles(self) -> None:
        df = pd.DataFrame(
            {
                "play_direction": ["left", "right"],
                "x": [30.0, 30.0],
                "y": [10.0, 10.0],
                "o": [90.0, 90.0],
                "dir": [270.0, 270.0],
            }
        )
        norm = normalize_tracking_coords_and_angles(df)
        self.assertAlmostEqual(float(norm.loc[0, "x"]), 90.0)
        self.assertAlmostEqual(float(norm.loc[0, "y"]), 43.3)
        self.assertAlmostEqual(float(norm.loc[0, "o"]), 270.0)
        self.assertAlmostEqual(float(norm.loc[0, "dir"]), 90.0)
        self.assertAlmostEqual(float(norm.loc[1, "x"]), 30.0)
        self.assertAlmostEqual(float(norm.loc[1, "dir"]), 270.0)

    def test_06_lodo_cv_nan_target_and_m2_gate_no_false_go(self) -> None:
        rng = np.random.default_rng(42)
        n = 45
        y_vals = rng.normal(2.8, 0.5, size=n)
        y_vals[0] = np.nan  # Cau thu du route nhung separation bi NaN
        master = pd.DataFrame(
            {
                "nfl_id": np.arange(1, n + 1),
                "draft_year": np.repeat([2023, 2024, 2025], 15),
                "draft_overall_pick": np.where(np.arange(n) % 5 == 0, np.nan, rng.integers(1, 255, size=n)),
                "is_udfa": (np.arange(n) % 5 == 0).astype(int),
                "forty": rng.normal(4.45, 0.08, size=n),
                "cb_peak_speed_p95": rng.normal(8.2, 0.4, size=n),
                "n_routes_rookie": rng.integers(50, 300, size=n),
                "avg_separation_at_pass_forward": y_vals,
            }
        )
        models = get_y3_y4_models(
            base_cols=["is_udfa", "forty"],
            kinematics_cols=["cb_peak_speed_p95"],
            full_cols=["is_udfa", "forty", "cb_peak_speed_p95"],
            spline_cols=["cb_peak_speed_p95"],
        )
        self.assertIn("Kinematics_Only_Ridge", models)
        oof = run_lodo_cv(master, "avg_separation_at_pass_forward", models)
        self.assertEqual(len(oof), n - 1)
        self.assertTrue(oof["pred_LightGBM"].notna().all())

        # Kiem tra cong M2 KHONG duoc tra "GO" khi model moi kem hon baseline (delta_rho < 0)
        y_true = np.arange(30, dtype=float)
        pred_base = y_true + rng.normal(0.0, 0.5, size=30)
        pred_worse = y_true + rng.normal(0.0, 5.0, size=30)
        res_gate = paired_bootstrap_spearman(y_true, pred_base, pred_worse, n_boot=200, seed=42)
        self.assertLess(res_gate["delta_spearman_rho"], 0.0)
        self.assertNotEqual(res_gate["m2_gate_zone"], "GO")

        # Kiem tra paired_bootstrap_spearman chiu duoc NaN o dau vao
        y_nan = y_true.copy()
        y_nan[0] = np.nan
        res_nan = paired_bootstrap_spearman(y_nan, pred_base, pred_worse, n_boot=200, seed=42)
        self.assertEqual(res_nan["n_eval"], 29)

    def test_07_wr_layer1_targets_and_coverage_audit(self) -> None:
        pp = pd.DataFrame(
            {
                "game_id": [1, 1, 2],
                "play_id": [10, 11, 20],
                "nfl_id": [101, 101, 102],
                "was_running_route": [1, 1, 1],
                "separation_at_pass_forward": [2.5, 3.5, 2.0],
                "cushion": [5.0, 6.0, 4.5],
                "receiving_yards": [12.0, 0.0, 8.0],
            }
        )
        tr = pd.DataFrame(
            {
                "game_id": [1, 99],
                "play_id": [10, 999],
                "nfl_id": [101, 101],
                "nfl_play_speed_p95": [8.4, 7.9],
            }
        )
        wr_agg, audit = compute_wr_layer1_targets(pp, tr, min_routes=2)
        self.assertEqual(audit["wr_rookie_tracking_not_in_pp_reg"], 1)
        self.assertEqual(audit["wr_rookie_pp_missing_tracking"], 2)
        row_101 = wr_agg.loc[wr_agg["nfl_id"] == 101].iloc[0]
        self.assertAlmostEqual(float(row_101["avg_separation_at_pass_forward"]), 3.0)
        self.assertEqual(int(row_101["meets_min_routes"]), 1)


if __name__ == "__main__":
    unittest.main()
```
