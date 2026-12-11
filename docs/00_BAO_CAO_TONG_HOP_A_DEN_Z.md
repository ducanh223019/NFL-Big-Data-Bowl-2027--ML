# 00. Báo Cáo Tổng Hợp Điều Hành Từ A–Z: Phản Biện Kế Hoạch, Chuẩn Hóa Y3–Y4 DS & Khung Triển Khai NFL BDB 2027

> **Vai trò tài liệu:** Trung tâm Tổng hợp Điều hành & Điều hướng (*Executive Master Synthesis & Navigation Hub* — Milestone M4).  
> **Mục tiêu:** Đưa ra phán quyết tổng thể cho cả 4 yêu cầu **R1–R4** (tính nhất quán 100% với [`01_...md`](01_phan_tich_phan_bien_ke_hoach_va_chon_huong.md)–[`05_...md`](05_khung_nop_kaggle_va_rubric_diem_toi_da.md)) để cả **3 sinh viên (TV1, TV2, TV3)** lẫn **Giảng viên chấm điểm** nắm trọn khung quyết định mà không lặp lại mã nguồn/thẻ bước chi tiết (nằm ở `04_...md`) hay biểu mẫu chi tiết của bảng/hình & rubric (nằm ở `05_...md`).  
> **Thông tin cuộc thi đã xác thực:** Kaggle **NFL Big Data Bowl 2027** (Open & University Track; hạn nộp `06/01/2027`; trần nộp chính `<= 2.000` từ và `< 10` bảng/biểu đồ; 2 cổng Pass/Fail: ánh xạ Combine 10 Hz $\to$ NFL regular-season và Public Kaggle Notebook hoàn chỉnh; trọng số: **Football 30% + Data Science 30% + Writeup 20% + Data Viz 20%**; ghi chú *"Chưa có rubric riêng"*).

---

## 1. Phán Quyết Điều Hành Tổng Thể (Executive Verdicts R1–R4)

| Trụ cột | Phán quyết cốt lõi đã khóa | Tài liệu gốc chi tiết |
| :--- | :--- | :--- |
| **R1 — Phản biện PDF 7 trang & Chốt hướng** | Chủ đề *"Beyond the Stopwatch"* rất trúng đích, nhưng bản PDF gốc có **6 lỗ hổng chí mạng** (dùng `jerk = Δa/Δt` & `dis`, lẫn `BALL` vào `PLAYER`, chưa chuẩn hóa lệch mùa `2023` 3 mùa vs `2025` 1 mùa, TV2 bị dồn `~2.12 GB`, mặc định `DuckDB/Polars/Parquet` và mô hình spline hộp đen thiếu thư viện trên local, thiếu ngưỡng Pivot định lượng). Đã chốt **Hướng chính = WR (`n ~ 106`)**, **Dự phòng #1 = DL/EDGE (`n ~ 113`)**, **Loại DB (`n ~ 113`)**, và tái cân bằng tải **TV1 `~33%` / TV2 `~34%` / TV3 `~33%`**. | [`01_...md`](01_phan_tich_phan_bien_ke_hoach_va_chon_huong.md) |
| **R2 — Phân rã Subagent & Kiểm định chéo** | Tách 10 đầu việc theo **5-Wave DAG** với phạm vi nguồn đối chiếu nghiêm ngặt chống AI tự bịa; đối chiếu xong MEMANTO (`3` memories hoạt động, `0` BDB memories) & môi trường Python `3.12.2` (xem chi tiết trạng thái các gói thiếu tại `README.md` và `02_...md`); đồng bộ xong **5 mâu thuẫn `XREF-01..05`** và khóa **10 giả định cần đo Ngày 1–2 `UNV-01..10`**. | [`02_...md`](02_phan_ra_subagent_va_kiem_dinh_cheo.md) |
| **R3 — Tinh chỉnh chuẩn Y3–Y4 DS** | Thay thế 1-1 toàn bộ kỹ thuật vượt tầm/hộp đen và công thức vật lý sai sang **bộ công cụ chuẩn Y3–Y4 DS minh bạch** (`Centered MA 3–5 frames + np.gradient`, `Ridge`/`ElasticNet`, `SplineTransformer(degree=2, n_knots=3)+Ridge`, `RandomForest`/`LightGBM` nông + `SHAP`, `LODO-CV` + Paired Bootstrap 95% CI + `Wilcoxon/Spearman`), giữ nguyên tính chặt chẽ toán học và kèm **10 câu hỏi vấn đáp mẫu**. | [`03_...md`](03_tinh_chinh_phuong_phap_chuan_y3_y4_ds.md) |
| **R4 — Cẩm nang A–Z & Tách đôi Kaggle/Lớp** | Cung cấp quy trình thực thi từ **Bước 0 (`day1_schema_probe.py`) $\to$ 12 thẻ bước 5 trường (M1–M4) $\to$ Dual-Format code + `unittest`** (`04_...md`), đồng thời tách riêng khung **Kaggle Writeup (`1.850 <= 2.000` từ, `9 < 10` visuals)** + **Public Notebook Gate #2** khỏi Phụ lục Học thuật & **Rubric Tự Kiểm Tra 100 Điểm Đề Xuất** (`05_...md`). | [`04_...md`](04_cam_nang_trien_khai_az_tv1_tv2_tv3.md), [`05_...md`](05_khung_nop_kaggle_va_rubric_diem_toi_da.md) |

---

## 2. Khóa Hướng Đề Tài, Target, Metric & Cổng Pivot M2 (3 Vùng)

### 2.1. Bảng so sánh 4 vị trí & Phán quyết khóa ([`01_...md`](01_phan_tich_phan_bien_ke_hoach_va_chon_huong.md) §5)

| Vị trí | Cỡ mẫu | Điểm đánh giá (/30) | Phán quyết | Lý do quyết định |
| :--- | :---: | :---: | :--- | :--- |
| **Hướng A: WR** | `~106` | **26.5 / 30** | **CHỐT CHÍNH (Primary)** | Target `separation_at_pass_forward` & `cushion` nằm đúng nhóm Receiver Metrics; không bị cắt cụt drill giữa các năm; động học giảm tốc/COD gắn trực tiếp với tách hậu vệ; 2 bẫy `BALL` (`551`) & `2.497` khóa lệch xử lý sạch bằng Data Contract v2. |
| **Hướng C: DL/EDGE** | `~113` | **22.5 / 30** | **CHỐT DỰ PHÒNG #1** | Có `player_get_off` và câu chuyện Pass-Rush sắc nét, nhưng cần xử lý kỹ Bẫy #7 (3 trạng thái `quick_pressure`/`time_to_pressure`, `blitzing == True`, `pass_result != ""`) và đối xứng gương `PASS_RUSH_DRILL`. |
| **Dự phòng PDF: OL** | `~121` | **18.0 / 30** | **Thứ cấp cuối** | Cỡ mẫu lớn nhất nhưng target cá nhân mờ nhạt (phụ thuộc đồng đội) và nhiễu `15–23 cm` làm mờ chuyển động pass-set không gian hẹp. |
| **Hướng B: DB** | `~113` | **15.0 / 30** | **LOẠI BỎ** | Bẫy #8 chí mạng: drill `BACK_PEDAL_AND_TRANSITION_45_DEGREE_REACTION` năm `2024` bị cắt cụt ở trung vị `6.0 s` vs `11.6 s` năm `2023`, cộng rủi ro non-null `separation`/`cushion` trên dòng DB (`UNV-01`). |

### 2.2. Khóa Target, Metric Chính & Cổng Quyết Định Pivot M2 (`XREF-03`, `XREF-04`)
- **Target Layer-1 Chính (WR, mùa tân binh `REG`, giá trị *unshrunk*):** **`avg_separation_at_pass_forward`** (dự phòng nội WR chốt ngay ở Ngày 1–2 nếu tỷ lệ non-null `UNV-01` không đạt: **`yards_per_route_run`**). Áp ngưỡng cơ hội tối thiểu (ví dụ `n_routes >= 50` `[CHƯA XÁC THỰC]`, kiểm tra độ nhạy `30/50/75`).
- **Metric Chính Duy Nhất (`XREF-04`):** **`OOF Spearman ρ`** trên `LODO-CV` (`3` folds theo `draft_year`: `2023`, `2024`, `2025`), báo cáo kèm `OOF RMSE`, `OOF R²`, Paired Bootstrap 95% CI (`B=1000..2000`) và `Wilcoxon signed-rank`.
- **Cổng Pivot M2 (Hết Tuần 2 — 2 Tầng, 3 Vùng `XREF-03`):**
  1. **Cổng A — Chất lượng dữ liệu (Pivot ngay nếu vi phạm):** `n < 60` WR hợp lệ (hoặc `< 15` ở bất kỳ fold nào), tỷ lệ null target chính `> 40%`, hoặc drift liên năm không chuẩn hóa được `> 30%`.
  2. **Cổng B — Tín hiệu vượt Baseline (`Draft + Stopwatch`) trên OOF `LODO-CV`:**
     - **Vùng 1 — `GO` (Giữ WR):** `Δρ > 0` và `OOF Spearman ρ >= 0.25` (kèm cải thiện RMSE/MAE), `CI_low > -0.02`, **VÀ** `P(Model_Full > Model_Base) >= 75%`.
     - **Vùng 2 — `VÙNG XÁM` (Kiểm tra Tracking NFL $\le 1$ ngày):** $50\% \le P(\text{win}) < 75\%$ hoặc `CI` chứa `0` sâu hơn $\to$ kiểm tra ngay Target động học sân NFL (`nfl_peak_speed_p95` từ `game_tracking`).
     - **Vùng 3 — `HARD PIVOT` (Chuyển `DL/EDGE` đầu Tuần 3):** `OOF R² < 0.02` **VÀ** `OOF Spearman ρ < 0.15` **VÀ** $P(\text{win}) < 50\%$ trên cả Target Layer-1 lẫn Tracking NFL.

---

## 3. Tóm Tắt 9 Bẫy Kỹ Thuật Tom Bliss & Data Contract v2

### 3.1. Bảng đối chiếu nhanh 9 Bẫy BDB 2027 $\to$ Quy tắc xử lý bắt buộc

| Bẫy | Hiện tượng thực tế đã xác thực (Turn 1) | Quy tắc xử lý khóa trong Data Contract v2 |
| :-: | :--- | :--- |
| **1** | `game_tracking` tách 3 file theo năm (`2023/2024/2025`, tổng `~22.65M` dòng, `~1.98 GB`); `player_play.csv` có `314.197` dòng thực (vs `316.338` mô tả) và **không có `plays.csv`**. | Đọc streaming bằng `DuckDB` (Kaggle) hoặc `pandas(chunksize=200_000) + sqlite3` (local); nối `player_play` + `games.csv` giữ `season_type == 'REG'`, bỏ penalty hủy (`UNV-03`). |
| **2** | `combine_tracking.csv` (`463.189` dòng / `6.310` attempts) có `entity_type` gồm `PLAYER` và `BALL`; `551` attempts `BALL` trên `54` WR/TE năm `2025` vẫn mang `nfl_id` cầu thủ (`discussion/747108`); nhiều attempt cùng `(nfl_id, drill_name)` hoặc `frame_id` không đơn điệu. | **Bắt buộc lọc `entity_type == 'PLAYER'`** và phân đoạn theo **`attempt_id`** (hoặc tách đoạn khi `frame_id` reset/gián đoạn thay vì gộp chung `(nfl_id, drill_name)`); tách `BALL` sang bảng phụ `combine_ball_2025_aux`, cấm đưa vào `LODO-CV` 2023–2025. |
| **3** | `combine_tracking.csv` **không có cột `o`**; `game_tracking` có đủ `o` và `dir` nhưng `< 22` cầu thủ/pha. | Không dùng `o` ở Combine; ở `game_tracking`, kiểm chứng quy ước đảo góc `o/dir` (`UNV-05`) khi `play_direction == 'left'` và **cấm tính khoảng cách tới cầu thủ khác**. |
| **4** | Cột `dis` trong `combine_tracking.csv` lệch `~1/3` quãng đường `(x, y)` (`discussion/751545`, `764565`); cột `a >= 0` không phải `ds/dt` có dấu (`discussion/761103`). | **Cấm dùng `dis`** và **cấm dùng `a` thô đo phanh**; tính lại vận tốc $(v_x, v_y)$, tốc độ $s_t$, gia tốc có dấu $a_{\text{signed}}$ trực tiếp từ `(x, y)`. |
| **5** | Nhiễu vị trí `10 Hz` khoảng `15–23 cm` làm `jerk = Δa/Δt` bị nhiễu nuốt chửng. | **Xóa `jerk = Δa/Δt`**; dùng Centered Moving Average (`W=3..5`) + Central Difference (`np.gradient`) và trích phân vị `p95`/`p05`. |
| **6** | `separation_at_pass_forward` & `cushion` nằm ở Receiver Metrics (`player_play`). | Chọn **WR** để khớp tự nhiên nhóm cột này và kiểm tra tỷ lệ non-null ở Ngày 1–2 (`UNV-01`). |
| **7** | DL/EDGE: `blitzing == True` gồm mọi pass rusher; phải kết hợp `pass_result != ""`, `player_get_off` và logic 3 trạng thái `quick_pressure`/`time_to_pressure` (`discussion/746678`, `750096`). | Chuẩn hóa sẵn hàm `build_dl_edge_targets()` 3 trạng thái cho phương án Dự phòng #1 (`UNV-09`). |
| **8** | Chỉ `497/510` active; `1.750` `player_play` thiếu tracking; `2.497` tracking WR/TE/FB thiếu `player_play`; Combine `2023–2024` lượng tử hóa `1/60 yd`; DB `2024` cắt cụt `6.0s`; 40-yd không khớp `forty`; `PASS_RUSH` thiếu trái/phải; **khóa 2023 (3 mùa) vs 2025 (1 mùa)**. | `LEFT JOIN` từ `player_play` + log lệch khóa; kiểm tra `W=3 vs 5` trước `1/60 yd` (`UNV-07`); **khóa Layer-1 ở mùa tân binh** (`REG`, per-route); Layer-3 (`player_career_successes.csv`, chỉ Regular Season) bắt buộc chia `tenure_seasons`. |
| **9** | Cỡ mẫu nhỏ (`n ~ 106 WR`, `~113 DL/EDGE`), opt-out Combine theo cơ chế **MNAR**, và `draft_overall_pick` null cho UDFA. | Khóa `is_udfa`, tách `draft_overall_pick` vào `UDFAImputer` (`XREF-01`), giữ cờ `has_combine_tracking`/`has_forty` (`MNAR`), dùng mô hình kiểm soát phương sai cao và Paired Bootstrap CI. |

### 3.2. Tóm tắt Data Contract v2 & Tái cân bằng TV1–TV2–TV3 ([`01_...md`](01_phan_tich_phan_bien_ke_hoach_va_chon_huong.md) §4 & §6)
- **Dual-Format `1 dòng/nfl_id` (`seed=42`):** Bảng `target_players`, `combine_features` (`cb_*`), `nfl_performance` (`nfl_*`), `master_table` lưu `.parquet` trên Kaggle và tự động fallback `.csv.gz` (kèm cache `sqlite3` chunking `200_000` dòng) trên local Python `3.12.2`. SLA `< 2 phút` của PDF trang 5 giữ nhãn `[CHƯA XÁC THỰC]` tới khi benchmark thực tế (`UNV-08`).
- **Tái cân bằng tải thực tế (`~33% / 34% / 33%`):** **TV1** gánh thêm `target_players` + MNAR audit + `unittest` Data Contract v2; **TV2** tập trung vào Dual-Engine Streaming ETL + Target Layer-1/3 + Gate #1 tracking; **TV3** gánh Baseline + Mô hình Y3–Y4 + Anti-Leakage Audit + M2 Pivot + điều phối Kaggle/Vấn đáp.

---

## 4. Stack Phương Pháp Chuẩn Y3–Y4 DS (`03_...md` & `XREF-01..05`)

Toàn bộ pipeline chính tuân thủ nghiêm ngặt phạm vi Y3–Y4 DS (loại bỏ hoàn toàn các kỹ thuật hậu đại học, hộp đen hoặc thư viện spline ngoài chuẩn không có sẵn tại local — chi tiết bảng ánh xạ 1-1 tại [`03_...md`](03_tinh_chinh_phuong_phap_chuan_y3_y4_ds.md)):

1. **Vật lý Combine 10 Hz (TV1):** Phân đoạn đúng từng **`attempt_id`** (chống gộp nhiều lần chạy hoặc `frame_id` không đơn điệu), làm mượt Centered Moving Average (`W=3` đối chứng `W=5`, zero phase shift) trên `(x, y)` $\to$ `np.gradient(..., 0.1)` $\to$ 5 đặc trưng phân pha tổng hợp **theo nhóm loại drill** (*linear* vs *COD*, tránh gán mặc định `cod_ret = 1.0` trên bài chạy thẳng): `cb_burst_speed_1s`, `cb_peak_speed_p95`, `cb_peak_accel_p95`, `cb_peak_decel_p05`, `cb_cod_speed_retention` (bất biến đối xứng gương).
2. **Tiền xử lý Zero-Leakage In-Fold (TV3):** Toàn bộ biến đổi nằm trong `sklearn.pipeline.Pipeline` fit trên 2 khóa Train của `LODO-CV`:
   - `UDFAImputer` (`XREF-01`): tách `draft_overall_pick` khỏi `SimpleImputer(median)`, điền tất định `max_pick_in_train + 5` (vd `265`, sau Vòng 7) + giữ `is_udfa`.
   - Biến Combine: `SimpleImputer(strategy="median", add_indicator=True)` (giữ cờ MNAR) + `StandardScaler()`.
3. **Hệ thống Mô hình Chuẩn Y3–Y4 (`XREF-05`, `SEED=42`) — `Baseline_Ridge` + `Kinematics_Only_Ridge` + 5 Mô hình Full (`Baseline + cb_*`):**
   - **Đối chứng chuẩn:** `Baseline_Ridge` (Draft + `is_udfa` + Stopwatch `forty/vertical/broad_jump/cone/shuttle`) và `Kinematics_Only_Ridge` (chỉ `cb_*` từ Combine 10 Hz).
   - **5 cấu hình Full (`Baseline + cb_*`):**
     1. `Linear_Ridge` (tương đương nghiệm MAP Gauss thu nhỏ phương sai trên $n \approx 106$)
     2. `ElasticNet` (kiểm tra chọn biến thưa kết hợp $L_1 + L_2$)
     3. `Spline_Ridge` (`SplineTransformer(degree=2, n_knots=3, include_bias=False)` trên `<= 2–3` biến động học cốt lõi + `Ridge`)
     4. `RandomForestRegressor(n_estimators=200, max_depth=3, min_samples_leaf=10)`
     5. `LGBMRegressor(max_depth=3, num_leaves=7, min_child_samples=12, learning_rate=0.04, n_estimators=100, subsample=0.8, colsample_bytree=0.8, reg_lambda=1.0)`
4. **Thẩm định, Giải thích & Chống Thiên Lệch:**
   - Chấm `LODO-CV` trên **`y_true` unshrunk** (`XREF-02`), truyền `sample_weight = clip(sqrt(n_routes))` trong `.fit()`, chỉ dùng Empirical Shrinkage $\hat{\theta}_i = w_i \bar{y}_i + (1-w_i)\mu_0$ (với $\mu_0$ từ Train) cho bảng xếp hạng Case Study *Ngọc Ẩn* / *Workout Warrior*.
   - Đo độ bất định bằng **Paired Bootstrap 95% CI (`B=1000..2000`)** + **`Wilcoxon signed-rank`** trên sai số ghép cặp + **`SHAP`** (`Linear/TreeExplainer`, `SHAP dependence`) + **`OOF permutation_importance`** + đối chứng **`LODO-CV` vs `Naive Random 3-Fold`**.

---

## 5. Phán Quyết Kiểm Định Chéo, MEMANTO & Sổ `UNV-01..10` (`02_...md`)

- **Kiểm toán MEMANTO (`2026-12-11`):** Ghi nhận `0` memory BDB 2027 và `3` memories nền tảng: `d461a026-2a6b-474d-8092-6d043370dc7d` (khóa chuẩn Y3–Y4 DS), `eb19ea2f-f9f2-4d09-8447-f381215bcbe9` (Python `3.12.2` — đã cũ ở `torch/xgboost/lightgbm` nay đã cài `True`), `8f723691-64d9-4ecf-83ad-1207ebe8d770` (Context Pilot handoff).
- **Kiểm toán Workspace & Môi trường:** Có `0` CSV/PDF BDB 2027 cục bộ; Python `3.12.2` thiếu `duckdb`, `polars`, `pyarrow`, `fastparquet` (và thư viện spline ngoài chuẩn nêu tại `02_...md` §2.2). Kế thừa chuẩn từ `credit_scoring_capstone_y3_ds` (Step Cards 5 trường, Scope Guard, `Pipeline` chống leakage), `credit_scoring_capstone` (Sprint tuần & kiểm định chéo), `smr_rcp_bearing_fdd` (bounded-RAM & fail-closed), `ml_topics_swarm` (`FACT/INFERENCE/RECOMMENDATION`).
- **5 Điểm Đồng Bộ Đã Khóa Giữa `01_...md` & `03_...md` (`XREF-01..05`):** (1) `UDFAImputer` tách khỏi `SimpleImputer(median)`; (2) `y_test` giữ nguyên unshrunk, Empirical Shrinkage chỉ dùng cho Case Study; (3) M2 Pivot 3 vùng với điều kiện `GO`: `Δρ > 0`, `OOF Spearman ρ >= 0.25`, `CI_low > -0.02`, và `P(Model_Full > Model_Base) >= 75%`; (4) Chốt `1` Target (`avg_separation_at_pass_forward`, fallback `yards_per_route_run`) + `1` Metric (`OOF Spearman ρ`) ngay Bước 0; (5) Khóa `WR` chính / `DL/EDGE` dự phòng và siêu tham số mặc định cho $n \approx 100$.
- **10 Mục Cần Đóng Ngay Ngày 1–2 Trên Kaggle CSV (`UNV-01..UNV-10`):** Tỷ lệ non-null `separation_at_pass_forward`/`cushion` (`UNV-01`), schema 9 cột `player_career_successes` (`UNV-02`), tên cột `REG` & penalty (`UNV-03`), cỡ mẫu MNAR giao tập (`UNV-04`), quy ước góc `o/dir` (`UNV-05`), phân vị ngưỡng route `30/50/75` & tập `2.497`/`1.750` (`UNV-06`), độ nhạy `W=3 vs 5` & thời lượng drill WR (`UNV-07`), đo thực tế SLA `< 2 phút` (`UNV-08`), chi tiết `13` người không active & logic 3 trạng thái DL (`UNV-09`), và điểm `OOF` thực nghiệm (`UNV-10`).

---

## 6. Chiến Lược Dual-Track Kaggle vs Điểm Tuyệt Đối Trên Lớp (`05_...md`)

- **Track A1 — Kaggle Writeup (Nộp chính):** Khóa ngân sách **`1.850` từ** (an toàn dưới trần `<= 2.000` từ `150` từ) và **`9` phần tử trực quan** (`7` biểu đồ đa khung + `2` bảng tóm tắt `< 10`), kể câu chuyện *"Beyond the Stopwatch"* tích hợp đủ 4 Scenarios (*Ngọc Ẩn*, *Workout Warrior* bắt buộc `has_combine_tracking == 1`, *Training Camp 4 Archetypes*, *Minh bạch Pivot M2*) bám sát `30/30/20/20`.
- **Track A2 — Public Kaggle Notebook (Cổng Pass/Fail #2):** Kiến trúc 8 khối tự nhận diện `/kaggle/input/...` vs `data_raw/`, ẩn code ETL rườm rà qua Utility Script / `hide-input`, cố định `SEED = 42`, chứng minh Gate #1 (Combine 10 Hz $\to$ NFL `REG`) và chạy cell tự kiểm đếm số từ/hình `PASS` trước khi **Save & Run All (Commit)**.
- **Track B — Hồ sơ Học thuật nộp Giảng viên:** Trình bày bộ [`00`–`05`], repo Git 3 nhánh kèm `unittest` pass 100%, nhật ký `UNV-01..10`, bằng chứng `Zero-Leakage`, và bảng tự kiểm tra theo **Rubric 100 Điểm Đề Xuất Bởi Nhóm** trong [`05_...md`](05_khung_nop_kaggle_va_rubric_diem_toi_da.md) §4.2 (mục tiêu `>= 90/100`).

---

## 7. Bản Đồ Điều Hướng Nhanh Tới Chi Tiết (`01`–`05`)

- Cần xem **phản biện từng trang PDF (1–7), 4 Scenarios, Data Contract v2, RACI & điểm WR/DB/DL/OL** $\to$ [`01_phan_tich_phan_bien_ke_hoach_va_chon_huong.md`](01_phan_tich_phan_bien_ke_hoach_va_chon_huong.md)
- Cần xem **phân rã 10 subagent, log MEMANTO/workspace, chi tiết `XREF-01..05` & code probe `UNV-01..10`** $\to$ [`02_phan_ra_subagent_va_kiem_dinh_cheo.md`](02_phan_ra_subagent_va_kiem_dinh_cheo.md)
- Cần xem **bảng ánh xạ 1-1 phương pháp Y3–Y4 DS, chứng minh SNR/Bias-Variance & 10 câu hỏi vấn đáp** $\to$ [`03_tinh_chinh_phuong_phap_chuan_y3_y4_ds.md`](03_tinh_chinh_phuong_phap_chuan_y3_y4_ds.md)
- Cần xem **Step 0 (`day1_schema_probe.py`), 12 thẻ bước 5 trường cho TV1–TV3, toàn bộ code ETL/Modeling & `unittest`** $\to$ [`04_cam_nang_trien_khai_az_tv1_tv2_tv3.md`](04_cam_nang_trien_khai_az_tv1_tv2_tv3.md)
- Cần xem **khung phân bổ `1.850` từ & `7` hình + `2` bảng, cấu trúc Public Notebook Gate #2, Rubric 100 điểm đề xuất & Checklist `T-7` đến `T-1`** $\to$ [`05_khung_nop_kaggle_va_rubric_diem_toi_da.md`](05_khung_nop_kaggle_va_rubric_diem_toi_da.md)
