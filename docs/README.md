# NFL Big Data Bowl 2027 — Bộ Cẩm Nang Phân Tích, Kiểm Định & Triển Khai A–Z (Nhóm 3 Sinh Viên Y3–Y4 DS)

> **Chủ đề:** *Beyond the Stopwatch: Combine 10 Hz Kinematics $\to$ NFL Regular-Season Performance*  
> **Cuộc thi:** Kaggle NFL Big Data Bowl 2027 (Open & University Track — Hạn nộp: `06/01/2027`)  
> **Chuẩn mực biên soạn:** Kiểm định phản biện độc lập + Chuẩn đồ án Khoa học Dữ liệu năm 3–4 (Y3–Y4 DS) + Chế độ liêm chính `benchmark` (zero-hallucination).

---

## 1. Bản Đồ Tài Liệu (File Map `00`–`05`)

| Tệp | Vai trò cốt lõi | Đáp ứng | Khi nào cần đọc? |
| :--- | :--- | :---: | :--- |
| **[`00_BAO_CAO_TONG_HOP_A_DEN_Z.md`](00_BAO_CAO_TONG_HOP_A_DEN_Z.md)** | **Báo cáo Tổng hợp Điều hành & Trung tâm Điều hướng:** Tóm tắt toàn bộ phán quyết R1–R4, hướng đề tài đã khóa (`WR` chính / `DL/EDGE` dự phòng), cổng Pivot M2 3 vùng, 9 bẫy Tom Bliss, Stack Y3–Y4 DS, kết quả kiểm định chéo `XREF-01..05` và chiến lược Dual-Track Kaggle vs Lớp. | Tổng R1–R4 | **Đọc đầu tiên** để nắm toàn cảnh dự án trong 5–10 phút. |
| **[`01_phan_tich_phan_bien_ke_hoach_va_chon_huong.md`](01_phan_tich_phan_bien_ke_hoach_va_chon_huong.md)** | **Phản biện Kế hoạch 7 Trang & Chốt Hướng:** Rà soát Trang 1–7 đối chiếu 9 bẫy Tom Bliss, phân tích 4 Scenarios & lỗ hổng `LODO-CV`, định nghĩa cổng Pivot M2, tái cân bằng khối lượng TV1/TV2/TV3 (`~33%/34%/33%`), RACI 8 hạng mục, ma trận chấm điểm `WR/DB/DL-EDGE/OL` và **Data Contract v2**. | **R1** | Đọc khi thiết lập Data Contract v2, chỉnh sửa RACI hoặc bảo vệ lý do chọn **WR** và loại **DB**. |
| **[`02_phan_ra_subagent_va_kiem_dinh_cheo.md`](02_phan_ra_subagent_va_kiem_dinh_cheo.md)** | **Phân rã Subagent & Kiểm định Chéo (`M1 ↔ M2-A`):** Kiến trúc 5-Wave DAG 10 đầu việc chống AI tự bịa, biên bản kiểm tra MEMANTO & workspace Y3–Y4 DS, **5 chỉ thị đồng bộ `XREF-01..05`** và **Sổ đăng ký 10 giả định chưa xác thực `UNV-01..UNV-10`**. | **R2** | Đọc trước khi chạy Bước 0 (Ngày 1–2) để nắm đủ 10 điểm cần kiểm chứng trên CSV thật. |
| **[`03_tinh_chinh_phuong_phap_chuan_y3_y4_ds.md`](03_tinh_chinh_phuong_phap_chuan_y3_y4_ds.md)** | **Tinh chỉnh Phương pháp Chuẩn Y3–Y4 DS:** Ánh xạ 1-1 toàn bộ kỹ thuật vượt tầm & công thức lỗi sang phương pháp chuẩn Y3–Y4 DS dễ giải thích, chứng minh tương đương khoa học (SNR 10 Hz, Bias–Variance, Zero-Leakage) và **10 câu hỏi vấn đáp mẫu chuẩn 10 điểm**. | **R3** | Đọc khi cài đặt pipeline mô hình/đặc trưng và khi ôn tập **vấn đáp trước giảng viên**. |
| **[`04_cam_nang_trien_khai_az_tv1_tv2_tv3.md`](04_cam_nang_trien_khai_az_tv1_tv2_tv3.md)** | **Cẩm nang Thực thi A–Z cho TV1, TV2, TV3:** Hướng dẫn Bước 0 (`src/day1_schema_probe.py`), **12 thẻ bước 5 trường** (Tuần 1–4 × TV1/TV2/TV3), mã nguồn chuẩn Dual-Format (`io_utils.py`, `combine_kinematics.py`, `nfl_etl_metrics.py`, `lodo_modeling.py`) và bộ **`unittest` Data Contract & Zero-Leakage**. | **R4 (A)** | Tài liệu làm việc **hàng ngày** của TV1, TV2, TV3 trong suốt 4 tuần M1–M4. |
| **[`05_khung_nop_kaggle_va_rubric_diem_toi_da.md`](05_khung_nop_kaggle_va_rubric_diem_toi_da.md)** | **Khung Nộp Kaggle & Rubric Tự Kiểm Tra 100 Điểm Đề Xuất:** Chiến lược tách đôi Dual-Track, ngân sách **`1.850` từ (`<= 2.000`)** & **`9` visuals (`7` hình + `2` bảng `< 10`)**, thiết kế Public Kaggle Notebook Gate #2 8 khối, phụ lục giảng viên và bảng tự chấm 100 điểm. | **R4 (B)** | Đọc từ Tuần 3–4 để dựng Notebook nộp bài, cắt gọt Writeup và tự kiểm tra trước hạn `06/01/2027`. |

---

## 2. Quick-Start Theo Vai Trò

### 2.1. Dành cho Nhóm Sinh Viên (`TV1`, `TV2`, `TV3`)
1. **Đọc nhanh toàn cảnh (`10 phút`):** Đọc [`00_BAO_CAO_TONG_HOP_A_DEN_Z.md`](00_BAO_CAO_TONG_HOP_A_DEN_Z.md) để khóa chung hướng **WR (`~106`)**, dự phòng **DL/EDGE (`~113`)**, target **`avg_separation_at_pass_forward`** (dự phòng nội WR: `yards_per_route_run`) và metric **`OOF Spearman ρ`**.
2. **Bước 0 — Ngày 1–2 (Cả nhóm cùng chạy):** Mở [`04_cam_nang_trien_khai_az_tv1_tv2_tv3.md`](04_cam_nang_trien_khai_az_tv1_tv2_tv3.md) Mục 1, dựng cấu trúc Git 3 nhánh (`feat/tv1-combine`, `feat/tv2-nfl-etl`, `feat/tv3-modeling`) và chạy `src/day1_schema_probe.py` trên dữ liệu Kaggle thật để đóng 10 mục `UNV-01..UNV-10`, tạo `target_players` và chốt Target WR (`XREF-04`).
3. **Triển khai theo vai trò đã tái cân bằng (`~33%/34%/33%`):**
   - **TV1 (`~33%` — Combine Kinematics, MNAR & QA):** Làm mượt Centered Moving Average `3–5` frame + `np.gradient` trên `(x, y)` (`entity_type == 'PLAYER'`), kiểm tra `1/60 yd`, thống kê MNAR opt-out và viết `unittest` (`04_...md`).
   - **TV2 (`~34%` — NFL Streaming ETL & Tracking):** Chạy Dual-Engine (`DuckDB` trên Kaggle / `pandas(chunksize=200_000) + sqlite3` trên local), lọc `season_type == 'REG'` mùa tân binh bỏ penalty hủy, kiểm chứng đảo góc `o/dir`, log lệch khóa `2.497` & `1.750`, xuất Target Layer-1 unshrunk + nhánh dự phòng `DL/EDGE` (`04_...md`).
   - **TV3 (`~33%` — Modeling, LODO-CV & Kaggle Lead):** Cài `UDFAImputer` (`XREF-01`), chạy 5 mô hình chuẩn Y3–Y4 trên `LODO-CV` (`seed=42`), Paired Bootstrap 95% CI + `Wilcoxon`, chủ trì Cổng Pivot M2 (`XREF-03`), chạy `SHAP` + Leakage Audit, và lắp ráp bài nộp Kaggle theo [`05_khung_nop_kaggle_va_rubric_diem_toi_da.md`](05_khung_nop_kaggle_va_rubric_diem_toi_da.md).
4. **Trước hạn `06/01/2027` (`T - 7` đến `T - 1` ngày):** Thực hiện đủ Checklist ở [`05_khung_nop_kaggle_va_rubric_diem_toi_da.md`](05_khung_nop_kaggle_va_rubric_diem_toi_da.md) Mục 4.3 (chốt `summary.json`, pass `unittest`, chạy sạch Public Notebook Gate #2, tự chấm đạt `>= 90/100`).

### 2.2. Dành cho Giảng Viên Hướng Dẫn / Hội Đồng Chấm Điểm
1. **Tổng quan quyết định & tính nhất quán:** Xem [`00_BAO_CAO_TONG_HOP_A_DEN_Z.md`](00_BAO_CAO_TONG_HOP_A_DEN_Z.md) để kiểm tra nhanh mạch logic từ phản biện kế hoạch $\to$ chốt hướng $\to$ tinh chỉnh phương pháp $\to$ đóng gói nộp bài.
2. **Kiểm tra độ sâu phản biện kỹ thuật (R1):** Xem [`01_phan_tich_phan_bien_ke_hoach_va_chon_huong.md`](01_phan_tich_phan_bien_ke_hoach_va_chon_huong.md) Mục 2 & 5 để đánh giá cách xử lý 9 bẫy Tom Bliss và ma trận loại `DB` / chọn `WR`.
3. **Kiểm tra tính trung thực chống tự bịa & nguồn gốc tri thức (R2):** Xem [`02_phan_ra_subagent_va_kiem_dinh_cheo.md`](02_phan_ra_subagent_va_kiem_dinh_cheo.md) Mục 2–4 để kiểm tra đối chiếu MEMANTO, chuẩn workspace `credit_scoring_capstone_y3_ds` và sổ `UNV-01..UNV-10`.
4. **Đánh giá mức độ chuẩn Y3–Y4 DS & Vấn đáp (R3):** Xem [`03_tinh_chinh_phuong_phap_chuan_y3_y4_ds.md`](03_tinh_chinh_phuong_phap_chuan_y3_y4_ds.md) Mục 2 & 4 (Bảng ánh xạ 1-1 và 10 câu hỏi vấn đáp).
5. **Kiểm tra tách đôi Kaggle vs Học thuật & Minh bạch Rubric (R4):** Xem [`05_khung_nop_kaggle_va_rubric_diem_toi_da.md`](05_khung_nop_kaggle_va_rubric_diem_toi_da.md) Mục 1, 2 và 4.2 (có tuyên bố rõ Rubric 100 điểm là *đề xuất tự kiểm tra của nhóm*, do đề bài ghi *"Chưa có rubric riêng"*).

---

## 3. Tóm Tắt Môi Trường Thực Tế, MEMANTO & Chính Sách Liêm Chính Dữ Liệu

### 3.1. Trạng thái Workspace & Môi trường Python `3.12.2` (Đo trực tiếp `2026-12-11`)
- **Dữ liệu gốc cục bộ:** Có **`0` file CSV BDB 2027** và **`0` file PDF** trong `d:\Downloads\Machine Learning` (các file `.csv` hiện có chỉ thuộc `credit_scoring_capstone/` và `credit_scoring_capstone_y3_ds/`). Toàn bộ thông số BDB 2027 và kế hoạch 7 trang được trích dẫn trung thực từ ngữ cảnh đã xác thực (`ORIGINAL_REQUEST.md`).
- **Kiểm tra thư viện Python `3.12.2` tại máy local:**
  - **Đã cài (`True`):** `numpy`, `pandas`, `scipy`, `sklearn`, `matplotlib`, `seaborn`, `sqlite3`, `lightgbm`, `xgboost`, `shap`, `statsmodels`, `torch`.
  - **Chưa cài (`False`):** **`duckdb=False`**, **`polars=False`**, **`pyarrow=False`**, **`fastparquet=False`**, **`pygam=False`**, `catboost=False`.
- **Hệ quả kiến trúc bắt buộc:**
  1. **Dual-Format ETL & I/O:** Không mặc định máy local chạy được `.parquet` hay `DuckDB`/`Polars`; mọi module ETL/I/O trong `04_...md` tự động dùng `DuckDB` + `.parquet` trên Kaggle Notebook và fallback sang `pandas(chunksize=200_000) + sqlite3 + .csv.gz` trên máy local.
  2. **Khóa chính sách mô hình:** Loại bỏ hoàn toàn gói thiếu `pygam` và mô hình spline tự do; thay bằng `SplineTransformer(degree=2, n_knots=3, include_bias=False) + Ridge` kết hợp cây nông (`RandomForest`, `LightGBM`) + `SHAP`.

### 3.2. Kiểm định MEMANTO & Chuẩn Y3–Y4 DS trong Workspace
- **Truy xuất `memanto.exe`:** Các truy vấn `"Big Data Bowl"`, `"SHAP Ridge"`, `"NFL team"` trả về **trống**. Hệ thống ghi nhận chính xác **3 memory hoạt động** (`2026-12-05`):
  - `d461a026-2a6b-474d-8092-6d043370dc7d` *(instruction)*: Giữ tài liệu ở chuẩn **Year-3 Data Science** (ML, giải thích trực quan, loại trừ quy chuẩn ngân hàng doanh nghiệp và kinh tế lượng cao học).
  - `eb19ea2f-f9f2-4d09-8447-f381215bcbe9` *(fact)*: Môi trường Windows Python `3.12.2` *(lưu ý đã lỗi thời ở `torch`, `xgboost`, `lightgbm` vì kiểm tra ngày `2026-12-11` cho thấy 3 gói này đã cài `True`)*.
  - `8f723691-64d9-4ecf-83ad-1207ebe8d770` *(instruction)*: Quy tắc lưu handoff có cấu trúc qua Context Pilot.
- **Chuẩn tham chiếu trong Workspace:** Kế thừa trực tiếp cấu trúc 5 trường Step Cards, Scope Guard, `Split-Before-Scaling`, `seed=42`, bounded-RAM chunking và `FACT/INFERENCE/RECOMMENDATION` từ `credit_scoring_capstone_y3_ds`, `credit_scoring_capstone`, `smr_rcp_bearing_fdd`, và `ml_topics_swarm`.

### 3.3. Quy tắc `[CHƯA XÁC THỰC / CẦN KIỂM TRA TRÊN DATA THỰC]`
- Mọi thông số chưa đo trực tiếp trên 9 file CSV BDB 2027 (như tỷ lệ non-null `separation_at_pass_forward`/`cushion`, tên cột penalty hủy pha, phân bố 13 cầu thủ không active, **SLA ETL `< 2 phút`** của PDF trang 5, và điểm `OOF` thực nghiệm) đều được gắn cờ **`[CHƯA XÁC THỰC / CẦN KIỂM TRA TRÊN DATA THỰC]`** (tổng hợp thành 10 mục `UNV-01..UNV-10` trong `02_...md` §4) và chỉ được thay thế bằng kết quả thực đo từ `day1_schema_probe.py` / `summary.json` khi nhóm chạy trên dữ liệu Kaggle thật.
