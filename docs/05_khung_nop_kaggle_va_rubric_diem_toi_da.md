# 05. Khung Nộp Kaggle (`<= 2.000` Từ, `< 10` Hình/Bảng), Bản Thiết Kế Public Notebook Gate #2 & Rubric Tự Kiểm Tra 100 Điểm

> **Vai trò biên soạn:** Milestone M3B Implementer — Kiến trúc sư Nộp bài Kaggle & Chuẩn hóa Thang điểm Học thuật.  
> **Nguồn đối chiếu bắt buộc (Strict Reference Scope):**
> - `ORIGINAL_REQUEST.md` (Quy định Kaggle BDB 2027 Open & University Track: hạn nộp `06/01/2027`, giới hạn nộp chính `<= 2.000` từ, `< 10` bảng/biểu đồ, 2 cổng Pass/Fail, thang điểm Football 30% / Data Science 30% / Writeup 20% / Data Viz 20%, ghi chú *"Chưa có rubric riêng"*).
> - `01_phan_tich_phan_bien_ke_hoach_va_chon_huong.md` (Khóa Hướng chính **WR `n ~ 106`**, Dự phòng **DL/EDGE `n ~ 113`**, Data Contract v2, Cổng Pivot M2 3 vùng).
> - `02_phan_ra_subagent_va_kiem_dinh_cheo.md` (Chỉ thị đồng bộ **`XREF-01`..`XREF-05`** và Sổ đăng ký **`UNV-01`..`UNV-10`**).
> - `03_tinh_chinh_phuong_phap_chuan_y3_y4_ds.md` (Khóa Stack mô hình chuẩn Y3–Y4 DS, Scope Guard & quy chuẩn chống leakage).
>
> **Nguyên tắc chống tự bịa (`Zero-Hallucination Policy`):** Mọi chỉ số thực nghiệm (`OOF Spearman ρ`, `OOF RMSE`, `OOF R²`, Bootstrap CI, tên cầu thủ cụ thể, tỷ lệ non-null thực đo) chỉ được phép điền sau khi chạy pipeline trên dữ liệu Kaggle thực tế; tại thời điểm lập khung, toàn bộ các ô kết quả đều gắn nhãn **`[CHƯA XÁC THỰC / ĐIỀN SAU KHI CHẠY DATA THỰC]`**.

---

## 1. Chiến Lược Tách Đôi (Dual-Track Separation Strategy)

### 1.1. Tại sao phải tách đôi Kaggle Submission và Báo cáo Học thuật trên lớp?

Một sai lầm phổ biến của các nhóm sinh viên khi thi Kaggle kết hợp đồ án môn học là **gộp chung một tài liệu dài dòng để nộp cả hai nơi**. Điều này gây hỏng cả hai mục tiêu:
- **Nếu nộp nguyên Báo cáo Học thuật lên Kaggle:** Giám khảo NFL/Kaggle sẽ **loại thẳng hoặc trừ nặng điểm Writeup (20%)** vì vi phạm trần cứng **`<= 2.000` từ** và **`< 10` bảng/biểu đồ**, đồng thời làm loãng thông điệp *"Beyond the Stopwatch"* bởi các đoạn kiểm chứng môi trường Python hay mã nguồn ETL dài hàng trăm dòng.
- **Nếu chỉ nộp bản rút gọn `<= 2.000` từ cho Giảng viên chấm điểm trên lớp:** Giảng viên Khoa học Dữ liệu sẽ thiếu bằng chứng về kiểm định chống rò rỉ dữ liệu (`LODO-CV` vs `Naive Random Split`), nhật ký xác thực `UNV-01..UNV-10`, bộ `unittest` Data Contract v2, lý giải toán học chuẩn Y3–Y4 DS và phân bổ công việc `~33%`/thành viên.

Vì vậy, nhóm áp dụng **Kiến trúc Tách Đôi 3 Lớp Sản Phẩm** (không trùng lặp vô ích với các tài liệu `01`–`04`):

| Lớp Sản Phẩm | Đối tượng chấm & Mục tiêu | Giới hạn & Định dạng Bắt buộc | Nội dung GIỮ LẠI (Cốt lõi) | Nội dung CẮT BỎ / CHUYỂN SANG LỚP KHÁC |
| :--- | :--- | :--- | :--- | :--- |
| **Track A1 — Kaggle Writeup** *(Bài nộp chính trên Kaggle)* | Giám khảo NFL & Kaggle (`Football 30%`, `DS 30%`, `Writeup 20%`, `Data Viz 20%`) | **`<= 1.900` từ** (dự phòng `>= 100` từ dưới trần `2.000`), **`<= 9` bảng + biểu đồ** (`7` hình + `2` bảng `< 10`), văn phong súc tích kiểu điều hành/scouting | - Câu chuyện *"Beyond the Stopwatch"* trên **WR (`n ~ 106`)**.<br>- Bằng chứng Pass/Fail Gate #1 (Combine 10 Hz $\to$ NFL `REG`).<br>- Kết quả `LODO-CV` (`OOF Spearman ρ`, Paired Bootstrap 95% CI).<br>- 4 Scenarios (*Ngọc Ẩn*, *Workout Warrior*, *Training Camp*, *Pivot M2* nếu có). | - Không dán code ETL dài, không liệt kê chi tiết `UNV-01..UNV-10`, không bàn về thiếu `duckdb`/`polars` trên Windows local, không giải thích lại giáo trình Y3–Y4 DS. |
| **Track A2 — Public Kaggle Notebook** *(Cổng Pass/Fail #2)* | Hệ thống chấm tái lập & Giám khảo kỹ thuật Kaggle | Notebook công khai (`/kaggle/input/...`), chạy sạch từ trên xuống dưới (`Run All`), `SEED = 42`, code ETL gọn/thu gọn (`hide-input` / Utility Script) | - Pipeline sạch: đọc CSV $\to$ Data Contract v2 $\to$ Kinematics `3–5` frame $\to$ `LODO-CV` $\to$ xuất đúng `7` hình + `2` bảng + tự kiểm tra từ/hình.<br>- Chứng minh Pass/Fail Gate #1 & `summary.json`. | - Không để các cell thử nghiệm nháp, `print` rác hàng nghìn dòng, hay nhánh debug local `sqlite3` làm rối mạch đọc (đóng gói hàm tương thích trong Utility Script hoặc cell ẩn). |
| **Track B — Phụ lục Kỹ thuật & Hồ sơ Lớp** *(Đính kèm nộp Giảng viên)* | Giảng viên môn ML/DS (`00`–`05` + Repo Git + Slide/Vấn đáp) | Không giới hạn số từ; dẫn chiếu thẳng tới `01_...md` (Kiểm định kế hoạch), `02_...md` (Kiểm định chéo & `UNV`), `03_...md` (Chuẩn Y3–Y4), `04_...md` (Playbook TV1–TV3) | - Bằng chứng không rò rỉ (`LODO-CV` vs `Naive Random Split`).<br>- Bảng giải trình `XREF-01..XREF-05` & nhật ký đã chạy `UNV-01..UNV-10`.<br>- Rubric tự kiểm tra 100 điểm đề xuất & đối đáp vấn đáp. | - Không lặp lại nguyên văn 12 Step Cards của `04_...md` hay toàn bộ ma trận 9 bẫy của `01_...md` (chỉ dẫn chiếu và tóm tắt bằng chứng nghiệm thu). |

---

## 2. Khung Nộp Kaggle Writeup Chính Xác (Word & Visual Budget Audit)

### 2.1. Bảng Phân Bổ Ngân Sách Từ (`<= 1.900` Từ) & Hình/Bảng (`9 < 10`)

Toàn bộ cấu trúc dưới đây khóa chặt **tổng ngân sách = `1.850` từ** (an toàn **`150` từ** dưới trần `2.000` từ của Kaggle) và **tổng số phần tử trực quan = `9`** (`7` biểu đồ + `2` bảng tóm tắt, an toàn dưới trần `< 10`):

| Mục trong Kaggle Writeup | Ngân sách Từ | Bảng / Biểu đồ đính kèm | Trọng tâm chấm Kaggle được phục vụ | Mục tiêu truyền tải cốt lõi (Đã khóa theo `XREF-01..05`) |
| :--- | :---: | :--- | :--- | :--- |
| **0. Title & Executive Summary** | **`180`** | *(Không)* | Writeup (`20%`) + Football (`30%`) | Nêu luận điểm chính *"Beyond the Stopwatch"*: động học 10 Hz (`burst`, `deceleration/braking`, `COD`) tại Combine bổ sung giá trị dự báo cho **`avg_separation_at_pass_forward`** của **WR (`n ~ 106`)** vượt lên trên `forty` và `draft_overall_pick`. |
| **1. Football Problem & Data Rigor** | **`320`** | **Bảng 1** *(Visual #1)* | Football (`30%`) + DS (`30%`) | Giải thích tại sao `forty` (chạy thẳng không giảm tốc) bỏ sót kỹ năng cắt route tách hậu vệ của WR; tóm tắt chuẩn làm sạch (lọc `entity_type == 'PLAYER'`, bỏ `dis`/`a` sai lệch, chuẩn hóa mùa tân binh `REG`, tách `is_udfa` + MNAR opt-out). |
| **2. 10 Hz Physics & LODO-CV Modeling** | **`420`** | **Hình 1, 2, 3** & **Bảng 2** *(Visual #2–#5)* | Data Science (`30%`) + Data Viz (`20%`) | Mô tả ngắn gọn Centered Moving Average (`3–5` frame) + Central Difference trên `(x, y)`; bộ mô hình chuẩn Y3–Y4 khớp `lodo_modeling.py` (`Baseline_Ridge`, `Kinematics_Only_Ridge`, cùng 5 mô hình Full: `Linear_Ridge`, `ElasticNet`, `Spline_Ridge`, `RandomForest`, `LightGBM` + `SHAP`); kết quả `LODO-CV` trên metric chính **`OOF Spearman ρ`** + Paired Bootstrap 95% CI. |
| **3. Football Insights & 4 Scouting Scenarios** | **`530`** | **Hình 4, 5, 6** *(Visual #6–#8)* | Football (`30%`) + Data Viz (`20%`) + Writeup (`20%`) | Khai thác sâu giá trị bóng bầu dục: (a) *Ngọc Ẩn* (~170 từ, dùng OOF residual + Empirical Shrinkage $\hat{\theta}_i$); (b) *Workout Warrior* (~150 từ); (c) *Cá nhân hóa Training Camp* (~140 từ, 4 hồ sơ WR); (d) *Minh bạch Pivot M2 / Ngưỡng quyết định* (~70 từ). |
| **4. Robustness, Sensitivity & Limitations** | **`250`** | **Hình 7** *(Visual #9)* | Data Science (`30%`) + Writeup (`20%`) | Chứng minh không rò rỉ (`LODO-CV` vs `Naive Random Split`), kiểm tra độ nhạy cửa sổ làm mượt (`W=3` vs `W=5`), kiểm tra độ chệch MNAR opt-out (`has_combine_tracking`), ngưỡng cơ hội (`30/50/75` routes), và giới hạn cỡ mẫu nhỏ ($n \approx 106$). |
| **5. Conclusion & Scouting Takeaways** | **`150`** | *(Không)* | Football (`30%`) + Writeup (`20%`) | 3 khuyến nghị ngắn gọn, hành động được ngay cho Giám đốc Tuyển trạch (*Scouting Director*) và HLV WR trước NFL Draft & Training Camp. |
| **TỔNG CỘNG (AUDIT)** | **`1.850` từ** *(Dư `150` từ so với `2.000`)* | **`7` Hình + `2` Bảng = `9` Visuals** *(Đạt `< 10`)* | **Bao phủ 100% (`30/30/20/20`)** | **Tuân thủ tuyệt đối trần Kaggle & Khóa phương pháp `XREF-01..05`.** |

> **Quy tắc kiểm đếm Visual của Kaggle (`< 10` bảng/biểu đồ):**
> - Mọi hình ghép nhiều khung (*multi-panel figure*, ví dụ `1x2` hoặc `2x2` subplots trong cùng 1 ảnh `matplotlib`) được tính là **1 biểu đồ** miễn là có chung 1 thông điệp thống nhất và chữ dễ đọc trên màn hình laptop (font tối thiểu `10–11 pt`).
> - Tuyệt đối **không** nhồi thêm bảng phụ hay ảnh trang trí ngoài `7` Hình + `2` Bảng đã khóa ở trên (tổng = `9`). Các bảng thống kê phụ (như chi tiết `13` cầu thủ không active hoặc bảng nhạy từng fold) đặt trong **Phụ lục Lớp / Notebook log text**, không xuất dưới dạng Markdown table hoặc ảnh figure trong bài Writeup.

---

### 2.2. Thiết Kế Chi Tiết `2` Bảng Tóm Tắt & `7` Biểu Đồ Chuẩn 20% Data Viz

Tất cả các số liệu thực nghiệm trong mẫu dưới đây phải được điền từ `artifacts/summary.json` sau khi chạy pipeline thật trên Kaggle:

#### Bảng 1 (Visual #1) — Tóm tắt Cohort, Kiểm soát Bẫy Dữ liệu & Mẫu Hợp lệ (`WR`, `2023–2025`)
- **Mục đích:** Chứng minh với giám khảo Data Science (30%) rằng nhóm làm chủ hoàn toàn cấu trúc dữ liệu BDB 2027 và không bị rơi vào bẫy chọn mẫu/cohort.
- **Cột đề xuất:** `Draft Cohort (2023 / 2024 / 2025 / Total)` | `Tổng WR (players.csv)` | `Có Combine 10 Hz PLAYER` | `WR Đạt Ngưỡng Route Tân Binh (REG)` | `Tỷ lệ Opt-out MNAR (%)` | `Trung vị Avg Separation (yd)`.
- **Giá trị hiện tại:** `[CHƯA XÁC THỰC / ĐIỀN SAU KHI CHẠY DATA THỰC]` (khớp `UNV-01`, `UNV-04`, `UNV-06`).

#### Bảng 2 (Visual #2) — So sánh Hiệu năng Mô hình trên `LODO-CV` (`3` Folds `2023/2024/2025`, `SEED=42`)
- **Mục đích:** Bảng chứng cứ trung tâm cho Data Science Score (30%) theo đúng `XREF-04` và `XREF-05`.
- **Dòng mô hình bắt buộc (khớp `src/lodo_modeling.py`: `Baseline_Ridge` + `Kinematics_Only_Ridge` + `5` mô hình Full chuẩn Y3–Y4 DS):**
  1. `Baseline_Ridge` (`draft_overall_pick` qua `UDFAImputer` in-fold, `is_udfa`, `forty`, `vertical`, `broad_jump`, `cone`, `shuttle`)
  2. `Kinematics_Only_Ridge` (chỉ các đặc trưng `cb_*` từ Combine 10 Hz)
  3. `Linear_Ridge` (`Baseline + cb_*`)
  4. `ElasticNet` (`Baseline + cb_*`)
  5. `Spline_Ridge` (`SplineTransformer(degree=2, n_knots=3, include_bias=False) + Ridge` trên tối đa `2–3` biến động học cốt lõi + `Baseline + cb_*`)
  6. `RandomForest` (`n_estimators=200, max_depth=3, min_samples_leaf=10, random_state=42`)
  7. `LightGBM` (`max_depth=3, num_leaves=7, min_child_samples=12, learning_rate=0.04, n_estimators=100, random_state=42`)
- **Cột chỉ số bắt buộc:** `OOF Spearman ρ (Metric Chính)` | `OOF RMSE` | `OOF R²` | `Δρ vs Baseline [Paired Bootstrap 95% CI]` | `Wilcoxon p-value (trên |e_base| vs |e_new|)`.
- **Giá trị hiện tại:** `[CHƯA XÁC THỰC / ĐIỀN SAU KHI CHẠY DATA THỰC]` (khớp `UNV-10`).

#### Thiết kế chi tiết `7` Biểu Đồ (Visual #3 – #9):

| Mã Visual | Tên Biểu đồ & Bố cục | Thông điệp cốt lõi (Title dạng kết luận — Action Title) | Dữ liệu & Phương pháp vẽ | Nhãn kiểm chứng |
| :---: | :--- | :--- | :--- | :--- |
| **Hình 1** *(Visual #3)* | **Cơ chế Vật lý 10 Hz & Cổng Pass/Fail #1** *(2 panels ngang `1x2`)* | *Panel A:* Làm mượt có tâm `3–5` frame khử nhiễu `15–23 cm` mà không làm mất đỉnh phanh; *Panel B:* Tốc độ giảm tốc Combine liên hệ trực tiếp với `separation` mùa tân binh (`REG`). | *Panel A:* Đường vận tốc/gia tốc thô vs sau Centered Moving Average (`W=5`) + Central Difference trên `1` attempt WR mẫu (`entity_type=='PLAYER'`).<br>*Panel B:* Scatter + đường xu hướng tuyến tính/percentile giữa `cb_peak_decel_p05` (hoặc `cb_cod_speed_retention`) và `avg_separation_at_pass_forward` kèm chú thích `OOF/raw Spearman ρ`. | `[CHƯA XÁC THỰC / ĐIỀN SAU KHI CHẠY DATA THỰC]` |
| **Hình 2** *(Visual #4)* | **Hiệu năng LODO-CV theo từng Khóa & Bootstrap $\Delta\rho$** *(2 panels `1x2`)* | Mô hình Combine+Kinematics vượt Baseline Stopwatch trên cả LODO-CV lẫn phân phối Bootstrap (`B=2.000`). *(Hoặc trung thực nếu kích hoạt Pivot).* | *Panel A:* Grouped bar/dot chart `Spearman ρ` từng fold (`2023`, `2024`, `2025`) cho `Baseline_Ridge` vs mô hình chính tốt nhất.<br>*Panel B:* Histogram phân phối `Δρ = ρ(New) - ρ(Base)` qua `2.000` lần Paired Bootstrap kèm vạch `0` và `95% CI` (nêu rõ điều kiện **`GO` của Cổng Pivot M2**: `Δρ > 0` VÀ `OOF Spearman ρ >= 0.25` VÀ `CI_low > -0.02` VÀ `P(win) >= 75%`). | `[CHƯA XÁC THỰC / ĐIỀN SAU KHI CHẠY DATA THỰC]` |
| **Hình 3** *(Visual #5)* | **Giải thích Mô hình: Permutation Importance & SHAP Dependence** *(2 panels `1x2`)* | Những biến động học nào đóng góp thật sự vượt lên trên `forty` và quan hệ phi tuyến của chúng ra sao? | *Panel A:* Top 8 biến theo `OOF permutation_importance` (kèm thanh sai số) hoặc `SHAP` summary bar trên mô hình chính.<br>*Panel B:* `SHAP dependence plot` (từ `LightGBM` nông) đối chiếu đường cong mượt của `Spline_Ridge` cho biến động học số 1 (ví dụ ngưỡng tốc độ/giảm tốc tối ưu). | `[CHƯA XÁC THỰC / ĐIỀN SAU KHI CHẠY DATA THỰC]` |
| **Hình 4** *(Visual #6)* | **Bản đồ 4 Góc Tuyển trạch: Dự báo Baseline vs Thực tế NFL** *(1 scatter quadrant rõ nét)* | Lộ diện nhóm ***Ngọc Ẩn*** (Combine tốt, Draft muộn/UDFA) và ***Workout Warrior*** (Forty nhanh, thực chiến kém). | Trục X: Dự đoán từ `Baseline_Ridge` (Draft + Stopwatch); Trục Y: Thực tế NFL (`avg_separation_at_pass_forward` hoặc xếp hạng chuẩn hóa dùng Empirical Shrinkage $\hat{\theta}_i$ chỉ cho Case Study theo `XREF-02`). Màu điểm biểu thị `cb_cod_speed_retention` / OOF residual của `Model_Full`. Khoanh vùng & gắn nhãn tên 2–3 cầu thủ tiêu biểu mỗi góc (chọn thuần túy theo top OOF residual, không chọn tay). | `[CHƯA XÁC THỰC / ĐIỀN SAU KHI CHẠY DATA THỰC]` |
| **Hình 5** *(Visual #7)* | **Đối chiếu Hồ sơ Vận động: *Ngọc Ẩn* vs *Workout Warrior*** *(2 panels `1x2`)* | Vì sao 2 WR có `forty` tương đương lại tạo khoảng trống (`separation`) khác hẳn nhau trên sân NFL? | *Panel A:* Đường cong vận tốc $s(t)$ và gia tốc có dấu $a_{\text{signed}}(t)$ trong pha tăng tốc–phanh–chuyển hướng tại Combine của `1` WR *Ngọc Ẩn* vs `1` WR *Workout Warrior*.<br>*Panel B:* Phân phối `separation_at_pass_forward` trên các pha chạy route mùa tân binh (`REG`) của 2 cầu thủ đó (hoặc radar 4 chỉ số Combine vs NFL). | `[CHƯA XÁC THỰC / ĐIỀN SAU KHI CHẠY DATA THỰC]` |
| **Hình 6** *(Visual #8)* | **Khung Cá nhân hóa Training Camp (4 Archetypes WR)** *(Heatmap / 2x2 Quadrant Matrix)* | Chuyển hóa kết quả mô hình thành giáo án Training Camp riêng cho từng nhóm điểm mạnh–yếu động học. | Phân 4 nhóm hồ sơ đơn giản theo trung vị `cb_burst_speed_1s` (cao/thấp) $\times$ `cb_peak_decel_p05` / `cb_cod_speed_retention` (cao/thấp), hiển thị `n` cầu thủ, `avg_separation` trung vị mỗi ô và 1 khuyến nghị bài tập Training Camp tương ứng (*Deceleration/Shin-angle*, *Get-off Burst*, *All-around Route Craft*, *Foundational Mechanics*). | `[CHƯA XÁC THỰC / ĐIỀN SAU KHI CHẠY DATA THỰC]` |
| **Hình 7** *(Visual #9)* | **Kiểm toán Độ vững & Thiên lệch: Leakage, Smoothing & MNAR** *(3 panels nhỏ `1x3`)* | Kết quả không đến từ rò rỉ dữ liệu, chọn tham số cửa sổ, hay thiên lệch cầu thủ bỏ tập Combine. | *Panel A:* `LODO-CV` vs `Naive Random 3-Fold` (minh họa khoảng cách lạc quan giả nếu rò rỉ theo khóa Draft).<br>*Panel B:* Độ nhạy `OOF Spearman ρ` khi đổi cửa sổ làm mượt `W=3` vs `W=5` và ngưỡng exposure `30 / 50 / 75` routes.<br>*Panel C:* So sánh `draft_overall_pick` & `avg_separation` giữa nhóm đủ Combine Tracking vs nhóm Opt-out (`MNAR`). | `[CHƯA XÁC THỰC / ĐIỀN SAU KHI CHẠY DATA THỰC]` |

---

### 2.3. Chiến Lược Lồng Ghép 4 Scenarios Vào Mục Football Insight (30%) Trong `530` Từ

Để đạt điểm tối đa phần **Football Score (30%)** mà không bị tràn chữ (`<= 530` từ cho Mục 3), nhóm viết theo công thức **"1 Con Số Chốt + 1 Câu Chuyện Cầu Thủ + 1 Hành Động Cho HLV"**:

1. **Scenario 1 — *Ngọc Ẩn* (`~170` từ + Hình 4, Hình 5):**
   - **Quy tắc chống *cherry-picking* (`01_...md` §3.1):** Chỉ lấy top `2–3` cầu thủ có `OOF residual = y_pred_full - y_pred_base` dương lớn nhất (tức mô hình Combine 10 Hz nhận ra tiềm năng cao hơn hẳn Draft/Stopwatch) **VÀ** đứng top bảng xếp hạng hiệu suất điều chỉnh theo số cơ hội bằng **Empirical Shrinkage $\hat{\theta}_i = w_i \bar{y}_i + (1-w_i)\mu_0$** (`XREF-02`: chỉ dùng cho Case Study xếp hạng, tuyệt đối không dùng để biến đổi `y_test` khi chấm `LODO-CV`).
   - Nhấn mạnh cầu thủ Vòng 5–7 hoặc `is_udfa == 1` có `forty` bình thường nhưng chỉ số giảm tốc/giữ tốc độ khi cắt góc (`cb_cod_speed_retention`) nằm top phân vị.
2. **Scenario 2 — *Workout Warrior* (`~150` từ + Hình 4, Hình 5):**
   - Chọn `1–2` cầu thủ có `forty` nhanh / Draft cao (`y_pred_base` cao) nhưng chỉ số kiểm soát phanh/chuyển hướng kém và hiệu suất separation thực tế thấp.
   - **Ràng buộc MNAR (`01_...md` §3.1):** Chỉ chọn cầu thủ **có dữ liệu tracking hợp lệ (`has_combine_tracking == 1`)** làm *Workout Warrior*, không gán nhầm các ngôi sao bỏ tập Combine (*opt-out*) vào nhóm này.
3. **Scenario 3 — *Cá nhân hóa Training Camp* (`~140` từ + Hình 6):**
   - Diễn đạt chuẩn xác mối liên hệ tương quan (không khẳng định nhân quả tuyệt đối trên mẫu quan sát $n \approx 106$): chia WR tân binh thành **4 hồ sơ vận động** (`Burst × Braking/COD`), chỉ ra mỗi hồ sơ cần ưu tiên bài tập nào trong giai đoạn *Rookie Minicamp / Training Camp* (ví dụ: WR chạy thẳng nhanh nhưng mất tốc độ khi cắt route nên ưu tiên bài tập hạ trọng tâm & phanh 2 bước trước điểm break thay vì tập chạy nước rút tuyến tính).
4. **Scenario 4 — *Minh bạch Pivot M2* (`~70` từ — Khung điều kiện sẵn sàng):**
   - **Nếu WR đạt Cổng GO (`XREF-03` hiệu chỉnh):** Viết 2–3 câu ngắn gọn khẳng định tính trung thực khoa học: nhóm đã thiết lập trước ngưỡng Pivot M2 định lượng ở Tuần 2 (yêu cầu đồng thời **`Δρ > 0` VÀ `OOF Spearman ρ >= 0.25` VÀ `CI_low > -0.02` VÀ `P(win) >= 75%`**) và xác nhận tín hiệu WR vượt cả 4 điều kiện này nên tiếp tục đào sâu WR (kèm ghi chú đã loại `DB` ngay từ khâu kiểm toán dữ liệu do lỗi cắt cụt drill `6.0 s` năm `2024`).
   - **Nếu WR rơi vào Vùng Xám / Hard Pivot tại M2 (`XREF-03`):** Nếu không thỏa đồng thời 4 điều kiện `GO` (hoặc rơi vào Vùng Xám / `OOF R² < 0.02` & `OOF ρ < 0.15` & `P(win) < 50%`), bài Writeup chính tự động chuyển trục chính sang Target Tracking NFL (nếu Vùng Xám đạt) hoặc sang **Hướng Dự Phòng #1 (`DL/EDGE`, `n ~ 113`)** với cấu trúc `1.850` từ và `9` Visuals giữ nguyên (chỉ thay *Ngọc Ẩn WR* bằng *Ngọc Ẩn Pass-Rusher: Get-off & Bend vượt 40-yd dash*, xử lý đủ logic 3 trạng thái `quick_pressure`/`time_to_pressure` của Bẫy #7).

---

### 2.4. Bộ Khung Mẫu Chuẩn Bài Nộp Kaggle (Skeleton Ready-to-Fill)

Nhóm sử dụng khung Markdown dưới đây để soạn bản thảo cuối cùng (viết bằng tiếng Anh chuẩn Kaggle khi nộp thi, hoặc đối chiếu song ngữ trước khi dịch chuẩn xác; mọi `[...]` là ô điền số liệu thật từ `summary.json`):

```markdown
# Beyond the Stopwatch: Quantifying 10 Hz Deceleration & Route-Break Efficiency in NFL Wide Receivers

## Executive Summary (~180 words)
Traditional NFL Combine evaluation relies heavily on linear stopwatch drills like the 40-yard dash (`forty`), yet Wide Receivers (WR) create separation through rapid deceleration and sharp change-of-direction (COD) rather than straight-line speed alone. Using 10 Hz Combine tracking (`combine_tracking.csv`) linked to NFL Regular Season rookie performance (`player_play.csv`, 2023–2025 cohorts, `n = [UNV-04]` WRs), we test whether physics-cleaned kinematic features add out-of-sample predictive value beyond draft capital (`draft_overall_pick`, `is_udfa`) and stopwatch metrics. Evaluated strictly under Leave-One-Draft-Out Cross-Validation (`LODO-CV`, `seed=42`), [Model_Best] achieves `OOF Spearman ρ = [UNV-10]` vs. `[UNV-10]` for the Draft+Stopwatch baseline (`Δρ = [UNV-10]`, 95% Paired Bootstrap CI `[UNV-10]`). We translate these findings into a reproducible scouting quadrant uncovering "Hidden Gems" (*Ngọc Ẩn*), "Workout Warriors," and individualized Training Camp prescriptions.

## 1. Football Problem & Data Rigor (~320 words) + [Table 1]
- Why 40-yd dash misses WR route-separation mechanics (`avg_separation_at_pass_forward`).
- Verified Data Rigor & 9-Trap Safeguards:
  1. Filtered strictly to `entity_type == 'PLAYER'` (removing `551` `BALL` attempts on `54` WR/TE in 2025).
  2. Recomputed velocity/acceleration via Centered Moving Average (`3–5` frames) + Central Difference on `(x, y)` (avoiding `dis` scale drift, unsigned `a >= 0`, and 10 Hz jitter amplification).
  3. Eliminated 2023 (3 seasons) vs. 2025 (1 season) tenure skew by isolating **rookie-season Regular Season (`REG`)** routes (`LEFT JOIN` from `player_play` logging `2,497` tracking-only keys and `1,750` un-tracked plays) and filtering minimum route exposure (`[UNV-06]`).
  4. Handled Undrafted Free Agents (`is_udfa`) via in-fold post-Round-7 pick encoding (`265`) and Combine opt-outs via explicit MNAR missingness indicators.

## 2. 10 Hz Feature Physics & LODO-CV Modeling (~420 words) + [Fig 1, Fig 2, Fig 3, Table 2]
- Phase-segmented Combine features: `cb_burst_speed_1s`, `cb_peak_speed_p95`, `cb_peak_accel_p95`, `cb_peak_decel_p05`, `cb_cod_speed_retention`.
- Explainable model suite fit inside `LODO-CV` (`ColumnTransformer` strictly fit on 2 training draft classes, matching `src/lodo_modeling.py`): `Baseline_Ridge`, `Kinematics_Only_Ridge`, and 5 Full models (`Linear_Ridge`, `ElasticNet`, `Spline_Ridge` with `SplineTransformer(degree=2, n_knots=3)`, shallow `RandomForest` with `max_depth=3, min_samples_leaf=10`, and depth-capped `LightGBM` with `max_depth=3, num_leaves=7, min_child_samples=12`).
- Report primary metric `OOF Spearman ρ` + `RMSE`/`R²` + Paired Bootstrap 95% CI (`B=2,000`) + `Wilcoxon` + `SHAP` / `permutation_importance`.

## 3. Football Insights & Scouting Scenarios (~530 words) + [Fig 4, Fig 5, Fig 6]
- **Hidden Gems (*Ngọc Ẩn*):** Top OOF-residual late-round/UDFA WRs ranked with Empirical Shrinkage $\hat{\theta}_i$ (used strictly for scouting case studies, never inside CV test evaluation).
- **Workout Warriors:** Fast `forty` WRs with `has_combine_tracking == 1` whose deceleration/COD lags behind linear speed.
- **Training Camp Personalization:** 4 WR movement archetypes (`Burst × Decel/COD`) mapped to targeted camp drills (observational correlation, non-causal framing).
- **Pre-Specified Decision Discipline:** Reference pre-locked M2 Pivot Gate & cohort checks (explaining why DB was excluded due to 2024 `6.0s` drill truncation).

## 4. Robustness, Sensitivity & Limitations (~250 words) + [Fig 7]
- Anti-leakage proof: `LODO-CV` vs. `Naive Random 3-Fold` gap.
- Sensitivity: `W=3` vs. `W=5` smoothing frames & route threshold (`30/50/75`).
- MNAR opt-out comparison & small-sample (`n ~ 106`) confidence interval width caveats.

## 5. Conclusion & Actionable Takeaways (~150 words)
- 3 concrete scouting & coaching rules ready for the 2027 NFL Draft & Rookie Minicamp.
```

---

## 3. Bản Thiết Kế Cổng Pass/Fail #2: Public Kaggle Notebook Hoàn Chỉnh

Theo quy định cuộc thi (`ORIGINAL_REQUEST.md`), nhóm phải vượt qua **2 cổng Pass/Fail**:
1. **Gate #1:** Chứng minh mối liên kết từ dữ liệu **Combine 10 Hz** $\to$ **Hiệu suất NFL Regular Season** (`season_type == 'REG'`).
2. **Gate #2:** Công khai một **Public Kaggle Notebook** hoàn chỉnh, chạy sạch từ đầu đến cuối (*clean top-to-bottom run*), có thể tái lập 100%.

### 3.1. Kiến trúc Notebook 8 Khối Chuẩn Kaggle (Tương thích Dual-Env & Ẩn Code Rườm Rà)

Để Notebook vừa **chạy sạch không lỗi trên `/kaggle/input/...`** vừa **đẹp mắt đối với giám khảo chấm 20% Writeup + 20% Data Viz**, cấu trúc Notebook `final_submission.ipynb` phải tuân thủ 8 khối sau:

| Thứ tự Cell / Khối | Chế độ hiển thị trên Kaggle | Nhiệm vụ kỹ thuật chi tiết | Kiểm tra tương thích Dual-Env (Kaggle vs Local) |
| :--- | :--- | :--- | :--- |
| **Cell 1 — Title, Narrative Hook & Gate #1 Summary** | Markdown *(Hiển thị)* | Tiêu đề, Tóm tắt điều hành (`~180` từ), tuyên bố rõ ràng Hướng chính (`WR`) và cách đáp ứng Pass/Fail Gate #1 (`Combine 10 Hz -> NFL Regular Season`). | Độc lập môi trường. |
| **Cell 2 — Environment Setup, `SEED=42` & Dual-Backend Loader** | Code *(Ẩn input: `hide-input` hoặc `#@title Setup`)* | Khóa `SEED = 42` (`random`, `np.random`, `os.environ["PYTHONHASHSEED"]`). Tự động phát hiện đường dẫn `/kaggle/input/nfl-big-data-bowl-2027/` (nếu chạy trên Kaggle) hoặc `./data_raw/` (nếu chạy local). Kiểm tra `duckdb`, `polars`, `pyarrow` $\to$ ưu tiên `DuckDB/Polars` trên Kaggle và tự động fallback sang `pandas(chunksize=200_000) + sqlite3 + .csv.gz` trên local (`SPEC.md` §2.3). | **Bắt buộc test cả 2 nhánh** để không lỗi `ImportError` khi chạy ở local Python `3.12.2` (`duckdb=False, polars=False, pyarrow=False`). |
| **Cell 3 — Helper Functions / Kaggle Utility Script (`bdb27_utils`)** | **Kaggle Utility Script** *(hoặc 1 cell code thu gọn `hide-input`)* | Chứa toàn bộ hàm ETL sạch theo Data Contract v2: lọc `entity_type == 'PLAYER'`, Centered Moving Average (`W=3, 5`), `np.gradient(..., 0.1)`, streaming `game_tracking` theo chunk, chuẩn hóa tọa độ & góc `o, dir` (`play_direction == 'left'`), tạo `is_udfa`, tính `LODO-CV`, `Paired Bootstrap CI`, và vẽ `7` biểu đồ chuẩn style. | Tách logic phức tạp vào Utility Script giúp Notebook chính chỉ dài `~250–350` dòng code gọi hàm, **giảm 80% rác thị giác** cho giám khảo! |
| **Cell 4 — Pass/Fail Gate #1 Verification & Bảng 1** | Markdown + Code *(Ẩn code, **Hiện output Bảng 1 & Log kiểm chứng**)* | In bảng kiểm toán ngắn gọn: `combine_tracking` (`PLAYER` vs `BALL` loại `551` dòng), `games.csv` lọc `season_type == 'REG'`, khóa **mùa tân binh**, log `2.497` khóa tracking thiếu `player_play` & `1.750` dòng `player_play` thiếu tracking, xuất **Bảng 1** và **Hình 1** (chứng minh Gate #1). | Không để log pandas thô dài hàng trang; chỉ xuất 1 DataFrame summary gọn (`6–8` dòng). |
| **Cell 5 — Modeling (`LODO-CV`), Bảng 2 & Hình 2–3** | Markdown + Code *(Ẩn code, **Hiện Bảng 2 & Hình 2–3**)* | Chạy `LODO-CV` 3 folds (`2023/2024/2025`) với `ColumnTransformer` fit trọn trong Train fold (`UDFAImputer` trong `src/lodo_modeling.py` theo `XREF-01` tách khỏi `SimpleImputer(median)`), so sánh đủ `Baseline_Ridge` + `Kinematics_Only_Ridge` + `5` mô hình Full (`Linear_Ridge`, `ElasticNet`, `Spline_Ridge`, `RandomForest`, `LightGBM`), tính `OOF Spearman ρ`, Paired Bootstrap 95% CI (`B=2000`), `Wilcoxon`, `SHAP`, `permutation_importance` và kiểm tra Cổng `GO` (`Δρ > 0` & `ρ >= 0.25` & `CI_low > -0.02` & `P(win) >= 75%`). Xuất **Bảng 2**, **Hình 2**, **Hình 3**. | Cố định `random_state=42`, `n_jobs=1` hoặc cố định seed để kết quả tái lập 100% giữa 2 lần `Run All`. |
| **Cell 6 — Football Insights & 4 Scenarios (Hình 4–6)** | Markdown + Code *(Ẩn code, **Hiện Hình 4–6**)* | Tính Empirical Shrinkage $\hat{\theta}_i$ (`XREF-02`) **chỉ trên bảng xếp hạng Case Study** (tách rời khỏi `y_test` LODO-CV), xác định top *Ngọc Ẩn*, *Workout Warrior* (bắt buộc `has_combine_tracking == 1`), và 4 Archetypes Training Camp. Xuất **Hình 4**, **Hình 5**, **Hình 6**. | Đảm bảo không bị lỗi font chữ khi vẽ nhãn cầu thủ lên biểu đồ (`adjustText` hoặc offset thủ công rõ ràng). |
| **Cell 7 — Robustness, Anti-Leakage Audit & Hình 7** | Markdown + Code *(Ẩn code, **Hiện Hình 7**)* | Chạy đối chứng `LODO-CV` vs `Naive Random 3-Fold`, độ nhạy `W=3` vs `W=5`, ngưỡng route `30/50/75`, và bảng/biểu đồ MNAR opt-out. Xuất **Hình 7**. | Ghi `summary.json` chứa toàn bộ con số thực nghiệm để đồng bộ với Writeup. |
| **Cell 8 — Self-Audit Gate #2 (Word Count, Visual Count & Schema Check)** | Code *(Hiện output `PASS` màu xanh)* | Đoạn kiểm tra tự động cuối Notebook: đếm số từ trong các cell Markdown nộp Writeup (`<= 2.000`, cảnh báo nếu `> 1.900`), đếm số bảng + hình (`<= 9 < 10`), kiểm tra `NaN`/`inf` trong OOF predictions và xác nhận lưu `summary.json`. | Bắt buộc trả `PASS` trước khi ấn **Save & Run All (Commit)** và chuyển Notebook sang **Public**. |

---

### 3.2. Đoạn Mã Mẫu Cho Cell 2 (Dual-Env Detector) & Cell 8 (Auto-Audit Word/Visual Count)

Nhóm tích hợp trực tiếp hai đoạn kiểm tra ngắn gọn, chạy được ngay không phụ thuộc gói lạ vào Public Kaggle Notebook:

```python
# === CELL 2: DETERMINISM & DUAL-ENV PATH/ENGINE DETECTOR ===
import os, random, importlib.util
from pathlib import Path
import numpy as np

SEED = 42
random.seed(SEED)
np.random.seed(SEED)
os.environ["PYTHONHASHSEED"] = str(SEED)

KAGGLE_INPUT = Path("/kaggle/input/nfl-big-data-bowl-2027")
RAW_DIR = KAGGLE_INPUT if KAGGLE_INPUT.exists() else Path("data_raw")
OUT_DIR = Path("/kaggle/working/artifacts") if Path("/kaggle/working").exists() else Path("artifacts")
OUT_DIR.mkdir(parents=True, exist_ok=True)

HAS_DUCKDB = importlib.util.find_spec("duckdb") is not None
HAS_POLARS = importlib.util.find_spec("polars") is not None
HAS_PARQUET = (importlib.util.find_spec("pyarrow") is not None) or (
    importlib.util.find_spec("fastparquet") is not None
)
print(f"[ENV] RAW_DIR={RAW_DIR} | duckdb={HAS_DUCKDB} | polars={HAS_POLARS} | parquet={HAS_PARQUET}")
```

```python
# === CELL 8: PRE-SUBMISSION SELF-AUDIT (WORD <= 1900, VISUALS <= 9) ===
import json, re
from pathlib import Path

def audit_writeup_budget(markdown_text: str, n_figures: int, n_tables: int, max_words: int = 1900):
    # Loại bỏ khối code/LaTeX dài nếu không tính vào văn bản xuôi, đếm chặt theo word token
    tokens = re.findall(r"\b[\w'-]+\b", markdown_text)
    word_count = len(tokens)
    total_visuals = n_figures + n_tables
    assert word_count <= 2000, f"FAIL Kaggle Hard Limit: {word_count} > 2000 words!"
    assert total_visuals < 10, f"FAIL Kaggle Hard Limit: {total_visuals} >= 10 visuals!"
    status = "PASS (SAFE MARGIN)" if word_count <= max_words else "WARN (NEAR 2000 LIMIT)"
    report = {
        "word_count": word_count,
        "safety_margin_to_2000": 2000 - word_count,
        "n_figures": n_figures,
        "n_tables": n_tables,
        "total_visuals": total_visuals,
        "status": status,
    }
    print(json.dumps(report, indent=2, ensure_ascii=False))
    return report

# Gọi hàm này trên chuỗi văn bản cuối cùng trước khi Publish:
# audit_writeup_budget(FINAL_WRITEUP_TEXT, n_figures=7, n_tables=2)
```

---

## 4. Phụ Lục Sư Phạm Cho Giảng Viên & Rubric Tự Kiểm Tra 100 Điểm Đề Xuất

### 4.1. Checklist Giải Trình Sư Phạm Trước Hội Đồng / Giảng Viên

Khi bảo vệ đồ án trên lớp, nhóm trình bày **4 bằng chứng kiểm toán** dưới đây (dẫn chiếu nguồn rõ ràng từ `01`–`04` để tránh dài dòng):

1. **Chứng minh Không Rò Rỉ Dữ Liệu (`Zero-Leakage Proof` — `03_...md` §3.1 & `XREF-01..02`):**
   - **Tách thời gian theo Khóa Draft (`LODO-CV`):** Folds là `2023`, `2024`, `2025`. Đối chiếu thêm `Naive Random 3-Fold` để chứng minh nếu chia ngẫu nhiên (trộn cầu thủ cùng khóa draft), điểm đánh giá sẽ tăng ảo do mất tính tổng quát hóa sang khóa tuyển mới.
   - **Đóng gói `Pipeline`:** Mọi `SimpleImputer`, `StandardScaler`, `SplineTransformer` chỉ `.fit()` trên `2` khóa Train.
   - **Xử lý UDFA đúng nghiệp vụ (`XREF-01`):** `draft_overall_pick` của UDFA tách khỏi `SimpleImputer(median)` chung, được gán tất định trong fold bằng `max_pick_in_train + 5` (hoặc `265`, đứng sau Vòng 7) kèm biến nhị phân `is_udfa`.
   - **Bảo toàn `y_test` (`XREF-02`):** Target đánh giá `avg_separation_at_pass_forward` trên tập Test giữ nguyên tỷ lệ thực tế chưa co rút; Empirical Shrinkage $\hat{\theta}_i$ chỉ phục vụ xếp hạng Case Study *Ngọc Ẩn* / *Workout Warrior*.
2. **Nhật ký Minh Bạch Xác Thực Dữ Liệu (`UNV-01..UNV-10` — `02_...md` §4):**
   - Nhóm nộp kèm file log `artifacts/unv_probe_report.json` ghi lại toàn bộ kết quả đo thật ở Ngày 1–2 (Bước 0) cho 10 mục `UNV-01..UNV-10`: tỷ lệ non-null `separation_at_pass_forward` trên WR vs DB (`UNV-01`), cấu trúc 9 cột của `player_career_successes.csv` (`UNV-02`), tên cột `REG` & penalty (`UNV-03`), cỡ mẫu opt-out MNAR (`UNV-04`), đồ thị kiểm chứng xoay góc `o/dir` (`UNV-05`), phân phối ngưỡng `30/50/75` routes (`UNV-06`), độ nhạy `W=3` vs `W=5` (`UNV-07`), benchmark RAM/thời gian ETL (`UNV-08`), chi tiết `13` cầu thủ không active (`UNV-09`), và bảng điểm `OOF` thực nghiệm (`UNV-10`).
3. **Giải trình Chuẩn Kiến Thức Y3–Y4 DS (`03_...md` §2 & §4):**
   - Toàn bộ pipeline chỉ sử dụng các phương pháp chuẩn sinh viên năm 3–4 Khoa học Dữ liệu (`Ridge`, `ElasticNet`, `SplineTransformer(degree=2, n_knots=3) + Ridge`, `RandomForest`, `LightGBM` giới hạn độ sâu, `SHAP`, `permutation_importance`, Centered Moving Average + Central Difference, `LODO-CV` + Paired Bootstrap 95% CI + `Wilcoxon`/`Spearman`), **loại bỏ hoàn toàn** các mô hình hộp đen hoặc hậu đại học vượt tầm, bảo đảm 100% thành viên hiểu và tự giải trình được từng công thức khi vấn đáp.
4. **Cân Bằng Đóng Góp & Kiểm Thử Tự Động (`01_...md` §4 & `04_...md`):**
   - Chứng minh lịch sử Git commit cân đối (`~33%` TV1 Combine + `target_players` + `unittest`; `~34%` TV2 Streaming ETL + Target; `~33%` TV3 Modeling + Anti-leakage + Kaggle Submission) và toàn bộ `unittest` Data Contract v2 đều `PASS`.

---

### 4.2. Rubric Tự Kiểm Tra 100 Điểm Đề Xuất Bởi Nhóm (Team-Proposed Self-Check Rubric)

> **⚠️ TUYÊN BỐ NGUỒN GỐC BẮT BUỘC (`Provenance Disclosure`):**  
> Tài liệu `ORIGINAL_REQUEST.md` nêu rõ: ***"Chưa có rubric riêng"***. Vì vậy, thang điểm 100 dưới đây **KHÔNG phải rubric chính thức của giảng viên hay của ban tổ chức Kaggle**, mà là **Rubric Tự Kiểm Tra Đề Xuất Bởi Nhóm (*Team-Proposed Self-Check Rubric*)**, được xây dựng bằng cách ánh xạ tỷ lệ thuận theo **4 trọng số đã xác thực của Kaggle (`30% / 30% / 20% / 20%`)** kết hợp với các tiêu chuẩn học thuật của đồ án chuẩn Y3–Y4 DS (`credit_scoring_capstone_y3_ds`).

#### A. Điều kiện Tiên quyết — 2 Cổng Pass/Fail Bắt Buộc (Nếu `FAIL` 1 trong 2 cổng $\to$ `0 / 100` & Không đủ điều kiện nộp)
- [ ] **Cổng Pass/Fail #1 (Combine 10 Hz $\to$ NFL Regular Season):** Chứng minh rõ ràng biến đổi từ `combine_tracking.csv` (`entity_type == 'PLAYER'`) sang hiệu suất `season_type == 'REG'` trên `player_play.csv` (mùa tân binh) / `game_tracking`, không lẫn Preseason/Playoffs và không lẫn `BALL`.
- [ ] **Cổng Pass/Fail #2 (Public Kaggle Notebook Hoàn Chỉnh):** Notebook đặt chế độ **Public**, chạy sạch từ trên xuống dưới (`Save & Run All`) trên `/kaggle/input/nfl-big-data-bowl-2027/` không lỗi, cố định `SEED = 42`, tạo ra đúng toàn bộ `7` hình + `2` bảng và tuân thủ trần `<= 2.000` từ, `< 10` bảng/biểu đồ.

#### B. Thang Điểm Tự Đánh Giá Chi Tiết (`100` Điểm = `30 + 30 + 20 + 20`)

| Hạng mục (Ánh xạ Trọng số Kaggle) | Điểm Tối Đa | Mã Tiêu Chí | Tiêu chí Tự Kiểm Tra Định Lượng & Bằng chứng Bắt buộc (`PASS` mới được cộng điểm) | Điểm tự chấm |
| :--- | :---: | :---: | :--- | :---: |
| **1. Football Score (`30%` $\to$ `30` điểm)** | **30** | **F1** *(8 đ)* | **Đúng bài toán & Nghiệp vụ NFL:** Giải thích sắc nét vì sao `forty` không đủ đo năng lực tách hậu vệ (`avg_separation_at_pass_forward`), giữ chuẩn `REG` mùa tân binh, phân tách rõ ràng Layer-1 vs Layer-3 (`2023` 3 mùa vs `2025` 1 mùa). | ___ / 8 |
| | | **F2** *(8 đ)* | **Chiến lược hóa giải bẫy dữ liệu đặc thù:** Xử lý đủ `551` dòng `BALL`, tránh `dis`/`a >= 0`/nhiễu `15–23 cm`, xử lý `is_udfa` (`XREF-01`) và MNAR opt-out (`UNV-04`), không tính khoảng cách cầu thủ khác khi `< 22` người/pha. | ___ / 8 |
| | | **F3** *(8 đ)* | **Giá trị Scouting (*Ngọc Ẩn* & *Workout Warrior*):** Chọn cầu thủ dựa trên OOF residual + Empirical Shrinkage $\hat{\theta}_i$ (`XREF-02`), kiểm tra điều kiện `has_combine_tracking == 1` cho *Workout Warrior*, câu chuyện có chiều sâu chuyên môn bóng bầu dục. | ___ / 8 |
| | | **F4** *(6 đ)* | **Tính hành động (*Actionability*) & Trung thực nhân quả:** Khuyến nghị Training Camp cụ thể theo `4` hồ sơ vận động, không tuyên bố nhân quả quá đà từ dữ liệu quan sát, minh bạch quyết định Cổng Pivot M2 (`GO`: `Δρ > 0` & `ρ >= 0.25` & `CI_low > -0.02` & `P(win) >= 75%`). | ___ / 6 |
| **2. Data Science Score (`30%` $\to$ `30` điểm)** | **30** | **D1** *(8 đ)* | **Vật lý 10 Hz & Đặc trưng sạch:** Centered Moving Average (`3–5` frame) + Central Difference từ `(x, y)`, đặc trưng phân pha (`0–1s` burst, `p95` speed, `p05` decel, `COD retention`), có kiểm tra độ nhạy `W=3` vs `W=5` (`UNV-07`). | ___ / 8 |
| | | **D2** *(8 đ)* | **Zero-Leakage & LODO-CV:** `Pipeline(ColumnTransformer -> Model)` fit 100% trong Train fold (`2023/2024/2025`), giữ `y_test` nguyên gốc chưa co rút (`XREF-02`), có đối chứng `LODO-CV` vs `Naive Random Split` và chạy `PASS` toàn bộ `unittest`. | ___ / 8 |
| | | **D3** *(8 đ)* | **Chuẩn Y3–Y4 DS & Thống kê chặt chẽ:** Khóa trước `1` Target (`avg_separation_at_pass_forward` hoặc `yards_per_route_run`) + `1` Metric (`OOF Spearman ρ`), đủ `Baseline_Ridge` + `Kinematics_Only_Ridge` + `5` mô hình Full (`Linear_Ridge`, `ElasticNet`, `Spline_Ridge`, `RandomForest`, `LightGBM`), có `Paired Bootstrap 95% CI (B=1000..2000)` & `Wilcoxon`, **0 kỹ thuật vượt tầm**. | ___ / 8 |
| | | **D4** *(6 đ)* | **Giải thích & Độ nhạy:** Có `SHAP` (`Linear/TreeExplainer`, `SHAP dependence`) + `OOF permutation_importance`, phân tích độ nhạy ngưỡng route (`30/50/75`) và thiên lệch MNAR opt-out (`complete-case` vs `full`). | ___ / 6 |
| **3. Writeup Score (`20%` $\to$ `20` điểm)** | **20** | **W1** *(6 đ)* | **Tuân thủ tuyệt đối giới hạn Kaggle:** Tổng số từ thực đo **`<= 1.900`** (dưới trần `2.000` >= 100 từ), tổng số bảng + biểu đồ **`<= 9`** (`< 10`), hàm tự kiểm tra ở Cell 8 báo `PASS`. | ___ / 6 |
| | | **W2** *(7 đ)* | **Cấu trúc & Mạch kể chuyện (*Storytelling*):** Tóm tắt điều hành gọn sắc, mạch logic liền mạch *Vấn đề $\to$ Dữ liệu/Vật lý $\to$ Mô hình $\to$ Scouting $\to$ Giới hạn*, không có thuật ngữ rác hay code thô lọt vào bài Writeup. | ___ / 7 |
| | | **W3** *(7 đ)* | **Hồ sơ Học thuật & Vấn đáp Giảng viên:** Đủ tài liệu `00`–`05`, log xác thực `UNV-01..UNV-10` có số đo thật, minh bạch nguồn mọi số liệu (0 bịa đặt), cả 3 thành viên trả lời trôi chảy bộ câu hỏi phản biện (`03_...md` §4). | ___ / 7 |
| **4. Data Viz Score (`20%` $\to$ `20` điểm)** | **20** | **V1** *(7 đ)* | **Action Titles & Thông điệp rõ ngay khi lướt:** Cả `7` hình và `2` bảng đều có tiêu đề dạng kết luận (*Action Title*), chú thích đơn vị (`yd/s`, `yd/s²`, `s`, `routes`) và nguồn cohort rõ ràng. | ___ / 7 |
| | | **V2** *(7 đ)* | **Thẩm mỹ, Dễ đọc & Bảng màu nhất quán:** Không chồng chữ (*overlapping labels*), font `>= 10 pt`, bảng màu an toàn cho người mù màu (*colorblind-safe*, ví dụ Okabe-Ito/Viridis, cố định 1 màu cho *Ngọc Ẩn* và 1 màu cho *Workout Warrior* xuyên suốt Hình 4–5). | ___ / 7 |
| | | **V3** *(6 đ)* | **Tính trung thực trực quan (*Visual Integrity*):** Trục tọa độ hợp lý (không cắt trục giả tạo phóng đại chênh lệch nhỏ), thể hiện rõ thanh sai số / khoảng tin cậy Bootstrap (Hình 2, 3, 7) và đánh dấu rõ dữ liệu thật vs đường xu hướng. | ___ / 6 |
| **TỔNG ĐIỂM TỰ KIỂM TRA** | **100** | | **Mục tiêu nghiệm thu trước khi nộp:** `>= 90 / 100` (Không có tiêu chí nào dưới `70%` mức điểm tối đa). | **___ / 100** |

---

### 4.3. Checklist Pre-Submission Cuối Cùng Trước Hạn `06/01/2027`

Thực hiện tuần tự theo mốc thời gian ngược từ ngày khóa sổ `06/01/2027`:

- **Mốc `T - 7 ngày` (Chậm nhất `30/12/2026` — Đóng băng Mô hình & Số liệu):**
  - [ ] Hoàn tất xác thực `UNV-01..UNV-10` trên dữ liệu Kaggle thật và lưu `artifacts/unv_probe_report.json`.
  - [ ] Chạy toàn bộ bộ kiểm thử `unittest` Data Contract v2 (`04_...md`) $\to$ `100% PASS`.
  - [ ] Khóa `artifacts/summary.json` (`SEED=42`), thay thế toàn bộ các nhãn `[CHƯA XÁC THỰC / ĐIỀN SAU KHI CHẠY DATA THỰC]` trong bản nháp Writeup bằng số liệu thực đo từ `summary.json`.
- **Mốc `T - 3 ngày` (Chậm nhất `03/01/2027` — Chạy Sạch Public Kaggle Notebook Gate #2):**
  - [ ] Tải Notebook lên Kaggle, gắn đúng dataset `nfl-big-data-bowl-2027` tại `/kaggle/input/...`.
  - [ ] Bật chế độ ẩn cell code ETL dài (`hide-input` / Utility Script), giữ nguyên toàn bộ kết quả Bảng `1–2` và Hình `1–7`.
  - [ ] Chạy **Save & Run All (Commit)** từ đầu đến cuối: xác nhận chạy `0` lỗi, cell tự kiểm tra cuối báo `word_count <= 1900` (`<= 2000`) và `total_visuals <= 9` (`< 10`).
  - [ ] Chuyển Notebook sang trạng thái **Public** và gắn link chính xác vào Kaggle Writeup.
- **Mốc `T - 1 ngày` (Chậm nhất `05/01/2027` — Kiểm tra chéo 3 thành viên & Nộp bài):**
  - [ ] **TV1 + TV2 + TV3** mở Notebook trên một trình duyệt ẩn danh (Incognito) để xác nhận Notebook thật sự Public, ảnh hiển thị sắc nét, không lỗi font/chồng chữ.
  - [ ] Đối chiếu chéo từng con số trong Writeup với Bảng 1, Bảng 2 và `summary.json` (sai số làm tròn khớp 100%).
  - [ ] Chấm lại **Rubric Tự Kiểm Tra 100 Điểm Đề Xuất** (đạt `>= 90/100`), ấn **Submit** trên Kaggle trước hạn `06/01/2027` ít nhất 24 giờ để tránh nghẽn hệ thống.
  - [ ] Đóng gói hồ sơ nộp Giảng viên trên lớp: link Kaggle Public Notebook + bản PDF/Markdown Writeup + bộ tài liệu `nfl_bdb_2027_team_guide/` (`00`–`05`) + repo Git sạch.
