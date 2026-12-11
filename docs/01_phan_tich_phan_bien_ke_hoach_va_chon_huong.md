# 01. Phân Tích Phản Biện Kế Hoạch 7 Trang, Kiểm Định 9 Bẫy Kỹ Thuật BDB 2027 & Chốt Hướng Đề Tài

> **Vai trò biên soạn:** Chuyên gia / Giảng viên hướng dẫn Machine Learning & Data Science (Milestone M1).  
> **Đối tượng sử dụng:** Nhóm 3 sinh viên năm 3–4 ngành Khoa học Dữ liệu (TV1, TV2, TV3) tham gia **NFL Big Data Bowl 2027** (Open & University Track, hạn nộp `06/01/2027`, giới hạn nộp chính `<= 2.000` từ và `< 10` bảng/biểu đồ; 2 cổng Pass/Fail: ánh xạ Combine 10 Hz $\to$ NFL regular-season và Public Kaggle Notebook hoàn chỉnh; thang điểm: Football Score 30%, Data Science Score 30%, Writeup 20%, Data Viz 20%).  
> **Nguyên tắc chống tự bịa (Zero-Hallucination Policy):** Toàn bộ số liệu định lượng, tên file, tên cột và bẫy kỹ thuật trong tài liệu này chỉ trích xuất từ:
> 1. **Ngữ cảnh Turn 1** (kết quả xác thực thực tế bộ dữ liệu BDB 2027 từ Kaggle & diễn đàn Host Tom Bliss).
> 2. **PDF 7 trang** (bản tóm tắt kế hoạch phân công nhóm 3 thành viên).
> 3. **Kiểm tra môi trường thực tế** trên máy cục bộ Python `3.12.2` ngày `2026-12-11` (`SPEC.md`).
> Mọi tỷ lệ non-null, phân phối chi tiết, schema cột chưa liệt kê hoặc thời gian chạy chưa được kiểm chứng trực tiếp trên các file CSV thô đều **bắt buộc gắn cờ `[CHƯA XÁC THỰC / CẦN KIỂM TRA TRÊN DATA THỰC]`**.

---

## 1. Tóm Tắt Phán Quyết Nhanh (Executive Audit Summary)

Kế hoạch 7 trang của nhóm có **ý tưởng chủ đề rất đúng hướng** (*"Beyond the Stopwatch"* — chứng minh giá trị gia tăng của dữ liệu tracking 10 Hz tại NFL Combine so với các chỉ số bấm giờ truyền thống như `forty`), cấu trúc thư mục rõ ràng và có tư duy chia nhánh Git, thiết lập Data Contract từ sớm. Tuy nhiên, khi đối chiếu trực diện với **9 bẫy kỹ thuật xác thực từ Host Tom Bliss** và **môi trường Python thực tế**, kế hoạch hiện tại mắc **6 lỗ hổng chí mạng** nếu triển khai nguyên văn sẽ dẫn tới sai lệch kết quả khoa học hoặc gãy pipeline:

1. **Sai công thức vật lý & bỏ qua bẫy Combine Tracking:** PDF trang 5 đề xuất tính thẳng `jerk = Δa/Δt` trên dữ liệu 10 Hz (bị nhiễu vị trí `15–23 cm` nuốt chửng), chưa lọc `entity_type == 'PLAYER'` (dính `551` attempts `BALL` trên `54` WR/TE năm `2025` vẫn mang `nfl_id` cầu thủ), chưa cảnh báo cột `dis` bị lệch `~1/3` quãng đường `(x, y)`, `a >= 0` không phải đạo hàm tốc độ có dấu, thiếu cột `o`, và lượng tử hóa `1/60 yd` năm 2023–2024 vs 2025.
2. **Định nghĩa sai/mơ hồ Target Tầng 1 vs Tầng 3:** PDF trang 2 gộp chung kết quả nhiều mùa từ `player_career_successes.csv` (chỉ tính Regular Season) mà không chuẩn hóa lệch thời gian thi đấu (**khóa 2023 có 3 mùa vs khóa 2025 chỉ có 1 mùa**), đồng thời chưa quy định khóa join khi `player_play.csv` thiếu `2.497` khóa tracking WR/TE/FB và có `1.750` dòng `player_play` không có tracking.
3. **Mất cân bằng khối lượng ẩn nghiêm trọng giữa TV1 – TV2 – TV3:** PDF ghi mỗi người `~33%`, nhưng thực tế TV2 phải gánh `~2.12 GB` (4 file `game_tracking` + `player_play.csv` 64 cột không có `plays.csv` + `games.csv` + `player_career_successes.csv`), trong khi TV1 chỉ xử lý `~80 MB` (`combine_tracking.csv`) với pipeline chưa sửa bẫy vật lý.
4. **Xung đột công cụ & gói phần mềm tại môi trường local:** PDF trang 4–5 ép dùng `DuckDB`/`Polars` xuất `.parquet` với SLA `< 2 phút`, nhưng kiểm tra môi trường local Python `3.12.2` cho thấy **`duckdb=False`, `polars=False`, `pyarrow=False`, `fastparquet=False`, `pygam=False`**. Vì vậy SLA `< 2 phút` là `[CHƯA XÁC THỰC / CẦN KIỂM TRA TRÊN DATA THỰC]`, và hệ thống bắt buộc phải có cơ chế Dual-Format (`.parquet` trên Kaggle/khi cài đủ gói vs `.csv.gz` + `sqlite3` chunking trên máy local).
5. **Sử dụng mô hình vượt khung hoặc thiếu thư viện (`GAM` / `pygam`):** `pygam` không cài được/không có sẵn trên môi trường local và GAM không ràng buộc vượt quá phạm vi giải thích trực quan chuẩn sinh viên năm 3–4 DS. Cần khóa chính sách **cấm `pygam`/GAM hộp đen**, thay bằng `Ridge` bậc 2 hoặc `SplineTransformer(degree=2, n_knots=3)` + cây nông (`RF: max_depth=3, min_samples_leaf=10; LightGBM: max_depth=3, num_leaves=7, min_child_samples=12`) + `SHAP`.
6. **Chưa có ngưỡng Pivot M2 định lượng & xử lý mẫu nhỏ/MNAR:** Với cỡ mẫu `n ~ 106–113` mỗi vị trí và 3 fold LODO-CV (`2023/2024/2025`, mỗi fold chỉ `~30–40` người), nếu không có ngưỡng dữ liệu & ngưỡng cải thiện định lượng so với Baseline Stopwatch ở Milestone M2, nhóm rất dễ sa lầy vào tương quan giả (spurious correlation) hoặc Pivot quá muộn.

---

## 2. Phân Tích Phản Biện Kế Hoạch 7 Trang (Trang 1–7) Đối Chiếu 9 Bẫy Tom Bliss & Môi Trường Thực Tế

Bảng và phân tích dưới đây rà soát toàn diện **từng trang (Trang 1 đến Trang 7)** của bản kế hoạch gốc, đối chiếu trực tiếp với **Ngữ cảnh Turn 1** và **Kiểm tra môi trường thực tế**.

### 2.1. Rà soát Trang 1: Chủ đề & Phân bổ 9 file CSV (~2.31 GB / ~2.2 GiB, 158 cột)

- **Nội dung PDF Trang 1:** Đặt tên chủ đề *Combine to NFL Performance (Beyond the Stopwatch)*; phân bổ 9 file:
  - **TV1:** `combine_tracking.csv` (`79.91 MB`), dùng chung `combine_results.csv`.
  - **TV2:** `player_play.csv` (`140.07 MB`), `game_tracking_2023/2024/2025.csv` (`319.92 / 684.69 / 975.20 MB`), `games.csv`, dùng chung `player_career_successes.csv`.
  - **TV3:** `players.csv`, dùng chung `combine_results.csv` và `player_career_successes.csv`.
- **Phản biện chuyên gia & Lỗi cần sửa:**
  1. **Thiếu cảnh báo sai lệch Data Description trên `player_play.csv`:** Ngữ cảnh Turn 1 xác thực `player_play.csv` có `64` cột và **`314.197` dòng thực tế** (chứ không phải `316.338` dòng như Data Description của Kaggle), và **KHÔNG có file `plays.csv`** tách riêng. Kế hoạch không nhắc điều này nên TV2 rất dễ viết code tìm `plays.csv` hoặc assert sai số dòng.
  2. **Bỏ sót tính chất đặc thù của `game_tracking_2023/2024/2025.csv`:** Cả 3 file có `12` cột (`3.665.443`, `7.827.944`, `11.160.903` dòng theo Turn 1), có đủ `o` và `dir`, **nhưng chỉ chứa các tân binh thuộc cohort 510 người (`< 22` cầu thủ trên mỗi pha bóng)**. PDF chưa cảnh báo điều này, dễ khiến TV2 tính các chỉ số tương tác đồng đội/đối thủ (như khoảng cách tới hậu vệ gần nhất từ tọa độ tracking) bị **sai hoàn toàn về mặt vật lý** do thiếu các cầu thủ kỳ cựu trên sân!
  3. **Mất cân bằng dung lượng & độ phức tạp (xem chi tiết Mục 4):** TV2 giữ toàn bộ 4 file tracking NFL + `player_play` + `games` (`> 2.1 GB`), còn TV1 chỉ giữ `79.91 MB` Combine.

### 2.2. Rà soát Trang 2: Target 3 tầng, LODO-CV & 4 Scenarios

- **Nội dung PDF Trang 2:** Đề xuất Target 3 tầng (`player_play.csv` lọc REG bỏ penalty hủy; `game_tracking` 2023–2025; `player_career_successes.csv` & `players.csv`); đánh giá Success Criteria trên `LODO-CV`; liệt kê 4 Scenarios (*Ngọc Ẩn*, *Workout Warrior*, *Cá nhân hóa Training Camp*, *Pivot tại M2*).
- **Phản biện chuyên gia & Lỗi cần sửa:**
  1. **Lẫn lộn giữa Tầng 1 (Play/Season Performance) và Tầng 3 (Career Success):** Theo Host Tom Bliss (`discussion/752544`), `player_career_successes.csv` (`510` dòng, `9` cột) **chỉ tính Regular Season**. Tuy nhiên, khóa Draft 2023 đã có **3 mùa NFL** (`2023, 2024, 2025`), trong khi khóa 2025 mới có **1 mùa (`2025`)**. Nếu dùng thẳng tổng chỉ số sự nghiệp làm target Tầng 3 mà không chuẩn hóa theo số mùa active/số trận, mô hình sẽ học **năm Draft** thay vì năng lực cầu thủ! Tương tự, ở **Tầng 1 (`player_play.csv`)**, phải lọc **chỉ mùa tân binh** (hoặc chuẩn hóa theo tỷ lệ `per-snap` / `per-route` / `per-pass-rush`) để đảm bảo tính công bằng xuyên suốt 3 khóa `2023–2025`. Lưu ý: schema chi tiết của `player_career_successes.csv` là theo từng mùa hay tổng hợp cộng dồn trên 510 dòng là `[CHƯA XÁC THỰC / CẦN KIỂM TRA TRÊN DATA THỰC]` (510 dòng trùng với 510 cầu thủ gợi ý khả năng cao là 1 dòng/cầu thủ tổng hợp sự nghiệp, do đó rủi ro lệch 3 mùa vs 1 mùa càng nghiêm trọng!).
  2. **Chưa lọc `497/510` cầu thủ active & `is_udfa`:** Theo Turn 1, chỉ `497/510` cầu thủ có dữ liệu active trên sân NFL, và trong `players.csv` (`510` dòng, `10` cột), cột `draft_overall_pick` bị **null cho cầu thủ UDFA** (Undrafted Free Agents). PDF không quy định tạo cờ `is_udfa = 1` và cách điền khuyết đúng bản chất thể thao (`draft_overall_pick` **KHÔNG** điền bằng `SimpleImputer(strategy="median")` mà điền bên trong fold Train theo công thức `max_pick_in_train + 5`, ví dụ `~265` — ngay sau vòng 7 Draft — kết hợp với biến chỉ báo `is_udfa = 1`).
  3. **Lỗi logic về penalty hủy pha trên `player_play.csv`:** PDF ghi *"lọc REG bỏ penalty hủy"* — tên cột chính xác trên `player_play.csv` dùng để lọc Regular Season (hoặc phải join với `games.csv` để lấy `season_type == 'REG'`) và tên cột cờ penalty hủy pha hiện là `[CHƯA XÁC THỰC / CẦN KIỂM TRA TRÊN DATA THỰC]`. Cần kiểm tra schema thực tế của `games.csv` (`7` cột, `1.002` trận) và `player_play.csv` (`64` cột) ở Bước 0.

### 2.3. Rà soát Trang 3: 3 Hướng đề tài (+ OL dự phòng), Bước 0 & Pipeline 3 nhánh

- **Nội dung PDF Trang 3:** Đưa ra 3 hướng: Hướng A (`WR ~106`), Hướng B (`DB ~113`), Hướng C (`DL/EDGE ~113`), dự phòng `OL (~121)`; thiết lập Bước 0 (chốt 1 hướng, tạo `target_players.csv`, schema 2 bảng trung gian, Git) và chạy 3 nhánh song song.
- **Phản biện chuyên gia & Lỗi cần sửa:**
  1. **Bước 0 chưa bao gồm Audit 9 bẫy trước khi khóa hướng:** Nếu TV1/TV2 chạy song song ngay sau Bước 0 mà chưa kiểm tra tỷ lệ opt-out Combine (bẫy 9 — MNAR) và tỷ lệ non-null của target theo từng vị trí (đặc biệt bẫy 6 trên DB và bẫy 7 trên DL/EDGE), cả nhóm có thể làm xong feature rồi mới phát hiện thiếu mẫu nghiêm trọng ở M2.
  2. **Thiếu quy định Join Semantics trong `target_players.csv`:** Chưa xử lý bài toán `2.497` khóa tracking WR/TE/FB không có trong `player_play.csv` và `1.750` dòng `player_play` không có tracking.

### 2.4. Rà soát Trang 4: Cấu trúc thư mục, Data Contract v1 & Git

- **Nội dung PDF Trang 4:** Quy định thư mục (`data_raw/`, `data_processed/`, `src/`, `notebooks/`, `figures/`), Data Contract (`1 dòng/nfl_id`, cấm `pd.read_csv()` toàn bộ file 2 GB, chuẩn hóa `play_direction == 'left'`, tiền tố `cb_` và `nfl_`), và quy trình Git 3 nhánh.
- **Phản biện chuyên gia & Lỗi cần sửa:**
  1. **Mâu thuẫn công nghệ lưu trữ (`.parquet` vs môi trường thực tế):** PDF mặc định lưu và đọc `.parquet`, nhưng kiểm tra thực tế trên Python `3.12.2` tại máy local cho thấy **`pyarrow=False`, `fastparquet=False`, `duckdb=False`, `polars=False`**. Nếu sinh viên chạy code mẫu PDF trên máy local sẽ lập tức báo lỗi `ImportError`. Data Contract v2 **bắt buộc** hỗ trợ Dual-Format (ưu tiên `.parquet` trên Kaggle Notebook hoặc khi cài đủ gói; fallback bắt buộc `.csv.gz` + `sqlite3` trên máy local).
  2. **Thiếu quy tắc đảo góc `o` và `dir` khi chuẩn hóa `play_direction == 'left'`:** PDF chỉ nói chung chung *"chuẩn hóa `play_direction == 'left'`"* mà không phân tách rõ:
     - Trên `game_tracking_2023/2024/2025.csv` (`12` cột, có cả `o` và `dir`): khi đảo chiều sân theo trục X ($x' = 120 - x$, $y' = 53.3 - y$ nếu xoay 180 độ hoặc đối xứng trục), **cả hai góc `o` (orientation) và `dir` (direction of motion)** đều phải được kiểm chứng quy ước `0°` (hướng Bắc hay hướng Đông theo chiều kim đồng hồ/ngược chiều kim đồng hồ) trước khi xoay $+180^\circ \pmod{360}$ `[CHƯA XÁC THỰC / CẦN KIỂM TRA TRÊN DATA THỰC]`.
     - Trên `combine_tracking.csv` (`14` cột): **KHÔNG có cột `o`**, chỉ có dữ liệu vị trí/tốc độ theo khung hình drill, nên tuyệt đối không được viết chung hàm biến đổi `o` cho cả hai nguồn.

### 2.5. Rà soát Trang 5: Chi tiết công việc TV1 (Combine) & TV2 (NFL) — Tâm điểm của 9 Bẫy Tom Bliss

Đây là trang chứa nhiều lỗi kỹ thuật nặng nhất khi đối chiếu với xác thực từ Host Tom Bliss:

| Thành viên | Hạng mục trong PDF Trang 5 | Lỗi / Bẫy Tom Bliss bị bỏ sót (Ngữ cảnh Turn 1 & Env) | Giải pháp sửa bắt buộc |
| :--- | :--- | :--- | :--- |
| **TV1** (`combine_tracking.csv`, `463.189` dòng / `6.310` attempts) | **Drill Segmentation & lọc dữ liệu** | **Bẫy 2 (`entity_type`):** Có `551` attempts `BALL` trên `54` WR/TE năm `2025` **vẫn mang `nfl_id` của cầu thủ** (`discussion/747108`). Nếu group-by theo `nfl_id` và `drill`, quỹ đạo quả bóng sẽ bị tính thành chuyển động của cầu thủ! | Bắt buộc lọc `entity_type == 'PLAYER'` cho toàn bộ feature động học cơ thể; tách riêng `entity_type == 'BALL'` sang bảng phụ trợ (chỉ dùng phân tích chuyên sâu 2025 nếu cần, không đưa vào feature LODO-CV chung 2023–2025). |
| **TV1** | **Chuẩn hóa góc & Hướng chạy** | **Bẫy 3 (Thiếu cột `o`):** `combine_tracking.csv` **KHÔNG có cột `o`**. Ngoài ra **Bẫy 8:** `PASS_RUSH_DRILL` và `PASS_RUSH_DROP` **không có nhãn trái/phải** (left/right side). | Không dùng góc thân `o` ở Combine; dùng vector vận tốc tức thời $(v_x, v_y)$ suy từ `(x, y)` để đo góc đổi hướng (COD). Với `PASS_RUSH_DRILL`/`DROP`, chuẩn hóa hướng bằng cách chiếu lên trục chính/chuẩn hóa đối xứng trái-phải (abs góc ngoặt hoặc PCA 2D theo từng attempt). |
| **TV1** | **Tính Burst / Turn / Tốc độ** | **Bẫy 4 (`dis` & `a`):** Cột `dis` trong `combine_tracking.csv` bị lệch tỷ lệ **`~1/3` quãng đường `(x, y)` thực tế** (`discussion/751545`, `764565`). Cột `a` là **độ lớn không âm (`a >= 0`)**, KHÔNG phải `ds/dt` có dấu (vì vậy không phân biệt được tăng tốc vs giảm tốc/phanh!) (`discussion/761103`, `750096`). | **Cấm tuyệt đối** dùng cột `dis` để tính quãng đường/vận tốc và không dùng `a` thô để đo phanh (deceleration). Tính lại vận tốc có hướng $(v_x, v_y)$, tốc độ $s = \sqrt{v_x^2 + v_y^2}$ và gia tốc dọc quỹ đạo $a_{\text{tangential}} = \frac{ds}{dt}$ trực tiếp từ `(x, y)` sau khi làm mượt. |
| **TV1** | **Công thức `jerk = Δa/Δt`** | **Bẫy 5 (Nhiễu 10 Hz):** Dữ liệu tracking 10 Hz có nhiễu vị trí `~15–23 cm`. Đạo hàm bậc cao `jerk = Δa/Δt` trên dữ liệu thô bị nhiễu khuếch đại nuốt chửng hoàn toàn tín hiệu thật! | **Xóa bỏ hoàn toàn** `jerk = Δa/Δt` khỏi pipeline chính. Thay bằng **trung bình trượt đối xứng (centered moving average 3–5 frames = 0.3–0.5s)** + **sai phân trung tâm (central difference)** trên `(x, y)` để trích xuất `p95` tốc độ đỉnh, gia tốc burst đầu pha, và tốc độ giảm tốc âm cực tiểu (braking). |
| **TV1** | **So sánh chéo năm `2023–2025`** | **Bẫy 8 (Quantization & Truncation):** Tọa độ Combine `2023–2024` bị lượng tử hóa ở mức **`1/60 yd`**, còn `2025` không bị. Nghiêm trọng hơn, drill của DB **`BACK_PEDAL_AND_TRANSITION_45_DEGREE_REACTION` năm `2024` bị cắt cụt ở trung vị `6.0 s` so với `11.6 s` năm `2023`**. Ngoài ra **40-yd dash không có timestamp xuất phát và không map khớp `forty`**. | Không dùng thời gian kết thúc tuyệt đối của drill DB 2024; nếu phân tích 40-yd dash tracking thì chỉ trích xuất peak speed `p95` và gia tốc pha giữa thay vì cố khớp tổng thời gian `forty` từ tracking; kiểm tra độ nhạy với lưới `1/60 yd` bằng làm mượt 3–5 frames. |
| **TV2** (`player_play` + `game_tracking` 2023–2025) | **DuckDB/Polars & SLA `< 2 phút`** | **Mâu thuẫn môi trường:** Local Python `3.12.2` **không có `duckdb`, `polars`, `pyarrow`, `fastparquet`**. Đồng thời PDF chưa nêu xử lý `1.750` dòng `player_play` không có tracking và `2.497` khóa tracking WR/TE/FB không có trong `player_play`. | Gắn nhãn SLA `< 2 phút` là `[CHƯA XÁC THỰC / CẦN KIỂM TRA TRÊN DATA THỰC]`. Viết ETL hỗ trợ 2 chế độ: `DuckDB/Polars` (trên Kaggle Notebook) và `pandas(chunksize=200_000) + sqlite3` (local). Quy định rõ `LEFT JOIN` từ `player_play` và log kiểm đếm 2 tập lệch. |
| **TV2** | **Target trên `player_play.csv` (DB & DL/EDGE)** | **Bẫy 6 & 7:** Trên DB, `separation_at_pass_forward` & `cushion` nằm ở nhóm Receiver Metrics (tỷ lệ non-null trên DB `[CHƯA XÁC THỰC]`). Trên DL/EDGE, `blitzing == True` bao gồm mọi pass rusher, phải kết hợp `pass_result != ""`, `player_get_off`, và **logic 3 trạng thái của `quick_pressure`/`time_to_pressure`** (`discussion/746678`, `750096`). | Kiểm tra tỷ lệ non-null thực tế ở Bước 0/M1; khóa logic lọc DL/EDGE 3 trạng thái (áp lực nhanh vs có áp lực không nhanh vs không tạo áp lực / bị cắt bóng nhanh) theo chuẩn Tom Bliss nếu chọn/dự phòng DL/EDGE. |

### 2.6. Rà soát Trang 6: Chi tiết TV3 & Lộ trình M1–M4

- **Nội dung PDF Trang 6:** TV3 làm Baseline Stopwatch + `master_table.parquet`, chạy `Ridge/Lasso, GAM, Random Forest/LightGBM + SHAP`, `LODO-CV + Bootstrap CI`, Case Study, `final_submission.ipynb` (5–7 biểu đồ); lộ trình 4 tuần (`M1–M4`).
- **Phản biện chuyên gia & Lỗi cần sửa:**
  1. **Chính sách cấm `pygam` / GAM hộp đen:** Do `pygam=False` tại local và việc giải thích cơ chế penalized IRLS / GCV smoothing của GAM vượt quá khung kiến thức trọng tâm năm 3–4 DS, ta **khóa cứng quyết định loại bỏ `pygam`/GAM** trên toàn bộ pipeline chính. Để mô hình hóa quan hệ phi tuyến mượt (nếu có, ví dụ ngưỡng tối ưu của gia tốc/COD), thay thế bằng **`SplineTransformer(degree=2, n_knots=3)` + `Ridge`** (hoặc `Ridge` kèm đặc trưng bậc 2 $x^2$) kết hợp cây nông kiểm soát phương sai (**`RandomForest`: `max_depth=3, min_samples_leaf=10`; `LightGBM`: `max_depth=3, num_leaves=7, min_child_samples=12`**) + `SHAP` dependence plot.
  2. **Thiếu kiểm soát Leakage & MNAR trong `master_table`:** Toàn bộ phép điền khuyết (`SimpleImputer`) và chuẩn hóa (`StandardScaler`) phải nằm trong `sklearn.pipeline.Pipeline` và chỉ `fit` trên tập Train của từng fold `LODO-CV`. Với opt-out Combine (bẫy 9 — cầu thủ top đầu hoặc chấn thương bỏ qua 40-yd/cone/shuttle không ngẫu nhiên — MNAR), TV3 bắt buộc tạo **cờ chỉ báo thiếu dữ liệu (`has_combine_tracking`, `missing_forty`, `is_udfa`)** và chạy bảng so sánh độ chệch giữa nhóm có tracking vs nhóm opt-out.
  3. **Chưa tách rạch ròi Deliverable Kaggle (`<= 2.000` từ, `< 10` biểu đồ) với Báo cáo Kỹ thuật trên lớp:** PDF chỉ ghi chung `final_submission.ipynb` 5–7 biểu đồ mà quên **2 cổng Pass/Fail** (cổng 1: chứng minh mối liên hệ Combine 10 Hz $\to$ NFL regular-season; cổng 2: Public Kaggle Notebook chạy sạch từ đầu đến cuối).

### 2.7. Rà soát Trang 7: RACI 8 hạng mục, 3 rủi ro & 6 tiêu chí nghiệm thu

- **Nội dung PDF Trang 7:** Bảng RACI 8 hạng mục; 3 rủi ro (*tràn RAM 975 MB*, *tín hiệu yếu tại M2*, *lệch cỡ mẫu 2023 vs 2025*); 6 tiêu chí nghiệm thu.
- **Phản biện chuyên gia & Lỗi cần sửa:**
  1. **Thiếu rủi ro #4 (Rò rỉ dữ liệu & Sai lệch vật lý 10 Hz):** Chưa có rủi ro về nhiễu `15–23 cm`, nhầm `BALL` thành `PLAYER`, hoặc `LODO-CV` bị rò rỉ thông qua scaler/imputer toàn cục hay target Tầng 3 chưa chuẩn hóa theo số mùa.
  2. **Thiếu rủi ro #5 (Đứt gãy môi trường local vs Kaggle):** Do thiếu `duckdb`/`polars`/`pyarrow`/`pygam` ở local, nhóm có thể mất nửa tuần chỉ để sửa lỗi môi trường nếu không có fallback `pandas+sqlite3` và `.csv.gz` ngay từ Bước 0.
  3. **6 tiêu chí nghiệm thu chưa gắn với thang điểm Kaggle (30/30/20/20) và kiểm định chéo nội bộ:** Cần bổ sung `unittest` cho Data Contract v2 và tiêu chí kiểm tra chéo (anti-leakage check so với random split).

---

## 3. Phân Tích Phản Biện 4 Scenarios (Trang 2), LODO-CV & Ngưỡng Pivot M2 Định Lượng

### 3.1. Phản biện 4 Scenarios (PDF Trang 2)

1. **Scenario 1 — *Ngọc Ẩn* (Hidden Gems):** Tìm những cầu thủ có `draft_overall_pick` muộn hoặc `is_udfa == 1` (và/hoặc `forty` trung bình) nhưng chỉ số Combine tracking 10 Hz (burst/COD/tốc độ hiệu dụng) cao và thành công ở NFL.
   - *Phản biện:* Rất phù hợp với **Football Score (30%)** và **Writeup (20%)** trong giới hạn `<= 2.000` từ. Tuy nhiên với $n \approx 106\text{–}113$, nhóm dễ bị thiên kiến xác nhận (*cherry-picking* 1–2 cầu thủ nổi tiếng). Cần quy định: Case Study "Ngọc Ẩn" chỉ được chọn **dựa trên thứ hạng phần dư Out-of-Fold (OOF residual)** từ LODO-CV (có thể dùng Empirical Shrinkage $\hat{\theta}_i$ để xếp hạng Case Study ổn định hơn cho nhóm ít route, trong khi **đánh giá định lượng LODO-CV bắt buộc dùng giá trị unshrunk**).
2. **Scenario 2 — *Workout Warrior* (Bẫy phòng gym):** Cầu thủ đạt `forty` rất nhanh hoặc thành tích gym tốt nhưng động học thực tế (hoặc giảm tốc/đổi hướng) kém và dưới kỳ vọng ở NFL.
   - *Phản biện:* Là cặp đối xứng hoàn hảo với *Ngọc Ẩn* để kể câu chuyện *"Beyond the Stopwatch"*, nhưng cần kiểm soát **MNAR opt-out**: nhiều cầu thủ top đầu bỏ tập một số bài hoặc chỉ chạy 40-yd ở Pro Day (không có tracking Combine), nên không được nhầm giữa "không có tracking" với "kém".
3. **Scenario 3 — *Cá nhân hóa Training Camp* (Kế hoạch tập luyện theo hồ sơ động học):**
   - *Phản biện:* Đây là phần **khuyến nghị nghiệp vụ (Actionable Football Insight)** giúp tối đa hóa Football Score (30%), ví dụ phân nhóm điểm yếu (tăng tốc 0–1s tốt nhưng hãm phanh/đổi hướng kém). Lưu ý tuyệt đối **không tuyên bố quan hệ nhân quả (causal claim)** từ dữ liệu quan sát cỡ mẫu nhỏ $n \approx 106$; phải diễn đạt chuẩn xác là *phân cụm/phân tích hồ sơ điểm mạnh-yếu tương quan với hiệu suất trên sân*.
4. **Scenario 4 — *Pivot tại M2* (Chuyển hướng khi tín hiệu yếu):**
   - *Phản biện:* Trong PDF trang 2, Scenario 4 chỉ dừng ở ý tưởng định tính (*"tín hiệu yếu thì đổi hướng"*). Nếu không chốt **ngưỡng số học cụ thể**, nhóm sẽ tranh cãi kéo dài ở Tuần 2 và trễ tiến độ Tuần 3–4.

### 3.2. Điểm yếu cấu trúc của `LODO-CV` trên dữ liệu BDB 2027

`LODO-CV` (Leave-One-Draft-Out Cross-Validation — chia `3` folds theo năm khóa Draft `2023`, `2024`, `2025`) là chiến lược **bắt buộc và đúng đắn** để chống rò rỉ theo thời gian/lớp tuyển quân, nhưng tồn tại **3 điểm yếu cấu trúc** nhóm phải xử lý tường minh:

1. **Cỡ mẫu mỗi fold rất nhỏ (`~30–40` cầu thủ/fold):** Trên tổng `n ~ 106` (WR) đến `113` (DB/DL), một chỉ số $R^2$ hay Spearman $\rho$ trên 1 fold 35 người có độ dao động ngẫu nhiên cực lớn (sai số chuẩn cao). Vì vậy **không thể kết luận chỉ từ $R^2$ trung bình 3 fold** mà phải gom toàn bộ dự đoán Out-of-Fold (`OOF predictions`, tổng $N \approx 80\text{–}106$ cầu thủ có đủ Combine+NFL) để tính **Paired Bootstrap 95% CI** ($B = 1.000\text{–}2.000$ lần lấy mẫu lại có hoàn lại trên cặp dự đoán `(y_true, y_pred_baseline, y_pred_tracking)`) và kiểm định **Wilcoxon signed-rank** / **Spearman $\rho$**.
2. **Lệch thời gian thi đấu (Tenure/Exposure Drift) giữa 3 folds:** Khóa `2023` đã đá tối đa **3 mùa** (`2023–2025`), khóa `2024` tối đa **2 mùa**, khóa `2025` chỉ **1 mùa**. Nếu Target không khóa riêng mùa tân binh hoặc không chuẩn hóa dạng tỷ lệ (`per-route`, `per-snap`, `per-pass-rush`), fold test `2025` sẽ có phân phối target lệch hoàn toàn so với tập train `2023+2024`.
3. **Drift kỹ thuật đo Combine giữa các fold:** Fold `2023` và `2024` bị lượng tử hóa `1/60 yd`, còn `2025` thì không; đặc biệt với DB, fold `2024` bị cắt cụt drill `BACK_PEDAL_AND_TRANSITION_45_DEGREE_REACTION` ở `6.0 s` vs `11.6 s` năm `2023`.

### 3.3. CHỐT Ngưỡng Pivot M2 Định Lượng (Quantitative M2 Pivot Gate)

Tại cuối **Milestone M2 (hết Tuần 2)**, TV3 và cả nhóm phải chấm **Cổng Quyết Định Pivot M2** gồm 2 tầng kiểm tra tuần tự trên Hướng Chính:

1. **Cổng A — Kiểm định Chất lượng Dữ liệu & Mẫu khả dụng (Data Validity Gate):**
   - Kích hoạt **PIVOT NGAY LẬP TỨC** nếu bất kỳ điều kiện nào sau đây xảy ra sau khi chạy ETL sạch (Data Contract v2):
     - Số cầu thủ hợp lệ đồng thời có **ít nhất 1 drill Combine `PLAYER` hợp lệ** VÀ đạt **ngưỡng snap/route tối thiểu ở mùa tân binh NFL** (Tầng 1) giảm xuống **`n < 60` cầu thủ** tổng cộng (hoặc **`< 15` cầu thủ trong bất kỳ fold LODO-CV nào**).
     - Tỷ lệ missing/null của biến Target Tầng 1 chính trên các pha bóng hợp lệ vượt quá **`40%`** (chỉ tính sau khi lọc đúng điều kiện vị trí), hoặc xuất hiện sai lệch drift liên năm giữa `2023/2024/2025` không thể chuẩn hóa được bằng tỷ lệ/ranking trong năm (ví dụ drill cốt lõi bị cắt cụt > `30%` thời lượng ở một năm mà không có drill thay thế).
2. **Cổng B — Kiểm định Tín hiệu Mô hình trên LODO-CV (Signal-Over-Baseline Gate):**
   - So sánh mô hình **Combine Kinematics + Stopwatch/Draft (`Model_Full`)** với **Baseline Stopwatch + Draft (`Model_Base`: `draft_overall_pick`, `is_udfa`, `forty`, các bài đo gym chuẩn)** trên toàn bộ tập dự đoán Out-of-Fold (OOF) của LODO-CV đối với Target Tầng 1 đã chuẩn hóa:
     - **Mức ĐẠT (GO — Tiếp tục Hướng Chính):** Với **chỉ số đánh giá chính đã khóa trước là `OOF Spearman ρ`**, bắt buộc đồng thời đạt **cả mức tăng dương lẫn độ ổn định**: `OOF Spearman ρ >= 0.25`, **$\Delta \rho = \rho(\text{Model\_Full}) - \rho(\text{Model\_Base}) > 0$** (vượt Baseline Stopwatch/Draft, kèm cải thiện `ΔRMSE`/`ΔMAE` dương tương ứng), **`CI_low > -0.02`** (cận dưới Paired Bootstrap 95% CI của $\Delta \rho$), **VÀ** xác suất Bootstrap **$P(\text{Model\_Full tốt hơn Model\_Base}) \ge 75\%$** (ngăn chặn hoàn toàn trường hợp một mô hình có $\Delta \rho < 0$ vô tình lọt qua cửa `GO`).
     - **Mức PIVOT (Chuyển sang Hướng Dự Phòng hoặc Đổi Target):** Kích hoạt Pivot nếu đồng thời xảy ra: (i) `OOF R² < 0.02` và `OOF Spearman ρ < 0.15` trên cả Target Tầng 1 lẫn Target phụ từ `game_tracking` (peak speed/burst trên sân NFL), **VÀ** (ii) $\Delta \text{Metric}$ so với `Model_Base` âm hoặc xác suất Bootstrap thắng Baseline `< 50%` trên tất cả các mô hình (`Ridge`, `Spline+Ridge`, `RandomForest`, `LightGBM`).
   - **Quy trình thực thi khi kích hoạt Pivot:**
     - *Bước Pivot 1 (Pivot Target nội vị trí — mất <= 1 ngày):* Trước khi bỏ vị trí chính, kiểm tra Target Tracking NFL (`game_tracking`: tốc độ đỉnh `p95` / khả năng tăng tốc thực chiến trên sân — vốn có độ tương đồng vật lý cao nhất với Combine 10 Hz, đảm bảo Pass/Fail Gate #1 Combine $\to$ NFL regular-season).
     - *Bước Pivot 2 (Pivot sang Hướng Dự Phòng — tối đa ngày thứ 2 của Tuần 3):* Chuyển toàn bộ Data Contract v2 sang **Hướng Dự Phòng đã khóa (DL/EDGE, `n ~ 113`)** bằng việc tái sử dụng toàn bộ module lọc `PLAYER`, làm mượt 3–5 frames và khung LODO-CV đã viết sẵn.

---

## 4. Đánh Giá Cân Bằng Khối Lượng (~33%/người) & Tái Thiết Kế RACI 8 Hạng Mục

### 4.1. Vạch trần sự mất cân bằng ẩn trong PDF gốc

Nếu giữ nguyên phân công của PDF Trang 1 & Trang 5–6, khối lượng thực tế sẽ bị lệch nghiêm trọng như sau:
- **TV2 (Bị quá tải ~50–55% công sức kỹ thuật):** Phải xử lý ~`2.12 GB` dữ liệu (`game_tracking_2023/2024/2025.csv` tổng ~22.65 triệu dòng, `player_play.csv` 64 cột không có `plays.csv`, `games.csv`, `player_career_successes.csv`), giải quyết vấn đề tràn RAM khi thiếu `duckdb`/`polars`/`pyarrow` tại local, kiểm chứng logic xoay góc `o`/`dir` và xử lý 2 tập khóa lệch (`2.497` & `1.750`).
- **TV1 (Chỉ ~20–25% nếu giữ theo PDF):** Chỉ đọc 1 file `79.91 MB` (`combine_tracking.csv`) và `combine_results.csv`.
- **TV3 (~25–30%):** Làm bảng `master_table`, chạy các mô hình scikit-learn/LightGBM và viết báo cáo.

### 4.2. Phương án Tái Cân Bằng Khối Lượng Chuẩn ~33%/người

Để mỗi thành viên thực sự đóng góp **~33% công sức trí tuệ, lập trình và kiểm định khoa học** (tương đồng với mô hình 3 thành viên đối xứng trong chuẩn capstone Y3–Y4 DS):

| Thành viên | Vai trò cốt lõi (Đã tái cân bằng) | Đầu việc san sẻ mới để đạt chuẩn ~33% | Tỷ trọng mới |
| :--- | :--- | :--- | :---: |
| **TV1** | **Combine Kinematics, MNAR Audit & Feature QA** | Ngoài `combine_tracking.csv` (tách `PLAYER` vs `BALL`, làm mượt 3–5 frames, kiểm tra quantization `1/60 yd`), **TV1 đảm nhận thêm**: (1) Quản lý bước tạo `target_players.csv` (`497/510` active, cờ `is_udfa`, thống kê MNAR opt-out từ `combine_results.csv` + `players.csv`); (2) Chạy EDA & đối chứng độ nhạy tham số cửa sổ trượt (3 vs 5 frames) & tính đối xứng drill; (3) Viết bộ `unittest` kiểm tra Data Contract v2 cho cả đầu ra TV1 và bảng merge cuối. | **~33%** |
| **TV2** | **NFL Streaming ETL, Tracking Physics & Target Engineering** | Giữ trọng tâm Streaming ETL (`game_tracking_2023/2024/2025.csv` + `player_play.csv` + `games.csv`) với bộ máy Dual-Format (`DuckDB/Polars` + fallback `pandas chunksize + sqlite3`), chuẩn hóa tọa độ/góc `o, dir`, và trích xuất Target Tầng 1 (chỉ mùa tân binh, per-snap/route/rush) + Tầng 3 (`player_career_successes.csv` chuẩn hóa tenure). **Chuyển bớt** phần phân tích MNAR `players.csv`, Case Study biểu đồ và bảng tổng hợp baseline EDA sang TV1 & TV3. | **~34%** |
| **TV3** | **Modeling, LODO-CV, Anti-Leakage Audit & Writeup Lead** | Ngoài Baseline (`draft_overall_pick`, `is_udfa`, `forty`, gym metrics), mô hình Y3–Y4 (`Ridge`, `Spline(deg=2, knots=3)+Ridge`, `RF: max_depth=3, min_samples_leaf=10`, `LightGBM: max_depth=3, num_leaves=7, min_child_samples=12` + `SHAP`), `LODO-CV + Paired Bootstrap CI + Wilcoxon`, **TV3 đảm nhận thêm**: (1) Thực hiện **Anti-Leakage Audit** (đối chiếu LODO-CV vs naive random split để chứng minh không rò rỉ); (2) Dẫn dắt M2 Pivot Gate, phân tích 4 Scenarios dựa trên OOF residuals; (3) Làm đầu mối cắt gọt bản nộp Kaggle `<= 2.000` từ, `< 10` biểu đồ & lắp ráp Public Kaggle Notebook Gate #2. | **~33%** |

### 4.3. Bảng RACI 8 Hạng Mục Đã Hiệu Chỉnh (R: Thực thi, A: Chịu trách nhiệm cuối, C: Tham vấn/Kiểm định chéo, I: Cập nhật)

| # | Hạng mục công việc | TV1 | TV2 | TV3 | Ghi chú kiểm định chéo |
| :---: | :--- | :---: | :---: | :---: | :--- |
| 1 | **Bước 0:** Audit 9 bẫy thực tế, khóa hướng, tạo `target_players.csv` & Dual-Format ETL test | **R** | **C** | **A** | TV1 chạy script kiểm schema/MNAR; TV3 phê duyệt M1 contract. |
| 2 | **Data Contract v2 & Git Architecture** (`unittest` schema & primary keys) | **R** | **C** | **A** | TV1 viết `unittest` khóa bảng; TV2/TV3 review PR trước khi merge `main`. |
| 3 | **Combine Kinematics Pipeline** (`PLAYER` vs `BALL`, 3–5 frame smoothing, quantization check) | **A/R** | **I** | **C** | TV3 kiểm tra phân phối feature theo từng năm `2023/2024/2025` (chống drift). |
| 4 | **NFL Streaming ETL & Layer-1/Layer-3 Targets** (`player_play` + `game_tracking` + `career`) | **C** | **A/R** | **C** | TV1 kiểm tra khóa join `2.497`/`1.750`; TV3 kiểm tra công thức chuẩn hóa mùa tân binh. |
| 5 | **Master Table, Baseline Stopwatch & Anti-Leakage Audit** (`is_udfa`, `ColumnTransformer` in-fold) | **C** | **C** | **A/R** | TV1 & TV2 ký kiểm định bảng `master_table` không còn giá trị trùng/leakage. |
| 6 | **Modeling Y3–Y4 DS (`Ridge/Spline/RF/LGBM + SHAP`) & LODO-CV + M2 Pivot Gate** | **I** | **C** | **A/R** | Cả 3 thành viên họp chốt tại Cổng M2 dựa trên bảng Bootstrap CI định lượng. |
| 7 | **4 Scenarios Case Studies & Data Visualization** (`< 10` biểu đồ chuẩn Kaggle) | **R** | **R** | **A** | TV1 vẽ biểu đồ Combine/MNAR; TV2 vẽ biểu đồ NFL Tracking; TV3 chuẩn hóa style & chọn `< 10` hình. |
| 8 | **Public Kaggle Notebook Gate #2 & Kaggle Writeup (`<= 2.000` words) + Báo cáo lớp** | **C** | **C** | **A/R** | Chạy Clean Top-to-Bottom trên Kaggle trước hạn `06/01/2027` ít nhất 3 ngày. |

---

## 5. So Sánh 4 Hướng Vị Trí (WR, DB, DL/EDGE, OL Dự Phòng) & Chốt Hướng Tối Ưu

### 5.1. Ma trận đánh giá đa tiêu chí (Thang điểm 1–5, 5 = Tốt nhất / Ít rủi ro nhất cho SV năm 3–4 DS)

| Tiêu chí đánh giá | Hướng A: **WR** (`n ~ 106`) | Hướng B: **DB** (`n ~ 113`) | Hướng C: **DL / EDGE** (`n ~ 113`) | Dự phòng PDF: **OL** (`n ~ 121`) |
| :--- | :---: | :---: | :---: | :---: |
| **1. Mức độ kháng 9 bẫy Tom Bliss (Đặc biệt bẫy drill & năm)** | **4.0 / 5** *(Cần tách `551` `BALL` năm 2025 & xử lý `2.497` khóa tracking WR/TE/FB thiếu `player_play`, không bị cắt cụt drill giữa các năm)* | **1.5 / 5** *(Bị bẫy chí mạng #8: drill `BACK_PEDAL_AND_TRANSITION_45_DEGREE_REACTION` năm 2024 bị cắt cụt ở `6.0s` vs `11.6s` năm 2023; phá vỡ LODO-CV)* | **3.0 / 5** *(Không bị cắt cụt 6s, nhưng bị bẫy #8 `PASS_RUSH_DRILL` / `DROP` thiếu nhãn trái/phải và bẫy #7 logic 3 trạng thái phức tạp)* | **3.5 / 5** *(Ít bẫy góc bóng, nhưng vẫn chịu chung bẫy `1/60 yd`, `dis`, `a >= 0`, không có `o` ở Combine)* |
| **2. Độ rõ ràng & tỷ lệ non-null của Target NFL Tầng 1 (`player_play`)** | **4.5 / 5** *(`separation_at_pass_forward`, `cushion` nằm đúng nhóm Receiver Metrics; chỉ cần lọc pha chạy route)* | **2.0 / 5** *(Bẫy #6: `separation_at_pass_forward` & `cushion` nằm ở Receiver Metrics; tỷ lệ non-null trên dòng DB `[CHƯA XÁC THỰC / CẦN KIỂM TRA TRÊN DATA THỰC]`, rủi ro null cao)* | **3.5 / 5** *(Có `player_get_off`, `quick_pressure`, `time_to_pressure`; nhưng phải lập trình chuẩn bẫy #7: `blitzing == True`, `pass_result != ""`, 3 trạng thái censoring)* | **2.0 / 5** *(Các cột chặn bóng/block thắng-thua trực tiếp trên `player_play.csv` thường ít trực quan hoặc phụ thuộc đồng đội `[CHƯA XÁC THỰC / CẦN KIỂM TRA TRÊN DATA THỰC]`)* |
| **3. Độ giàu tín hiệu Combine 10 Hz ("Beyond the Stopwatch")** | **5.0 / 5** *(Route running, burst xuất phát, giảm tốc phanh/đổi hướng COD gắn trực tiếp với việc tách hậu vệ tạo separation)* | **2.5 / 5** *(Mất tính đồng nhất của drill chủ lực `BACK_PEDAL...` vào năm 2024)* | **4.0 / 5** *(Get-off burst 0–1s & khả năng uốn cua pass-rush bend gắn trực tiếp với áp lực QB)* | **2.5 / 5** *(Chuyển động không gian hẹp `15–23 cm` nhiễu 10 Hz dễ làm mờ sự khác biệt tinh tế của OL khi lùi bước pass-set)* |
| **4. Sức thuyết phục Football Score (30%) & Data Viz (20%)** | **5.0 / 5** *(Câu chuyện "40-yd dash vs khả năng giảm tốc & cắt route tách người" cực kỳ dễ hiểu với cả giảng viên DS lẫn giám khảo NFL)* | **3.5 / 5** *(Tốt về lý thuyết, nhưng khó vẽ biểu đồ xuyên suốt 2023–2025 do dữ liệu drill 2024 bị gãy)* | **4.5 / 5** *(Câu chuyện "Get-off & Bend vượt trội 40-yd dash" rất hấp dẫn về mặt bóng bầu dục)* | **2.5 / 5** *(Khó tạo trực quan hóa bắt mắt và khó giải thích nguyên nhân thành công cá nhân tách rời khỏi cả hàng OL)* |
| **5. Rủi ro cỡ mẫu nhỏ (`n`) & MNAR Opt-out** | **3.5 / 5** *(`n ~ 106` nhỏ hơn DB/DL một chút; cần kiểm tra số WR opt-out Combine ở Bước 0)* | **4.0 / 5** *(`n ~ 113`)* | **4.0 / 5** *(`n ~ 113`)* | **4.5 / 5** *(`n ~ 121` — lớn nhất trong 4 nhóm)* |
| **6. Độ an toàn hoàn thành đúng hạn M1–M4 cho SV năm 3–4** | **4.5 / 5** *(Logic target sạch nhất, ít nguy cơ code sai điều kiện nghiệp vụ NFL nhất)* | **1.5 / 5** *(Rủi ro gãy ở M2 rất cao)* | **3.5 / 5** *(Khả thi nhưng đòi hỏi viết test rất kỹ cho logic 3 trạng thái áp lực)* | **3.0 / 5** *(Dễ chạy pipeline nhưng rất dễ bị điểm thấp ở Football Score vì target mờ nhạt)* |
| **TỔNG ĐIỂM (/30)** | **26.5 / 30 (Hạng 1)** | **15.0 / 30 (Hạng 4 — LOẠI)** | **22.5 / 30 (Hạng 2)** | **18.0 / 30 (Hạng 3)** |

### 5.2. Phán quyết CHỐT Hướng Đề Tài (Khóa xuyên suốt cho Wave 2, Wave 3A, Wave 3B & Wave 4)

- **CHỐT HƯỚNG CHÍNH (Primary Position):** **Hướng A — Wide Receiver (`WR`, `n ~ 106`)**
  - **Lý do khoa học & sư phạm:**
    1. Tránh được hoàn toàn **2 bẫy nặng nhất** trên dữ liệu thực tế: bẫy cắt cụt drill `6.0 s` của DB năm 2024 và bẫy logic 3 trạng thái `quick_pressure`/`time_to_pressure` + thiếu nhãn trái/phải của DL/EDGE.
    2. Target Tầng 1 (`separation_at_pass_forward`, `cushion`, tỷ lệ nhận bóng/route chạy) nằm **đúng nhóm Receiver Metrics** trên `player_play.csv`, có ý nghĩa vật lý-thể thao trực tiếp với bài toán đổi hướng (COD), giảm tốc trước khi cắt route và bứt tốc từ vạch xuất phát tại Combine.
    3. Với bẫy `551` attempts `BALL` trên `54` WR/TE năm `2025` và `2.497` khóa tracking WR/TE/FB thiếu `player_play`, đây là **bẫy kỹ thuật hoàn toàn sửa được bằng quy tắc Data Contract rõ ràng** (`entity_type == 'PLAYER'` + `LEFT JOIN` từ `player_play`), không làm hỏng bản chất khoa học của bài toán.
- **CHỐT HƯỚNG DỰ PHÒNG (Fallback Position):** **Hướng C — Defensive Line / EDGE (`DL/EDGE`, `n ~ 113`)** *(Lưu ý chỉnh sửa quan trọng so với PDF Trang 3: thay vì chọn OL làm dự phòng ngay lập tức khi Pivot, nhóm nên chọn **DL/EDGE** làm Dự Phòng #1 và chỉ xem xét OL `n ~ 121` làm phương án thứ cấp cuối cùng)*.
  - **Lý do:** Nếu WR kích hoạt Cổng Pivot tại M2 (do tỷ lệ opt-out MNAR trên WR quá cao hoặc tín hiệu separation yếu hơn ngưỡng), **DL/EDGE (`113` cầu thủ)** vẫn đảm bảo được Target Tầng 1 có ý nghĩa cá nhân rõ rệt (`player_get_off`, áp lực QB) và câu chuyện Football Domain sắc nét hơn hẳn **OL (`121` cầu thủ)**. Dù DL/EDGE đòi hỏi code cẩn thận bẫy #7 (`blitzing == True`, `pass_result != ""`, 3-state censoring) và đối xứng hóa `PASS_RUSH_DRILL`, điều này hoàn toàn nằm trong khả năng của nhóm khi đã có sẵn khung Data Contract v2 và kiến trúc LODO-CV từ 2 tuần đầu.
- **KHUYẾN NGHỊ LOẠI BỎ HƯỚNG B (`DB`):** Tuyệt đối không chọn DB làm hướng chính vì sự cố cắt cụt drill `BACK_PEDAL_AND_TRANSITION_45_DEGREE_REACTION` (`6.0 s` năm 2024 vs `11.6 s` năm 2023) cộng với rủi ro non-null của `separation_at_pass_forward`/`cushion` trên DB là quá rủi ro cho đồ án 4 tuần.

---

## 6. Data Contract v2 (Bản Khóa Giao Diện Bắt Buộc Cho TV1 – TV2 – TV3)

Toàn bộ các file hướng dẫn triển khai (`04_...md`), tinh chỉnh phương pháp (`03_...md`), kiểm định chéo (`02_...md`) và khung nộp Kaggle (`05_...md`) **bắt buộc tuân thủ nguyên văn** các quy ước khóa dưới đây:

### 6.1. Định dạng file & Chính sách Dual-Format (Khắc phục `pyarrow=False`, `duckdb=False`, `polars=False`)

| Bảng dữ liệu | Đường dẫn trên Kaggle / Khi có `pyarrow` | Đường dẫn Fallback Local (Python 3.12.2 không `pyarrow`) | Khóa chính (Primary Key) |
| :--- | :--- | :--- | :--- |
| Danh sách mẫu khóa | `data_processed/target_players.parquet` | `data_processed/target_players.csv.gz` | `nfl_id` (1 dòng / cầu thủ) |
| Đặc trưng Combine (TV1) | `data_processed/combine_features.parquet` | `data_processed/combine_features.csv.gz` | `nfl_id` (1 dòng / cầu thủ) |
| Bảng trung gian NFL (TV2) | `data_processed/nfl_performance.parquet` | `data_processed/nfl_performance.csv.gz` (kèm cache `data_processed/nfl_etl.sqlite` nếu dùng `sqlite3`) | `nfl_id` (1 dòng / cầu thủ) |
| Bảng tổng hợp Modeling (TV3) | `data_processed/master_table.parquet` | `data_processed/master_table.csv.gz` | `nfl_id` (1 dòng / cầu thủ) |

- **Quy ước I/O chuẩn:** Viết 1 hàm helper dùng chung `save_table(df, stem)` và `load_table(stem)` trong `src/io_utils.py`: tự động dùng `.parquet` nếu `importlib.util.find_spec("pyarrow")` hoặc `"fastparquet"` hợp lệ, ngược lại tự động đọc/ghi `.csv.gz` (cùng kiểu dữ liệu chuẩn hóa `dtype`). Cấm gọi `pd.read_csv()` không tham số `chunksize` với 3 file `game_tracking_2023/2024/2025.csv` (bắt buộc dùng `DuckDB`/`Polars` nếu có, hoặc `pandas.read_csv(..., chunksize=200_000)` + tổng hợp theo chunk / `sqlite3` trên local).
- **SLA ETL:** Ghi chú chính thức SLA `< 2 phút` của PDF Trang 5 là **`[CHƯA XÁC THỰC / CẦN KIỂM TRA TRÊN DATA THỰC]`** (chỉ kỳ vọng khi chạy bằng `DuckDB`/`Polars` trên Kaggle Notebook; bản fallback `pandas+sqlite3` trên Windows có thể chậm hơn).

### 6.2. Quy tắc Lọc, Làm sạch & Join Semantics (Phản ánh đủ 9 Bẫy Tom Bliss)

1. **Lọc Combine Tracking (`combine_tracking.csv` — `463.189` dòng / `6.310` attempts):**
   - **Bắt buộc lọc:** `entity_type == 'PLAYER'` trước mọi phép tính động học để loại `551` attempts `BALL` trên `54` WR/TE năm `2025`. Dữ liệu `BALL` nếu lưu phải tách sang file riêng `combine_ball_2025_aux` và **cấm gộp chung** với đặc trưng của cầu thủ khi chạy LODO-CV 2023–2025.
   - **Quy tắc vật lý 10 Hz & Tách Attempt bắt buộc:** **Cấm dùng** cột `dis` (lệch `~1/3`), **cấm dùng** `a` làm gia tốc có dấu (`a >= 0`), **cấm dùng** công thức `jerk = Δa/Δt` trên dữ liệu thô, **không giả định** tồn tại cột `o` trong `combine_tracking.csv`. Mọi phép làm mượt (**centered moving average 3–5 frames = `0.3–0.5s`**) và tính sai phân trung tâm (`np.gradient` trên `(x, y)` để suy ra tốc độ $s(t)$, gia tốc có dấu $a_{\text{tan}}(t)$, góc chuyển hướng $\Delta \theta(t)$) **BẮT BUỘC phải `groupby(['nfl_id', 'drill_name', 'attempt_id'])`** (hoặc tự động tách đoạn mỗi khi `frame_id` reset không đơn điệu xuyên suốt `6.310` attempts) nhằm đảm bảo các khung hình của nhiều lượt chạy khác nhau tuyệt đối không bị trộn lẫn vào nhau.
   - **Quy tắc chống Drift Combine:** Gắn cờ năm đo Combine; kiểm tra độ nhạy của lưới `1/60 yd` (`2023–2024`) vs `2025`; không lấy tổng thời gian 40-yd từ tracking để khớp `forty` (vì thiếu timestamp xuất phát và không khớp `forty`). Với DL/EDGE (dự phòng), chuẩn hóa đối xứng trái/phải cho `PASS_RUSH_DRILL` / `PASS_RUSH_DROP`.

2. **Lọc & Join NFL (`player_play.csv` `64` cột / `314.197` dòng + `games.csv` `1.002` trận + `game_tracking_2023/2024/2025.csv` `12` cột):**
   - **Lọc mùa giải:** Bắt buộc nối với `games.csv` qua `game_id` để giữ **`season_type == 'REG'`** (loại Preseason/Playoffs nếu có) và loại bỏ các pha bóng bị penalty hủy hiệu lực *(tên cột cờ penalty chính xác cần xác thực trên `player_play.csv` ở Bước 0: `[CHƯA XÁC THỰC / CẦN KIỂM TRA TRÊN DATA THỰC]`)*.
   - **Quy tắc Join giữa `player_play` và `game_tracking`:**
     - Tập gốc chuẩn tính hiệu suất thi đấu là **`player_play_filtered`** (đã lọc theo `target_players.csv`).
     - Thực hiện **`LEFT JOIN`** từ `player_play_filtered` sang bảng tổng hợp tracking theo khóa `(game_id, play_id, nfl_id)`.
     - **Ý nghĩa khoa học:**
       - `2.497` khóa `(game_id, play_id, nfl_id)` của WR/TE/FB có trong `game_tracking` nhưng **không có trong `player_play.csv`** sẽ tự động bị loại khỏi phép tính Target chính và được **đếm log kiểm toán riêng** (không tạo dòng rác hay thiếu nhãn play-level).
       - `1.750` dòng `player_play` **không có tracking** vẫn được giữ lại khi tính Target Tầng 1 từ `player_play`, và chỉ được gán giá trị missing (`NaN`) cho các chỉ số từ `game_tracking` (cùng cột cờ đếm tỷ lệ phủ tracking `nfl_tracking_coverage_rate`).
   - **Quy tắc góc `o`, `dir` và `< 22` cầu thủ:** Trên `game_tracking` (`12` cột, có `o` và `dir`), khi chuẩn hóa theo `play_direction == 'left'`, bắt buộc chạy kiểm định trực quan 1 pha bóng mẫu trước và sau khi đảo tọa độ + góc `o`, `dir` `[CHƯA XÁC THỰC / CẦN KIỂM TRA TRÊN DATA THỰC]`. Tuyệt đối **không tính** khoảng cách tới cầu thủ khác trên sân từ `game_tracking` vì `< 22` cầu thủ/pha.

3. **Định nghĩa rạch ròi Target Tầng 1 vs Tầng 3 (Chống lệch Exposure 2023 vs 2025):**
   - **Target Tầng 1 (Chính — `player_play.csv`):** Chỉ lọc **mùa tân binh (rookie season)** của mỗi cầu thủ và chuẩn hóa dạng **tỷ lệ trên cơ hội thi đấu**. Theo quy tắc **khóa trước từ Bước 0 (Day 1–2)** trước khi chạy mô hình trên WR: chọn **`avg_separation_at_pass_forward`** làm Target chính (và chỉ chuyển sang **`yards_per_route_run`** làm phương án thay thế nếu kiểm tra schema/non-null Ngày 1–2 phát hiện tỷ lệ thiếu quá cao), kèm ngưỡng tối thiểu cơ hội thi đấu để ổn định phương sai (ví dụ `>= 50` routes/snaps `[CHƯA XÁC THỰC]`). **Quy tắc chống sai lệch đánh giá:** Mọi đánh giá `LODO-CV` bắt buộc chấm trên giá trị **unshrunk** thực tế (có thể dùng `sample_weight = clip(sqrt(n_routes))` trong `.fit()` để giảm nhiễu cầu thủ ít route), còn Empirical Shrinkage $\hat{\theta}_i$ chỉ dùng cho xếp hạng Case Study (*Ngọc Ẩn* / *Workout Warrior*). Việc khóa **mùa tân binh** loại bỏ hoàn toàn sự bất công giữa khóa `2023` (3 mùa) và khóa `2025` (1 mùa).
   - **Target Tầng 1 (Phụ / Gate #1 Check — `game_tracking`):** Tốc độ đỉnh `p95` và burst gia tốc trên sân NFL mùa tân binh (chứng minh trực tiếp năng lực vận động 10 Hz chuyển hóa từ Combine sang NFL Regular Season).
   - **Target Tầng 3 (Thứ cấp — `player_career_successes.csv`):** Theo Host Tom Bliss (`discussion/752544`), dữ liệu này **chỉ tính Regular Season**. Do khóa `2023` có 3 mùa còn `2025` chỉ 1 mùa (và schema từng cột trên 510 dòng là tổng sự nghiệp hay theo mùa cần kiểm tra ở Bước 0 `[CHƯA XÁC THỰC / CẦN KIỂM TRA TRÊN DATA THỰC]`), **cấm dùng tổng tích lũy thô** làm target so sánh trực tiếp giữa 3 khóa nếu không chia cho số mùa thi đấu (`tenure_seasons`) hoặc dùng làm biến kiểm chứng phụ theo từng khóa riêng biệt.

4. **Cờ Nhân khẩu học, UDFA, MNAR Opt-out & Quy ước `LODO-CV`:**
   - **Cờ `497/510` active:** Gắn cột boolean `is_nfl_active` trên `target_players.csv`; ghi log rõ `13` cầu thủ không xuất hiện trên sân NFL thuộc diện nào (chấn thương, practice squad, cắt loại).
   - **Cờ `is_udfa`:** Tạo `is_udfa = draft_overall_pick.isna().astype(int)` ngay tại Bước 0. **Quy tắc Imputation bắt buộc:** Tuyệt đối **LOẠI TRỪ `draft_overall_pick` khỏi `SimpleImputer(strategy="median")`**. Thay vào đó, giá trị thiếu (UDFA) phải được điền bên trong fold Train theo công thức `max_pick_in_train + 5` (ví dụ `265`, hậu vòng 7 Draft) đi kèm với biến chỉ báo `is_udfa = 1` trong mô hình.
   - **Cờ MNAR Opt-out Combine:** Tạo bộ cờ `has_combine_tracking`, `has_forty`, `has_3cone`, `has_shuttle` (mỗi chỉ số `0/1`) để TV3 bắt buộc báo cáo bảng kiểm định thiên lệch chọn mẫu (MNAR audit: nhóm opt-out có `draft_overall_pick` tốt hơn hay kém hơn nhóm tham gia đủ).
   - **Quy ước `LODO-CV`:** Cột chia fold bắt buộc là `draft_year` (3 folds: `2023`, `2024`, `2025`), **chỉ số đánh giá chính khóa trước là `OOF Spearman ρ`** trên Target Tầng 1 **unshrunk** (tùy chọn `sample_weight = clip(sqrt(n_routes))` trong `.fit()`). Mọi bước `SimpleImputer` (cho các cột Combine/feature khác, trừ `draft_overall_pick`), `StandardScaler`, `SplineTransformer`, và lựa chọn siêu tham số/đặc trưng **phải nằm trọn trong `sklearn.pipeline.Pipeline`** và chỉ `.fit()` trên 2 năm Train của mỗi fold. Toàn bộ kết quả đánh giá phải báo cáo cả **trên từng fold (`2023`, `2024`, `2025`)** lẫn **trên toàn bộ OOF predictions** kèm **Paired Bootstrap 95% CI** so với Baseline Stopwatch.
