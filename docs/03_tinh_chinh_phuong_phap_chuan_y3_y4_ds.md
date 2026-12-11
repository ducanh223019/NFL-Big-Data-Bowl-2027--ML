# M2-A: Tinh chỉnh Phương pháp luận Chuẩn Sinh viên Năm 3–4 Ngành Khoa học Dữ liệu (Y3–Y4 DS Method Alignment)

**Tài liệu:** `03_tinh_chinh_phuong_phap_chuan_y3_y4_ds.md` (Milestone M2-A — Đáp ứng Yêu cầu R3)  
**Vai trò biên soạn:** Chuyên gia / Giảng viên hướng dẫn Machine Learning & Data Science  
**Nguồn đối chiếu đã xác thực (Strict Reference Scope):**
- `ORIGINAL_REQUEST.md` & `SPEC.md` (tóm tắt dataset BDB 2027 Turn 1, 9 bẫy kỹ thuật từ Host Tom Bliss, kế hoạch PDF 7 trang).
- **MEMANTO Persistent Memory:**
  - `d461a026-2a6b-474d-8092-6d043370dc7d` (`instruction`, confidence `1.00`, `2026-12-05`): Chuẩn phạm vi đồ án **Year-3 Data Science** (ML, `scikit-learn`/PyTorch DL, giải thích trực quan theo miền bài toán; loại trừ quy chuẩn ngân hàng doanh nghiệp và kinh tế lượng cao học).
  - `eb19ea2f-f9f2-4d09-8447-f381215bcbe9` (`fact`, confidence `1.00`, `2026-12-05`): Ghi nhận lịch sử môi trường Python `3.12.2` trên Windows (`numpy`, `pandas`, `scikit-learn`, `scipy`, `matplotlib`, `seaborn`).
  - `8f723691-64d9-4ecf-83ad-1207ebe8d770` (`instruction`, confidence `1.00`, `2026-12-05`): Quy tắc bàn giao ngữ cảnh có cấu trúc qua Context Pilot.
- **Kiểm tra môi trường Python `3.12.2` thực tế (`SPEC.md` §2.3, ngày `2026-12-11`):**
  - Đã cài (`True`): `numpy`, `pandas`, `scipy`, `sklearn`, `matplotlib`, `seaborn`, `sqlite3`, `lightgbm`, `xgboost`, `shap`, `statsmodels`, `torch`.
  - Chưa cài (`False`): **`pygam: False`**, **`duckdb: False`**, **`polars: False`**, **`pyarrow: False`**, **`fastparquet: False`**, `catboost: False`.
- **Chuẩn dự án Y3–Y4 DS trong workspace:**
  - `d:\Downloads\Machine Learning\credit_scoring_capstone_y3_ds\README.md`
  - `d:\Downloads\Machine Learning\credit_scoring_capstone_y3_ds\docs\01_deep_research_credit_scoring_ml_dl.md`
  - `d:\Downloads\Machine Learning\credit_scoring_capstone_y3_ds\docs\02_project_ideas_and_selection_y3.md`
  - `d:\Downloads\Machine Learning\credit_scoring_capstone_y3_ds\tests\test_repo_integrity.py`
  - `d:\Downloads\Machine Learning\credit_scoring_capstone_y3_ds\projects\project_2_temporal_leakage_seq_dl\src\models_tabular_vs_dl.py`
  - `d:\Downloads\Machine Learning\smr_rcp_bearing_fdd\docs\05_audit_verdict_c1_c7.md`

> **Nguyên tắc liêm chính dữ liệu (`benchmark` integrity mode):** Tài liệu này **không** tự bịa bất kỳ con số thực nghiệm nào trên bộ dữ liệu NFL BDB 2027 (do các file `.csv` thô và PDF 7 trang không nằm trong thư mục làm việc cục bộ). Mọi đặc tính thống kê chưa đo trên file thật được gắn nhãn `[CHƯA XÁC THỰC / CẦN KIỂM TRA TRÊN DATA THỰC]`.

---

## 1. Nguyên tắc Sư phạm & Scope Guard cho Sinh viên Năm 3–4 Ngành Data Science

### 1.1. Tại sao không dùng kỹ thuật hậu đại học / hộp đen trong đồ án BDB 2027?

Từ chuẩn tri thức trong **MEMANTO `d461a026-2a6b-474d-8092-6d043370dc7d`** và tài liệu tuyển chọn đề tài chuẩn Năm 3 (**`credit_scoring_capstone_y3_ds/docs/02_project_ideas_and_selection_y3.md`**), một đồ án xuất sắc ở bậc đại học Năm 3–4 **không** được đánh giá bằng độ "kêu" của tên thuật toán, mà bằng **3 năng lực cốt lõi**:
1. **Hiểu sâu bản chất toán học của mô hình mình chạy** (nắm rõ hàm mất mát, giả định phân phối, cơ chế regularization, ý nghĩa hệ số/độ quan trọng đặc trưng).
2. **Làm chủ hoàn toàn quy trình chống rò rỉ dữ liệu & thẩm định mô hình** (không fit scaler/imputer trên toàn tập, tách nhóm/thời gian nghiêm ngặt, đo được độ bất định của kết quả).
3. **Giải thích mạch lạc cho cả giảng viên ML và người làm chuyên môn miền ứng dụng** (Football Score 30% + Data Science Score 30% + Writeup 20% + Data Viz 20% theo `ORIGINAL_REQUEST.md`).

Cũng giống như lý do `credit_scoring_capstone_y3_ds/docs/02_project_ideas_and_selection_y3.md` loại bỏ các hướng vượt tầm như *Contextual Bandits (P4)*, *Survival Analysis / DeepSurv (P5)* hay *Macroeconomic Stress Testing (P6)*, và thiết kế cơ chế kiểm thử tự động **`BANNED_OVER_SCOPE_TERMS`** trong **`credit_scoring_capstone_y3_ds/tests/test_repo_integrity.py`**, việc đưa các kỹ thuật cao học/hộp đen như `Hierarchical Bayesian MCMC`, `TabPFN v2`, `FPCA/MiniRocket`, `Savitzky-Golay/Butterworth`, `pygam` (unconstrained GAM) hay `Block-Permutation + Benjamini-Hochberg FDR` vào bài toán NFL BDB 2027 gây ra 4 rủi ro chí mạng:

- **Rủi ro 1 — Lạc mất kiểm soát phương sai trên cỡ mẫu nhỏ ($n \approx 106\text{–}113$):** Theo `ORIGINAL_REQUEST.md`, quy mô từng nhóm vị trí rất nhỏ (`~106 WR`, `~113 DB`, `~113 DL/EDGE`, `~121 OL`). Trên dữ liệu bảng cỡ nhỏ và nhiều nhiễu, nghiên cứu của Grinsztajn et al. (2022) — được trích dẫn trong `credit_scoring_capstone_y3_ds/docs/01_deep_research_credit_scoring_ml_dl.md` — cho thấy mô hình bảng đơn giản có kiểm soát độ phức tạp (`Ridge`/Linear và Tree-based giới hạn độ sâu) thường ổn định và dễ giải thích hơn nhiều so với kiến trúc phức tạp/deep transformer.
- **Rủi ro 2 — Khuếch đại nhiễu vị trí 10 Hz (`15–23 cm`) và sai số lượng tử hóa (`1/60 yd`):** Dữ liệu `combine_tracking.csv` ghi ở tần số `10 Hz` ($\Delta t = 0.1\text{ s}$) với nhiễu vị trí `~15–23 cm` và sai khác lượng tử hóa `1/60 yd` ở năm `2023–2024` so với `2025` (`ORIGINAL_REQUEST.md`). Dùng bộ lọc bậc cao (`Savitzky-Golay`), biến đổi phổ/tích chập ngẫu nhiên (`MiniRocket`), hay đạo hàm bậc cao (`jerk = Δa / Δt`) mà không hiểu đáp ứng tần số sẽ biến nhiễu đo lường thành "tín hiệu giả".
- **Rủi ro 3 — Gãy môi trường thực thi (`pygam=False`):** Kiểm tra trực tiếp trên Python `3.12.2` (`SPEC.md` §2.3) xác nhận **`pygam` không được cài đặt** (`pygam: False`). Hơn nữa, lý thuyết Penalized IRLS và Generalized Cross-Validation (GCV) của GAM không ràng buộc nằm ngoài phạm vi kiểm soát trực giác của sinh viên Y3–Y4 khi tinh chỉnh `lam` trên $n \approx 100$.
- **Rủi ro 4 — Mất điểm vấn đáp trước hội đồng:** Khi giảng viên hỏi *"Tại sao chọn bậc đa thức / tần số cắt này?", "Mạng prior của TabPFN v2 học từ đâu?", "Hàm posterior hội tụ $\hat{R}$ bằng bao nhiêu?"*, sinh viên không tự mình chứng minh được sẽ bị đánh giá là "chạy thư viện mù (black-box library calling)".

### 1.2. Nguyên tắc Scope Guard áp dụng cho toàn bộ dự án BDB 2027

Tương tự mẫu `test_year_3_scope_guard_no_banned_terms` trong `credit_scoring_capstone_y3_ds/tests/test_repo_integrity.py`, toàn bộ pipeline chính (cả code lẫn báo cáo chính) tuân thủ **Scope Guard** sau:
1. **Cấm đưa vào pipeline chính:** `Hierarchical Bayesian Partial Pooling` (MCMC/PyMC/Stan), `TabPFN v2`, `pygam` / Unconstrained `GAM`, `FPCA` / `MiniRocket`, `Savitzky-Golay` / `Butterworth`, `Block-Permutation + Benjamini-Hochberg FDR`, cũng như công thức sai khoa học trong PDF trang 5 (`jerk = Δa/Δt` thô và sử dụng cột `dis` bị lệch tỷ lệ `~1/3` quãng đường `(x, y)`).
2. **Không giảm chuẩn khoa học khi đơn giản hóa:** Tinh chỉnh về chuẩn Y3–Y4 DS **không phải** là bỏ qua kiểm định thống kê hay bỏ kiểm soát nhiễu. Mọi cơ chế toán học (thu nhỏ phương sai với mẫu ít, mô hình hóa phi tuyến, khử nhiễu 10 Hz, ước lượng bất định và kiểm soát rò rỉ dữ liệu) đều được giữ nguyên bằng **công cụ chuẩn Y3–Y4 DS tương đương về bản chất khoa học**.
3. **Bắt buộc đối chứng với Baseline và kiểm soát rò rỉ (`Split-Before-Scaling`):** Học theo `credit_scoring_capstone_y3_ds/projects/project_2_temporal_leakage_seq_dl/src/models_tabular_vs_dl.py` (`_build_preprocessor` + `Pipeline`) và tiêu chí `C3` trong `smr_rcp_bearing_fdd/docs/05_audit_verdict_c1_c7.md`: mọi biến đổi dữ liệu (`SimpleImputer`, `StandardScaler`, `OneHotEncoder`, `SplineTransformer`) bắt buộc nằm bên trong `sklearn.pipeline.Pipeline` và chỉ `fit` trên tập Train của từng fold `LODO-CV`.

---

## 2. Bảng ánh xạ 1-1 toàn diện: Kỹ thuật vượt tầm / Công thức lỗi $\to$ Chuẩn Y3–Y4 DS

Bảng dưới đây khóa ánh xạ 1-1 cho **tất cả 6 nhóm kỹ thuật vượt tầm và công thức lỗi** xuất hiện trong kế hoạch PDF 7 trang và bối cảnh đề bài BDB 2027 (`ORIGINAL_REQUEST.md`, `SPEC.md`).

| # | Kỹ thuật gốc / Vấn đề | Lý do vượt tầm Y3–Y4 hoặc sai khoa học | Phương pháp thay thế chuẩn Y3–Y4 DS | Cơ chế kiểm chứng khoa học tương đương | Câu trả lời mẫu ngắn gọn khi giảng viên vấn đáp |
| :-: | :--- | :--- | :--- | :--- | :--- |
| **1** | **Hierarchical Bayesian Partial Pooling** *(MCMC / PyMC / Stan đa tầng)* | Đòi hỏi chọn *hyperprior* đa tầng, giải tích chuỗi Markov (MCMC, $\hat{R}$, ESS, divergent transitions) vượt giáo trình Y3–Y4 DS; dễ không hội tụ khi $n \approx 106\text{–}113$ và chỉ có 3 khóa draft (`2023–2025`). | **`Ridge` / `ElasticNet` ($L_2$ shrinkage)** cho mô hình dự báo, kết hợp **Công thức Empirical Shrinkage trực quan** cho biến hiệu suất có số snap/attempt ít: $\hat{\theta}_i = w_i \bar{y}_i + (1 - w_i)\mu_0$ với $w_i = \frac{n_i}{n_i + k}$. | Về mặt toán học, hồi quy `Ridge` tương đương nghiệm MAP với prior chuẩn $\beta \sim \mathcal{N}(0, \tau^2 I)$; công thức Empirical Shrinkage kéo trực tiếp giá trị cầu thủ ít snap ($n_i$ nhỏ) về trung bình nhóm vị trí/khóa $\mu_0$, triệt tiêu nhiễu mẫu nhỏ y hệt *partial pooling*. | *"Thay vì MCMC nhiều tầng khó kiểm chứng hội tụ trên $n \approx 110$, em dùng `Ridge` (tương đương nghiệm MAP với prior Gauss) và công thức co rút thực nghiệm $w_i \bar{y}_i + (1-w_i)\mu_0$ để kéo các cầu thủ ít snap về trung bình vị trí, vừa đúng toán học vừa giải thích trực quan."* |
| **2** | **TabPFN v2** *(Prior-Data Fitted Transformer)* | Là mô hình foundation Transformer tiền huấn luyện trên dữ liệu tổng hợp ngoài phạm vi Y3–Y4; không cài sẵn, hoạt động như hộp đen khó truy vết cơ chế tách nhánh trên từng đặc trưng bóng bầu dục. | **`Ridge` / `Lasso` + `RandomForest` + `LightGBM` giới hạn độ sâu** (`max_depth=3..4`, `min_child_samples=10..15` cho $n \approx 100$) / `HistGradientBoosting`; giải thích bằng **`SHAP`** (`LinearExplainer` / `TreeExplainer`) & **`permutation_importance`**. | So sánh trực tiếp mô hình tuyến tính điều chuẩn (`Ridge`/`Lasso`) với mô hình cây nông kiểm soát `min_child_samples` để tránh học thuộc nhiễu trên $n \approx 100$; `SHAP` + `permutation_importance` trên OOF định lượng minh bạch đóng góp từng đặc trưng. | *"TabPFN v2 là mô hình Transformer hộp đen khó giải thích cơ chế quyết định cho HLV và giảng viên. Trên cỡ mẫu $n \approx 100$, em dùng `Ridge`/`Lasso` làm chuẩn tuyến tính và `LightGBM` nông (`max_depth=3..4`, `min_child_samples=10..15`) kết hợp `SHAP` để vừa kiểm soát overfit vừa giải thích rõ từng biến."* |
| **3** | **Unconstrained GAM / `pygam`** *(PDF trang 6 & `pygam=False`)* | `pygam` **không có** trong môi trường (`pygam=False` theo `SPEC.md` §2.3); tối ưu spline tự do bằng Penalized IRLS + GCV dễ tạo đường cong uốn lượn giả (overfit) trên $n \approx 100$ và khó biện luận độ mượt $\lambda$. | **Cấm `pygam` / GAM hộp đen.** Dùng **`Ridge` kết hợp biến bậc 2 ($x^2$) hoặc `sklearn.preprocessing.SplineTransformer(degree=2, n_knots=3)`** + **biểu đồ `SHAP dependence` / `Partial Dependence` của `LightGBM` nông**. | `SplineTransformer(degree=2, n_knots=3)` tạo ít nút cố định, kết hợp $L_2$ của `Ridge` để giữ đường cong trơn có kiểm soát (không dao động cực đoan ở biên), đồng thời đối chiếu nhất quán với `SHAP dependence` của cây nông. | *"Thư viện `pygam` không cài đặt sẵn và GAM tự do dễ uốn cong quá mức khi $n \approx 100$. Em thay bằng `SplineTransformer(degree=2, n_knots=3)` đưa vào `Ridge` để bắt quan hệ phi tuyến có kiểm soát bậc tự do, đối chiếu chéo bằng `SHAP dependence` của `LightGBM` nông."* |
| **4** | **FPCA / MiniRocket** *(Functional PCA & Random Convolutional Kernels)* | FPCA yêu cầu phân tích hàm riêng (*eigenfunctions*) trên không gian Hilbert; MiniRocket sinh hàng nghìn đặc trưng tích chập ngẫu nhiên hoàn toàn mất ý nghĩa vật lý thể thao trên $n \approx 100$. | **Đặc trưng động học phân pha trực quan (Phase-Segmented Kinematic Summaries):** tách pha xuất phát/tăng tốc (`0–1s`), tốc độ đỉnh `p95` tính từ sai phân trung tâm `(x, y)`, tỷ số giảm tốc / chuyển hướng (**COD**) theo ngưỡng tốc độ-gia tốc minh bạch. | Chuyển chuỗi thời gian biến thiên độ dài (ví dụ drill DB `2024` bị cắt cụt ở trung vị `6.0s` vs `11.6s` năm `2023`) về vector đặc trưng vật lý cùng đơn vị (`yd/s`, `yd/s^2`, `s`), giữ nguyên thông tin động học mà vẫn đọc hiểu được từng biến. | *"FPCA và MiniRocket biến quỹ đạo thành hàng loạt thành phần trừu tượng không gắn được với bài tập Combine. Em chia pha chạy (`0–1s` burst, tốc độ đỉnh `p95`, pha giảm tốc/chuyển hướng) giúp giữ nguyên ý nghĩa vật lý và chống lỗi khi drill năm 2024 bị cắt ngắn."* |
| **5** | **Savitzky-Golay / Butterworth Filters** & **công thức lỗi PDF p.5 (`jerk = Δa/Δt`, dùng `dis`)** | **Hai lỗi khoa học trong PDF p.5:** (1) `dis` bị lệch tỷ lệ `~1/3` quãng đường `(x, y)` (`discussion/751545`, `764565`); (2) `a` không âm (`>= 0`, `discussion/761103`) nên `jerk = Δa/Δt` thô bị nhiễu 10 Hz (`15–23 cm`) nuốt chửng. Còn Savitzky-Golay/Butterworth đòi hỏi lý thuyết đáp ứng tần số (*cut-off frequency, filter order, zero-phase distortion*). | **Trung bình trượt có tâm (Centered Moving Average 3–5 frame = `0.3–0.5s` ở 10 Hz) trên `(x, y)` + Sai phân trung tâm `(x, y)`** tính vận tốc $\vec{v}$ và gia tốc có hướng/độ lớn; **bỏ `jerk` thô & `dis`**, thay bằng **`Peak Acceleration p95`**, **`Time-to-Peak Speed`**, hoặc độ dốc gia tốc đã làm mượt. | Ở tần số `10 Hz`, nhiễu vị trí `15–23 cm` tạo sai số vận tốc thô tới `~1.5–2.3 m/s` nếu lấy sai phân tiến 1 bước. Trung bình trượt có tâm 3–5 frame không gây trễ pha (*zero phase shift*) và triệt nhiễu tần số cao; sai phân trung tâm bậc 2 chính xác $\mathcal{O}(\Delta t^2)$ hơn sai phân tiến $\mathcal{O}(\Delta t)$. | *"Cột `dis` bị lệch ~1/3 quãng đường thật và `a >= 0` khiến `jerk = Δa/Δt` bị nhiễu `15–23 cm` ở 10 Hz làm hỏng hoàn toàn. Em tính vận tốc/gia tốc trực tiếp từ `(x, y)` sau khi làm mượt bằng trung bình trượt có tâm 3–5 frame và sai phân trung tâm — không gây lệch pha và triệt nhiễu hiệu quả mà không cần thiết kế bộ lọc số phức tạp."* |
| **6** | **Block-Permutation + Benjamini-Hochberg FDR** | *Block-Permutation* dễ bị cài đặt sai cấu trúc phụ thuộc theo khóa draft; *Benjamini-Hochberg FDR* nhằm sàng lọc hàng trăm/nghìn giả thuyết đồng thời — dễ tạo tâm lý "quét nhiều biến rồi lọc p-value" (*data dredging*) trên $n \approx 106\text{–}113$. | **`LODO-CV` (Leave-One-Draft-Out CV, 3 folds `2023/2024/2025`) + Paired Bootstrap 95% CI (`B=1000..2000`) + kiểm định `Wilcoxon signed-rank` / `Spearman` trên OOF predictions** + **chốt trước 1 metric chính** & báo cáo đầy đủ mọi biến thể để chống p-hacking. | `LODO-CV` mô phỏng đúng bài toán thực tế: dự báo cho **khóa tân binh năm mới** (tương tự *Strict OOT Split* trong `credit_scoring_capstone_y3_ds`). Paired Bootstrap CI trên dự báo OOF giữ nguyên cặp quan sát giữa Baseline và Model mới, kiểm định giả thuyết mà không cần giả định phân phối chuẩn. | *"Với $n \approx 110$ và 3 khóa draft, việc chạy hàng trăm phép thử rồi sửa bằng FDR rất dễ dẫn tới p-hacking. Em chốt trước 1 metric chính trước khi chạy, đánh giá trên `LODO-CV` (tách biệt theo năm draft), dùng `Paired Bootstrap 95% CI (B=1000–2000)` và `Wilcoxon/Spearman` trên OOF kèm báo cáo đầy đủ cả các biến thể thất bại."* |

---

### 2.1. Chi tiết kỹ thuật & công thức chuẩn Y3–Y4 DS cho từng nhóm thay thế

#### Nhóm 1: Từ *Hierarchical Bayesian Partial Pooling* $\to$ `Ridge` / `ElasticNet` & Empirical Shrinkage

- **Bối cảnh bài toán BDB 2027:** Khi đánh giá hiệu suất NFL (Layer-1 từ `player_play.csv` hoặc Layer-3 từ `player_career_successes.csv`), nhiều tân binh có số snap/route/rush rất thấp (ví dụ nhóm tân binh dự bị hoặc khóa `2025` mới chơi 1 mùa so với khóa `2023` đã chơi 3 mùa). Nếu lấy tỷ lệ thô $\bar{y}_i = \frac{\text{successes}_i}{n_i}$, một cầu thủ chỉ chạy `5` route mà thành công `3` lần sẽ có tỷ lệ `0.60`, thổi phồng phương sai nhãn mục tiêu.
- **Công thức Empirical Shrinkage chuẩn Y3–Y4 DS:**
  $$\hat{\theta}_i = w_i \cdot \bar{y}_i + (1 - w_i) \cdot \mu_0, \qquad w_i = \frac{n_i}{n_i + k}$$
  Trong đó:
  - $\bar{y}_i$: tỷ lệ hiệu suất quan sát của cầu thủ $i$ (trên tập train hoặc chỉ dùng để hiểu độ tin cậy của biến mục tiêu/làm trọng số mẫu `sample_weight`).
  - $n_i$: số lần tiếp xúc/cơ hội (*exposure*: số snap, số route, hoặc số pass-rush snaps).
  - $\mu_0$: trung bình chung của nhóm vị trí/khóa draft **tính hoàn toàn trên tập Train** trong từng fold `LODO-CV` (tuyệt đối không tính trên toàn bộ `master_table` để tránh target leakage).
  - $k > 0$: hằng số làm mượt (*prior pseudo-count*, ví dụ chọn theo trung vị hoặc phân vị 25 của $n_i$ trên tập Train).
- **Cách xử lý khi làm Target (Layer-1 / Layer-3):** Để đảm bảo không rò rỉ nhãn và đánh giá trung thực trên toàn bộ quy trình thẩm định:
  1. **`LODO-CV` đánh giá nghiêm ngặt trên nhãn mục tiêu gốc chưa co rút (*unshrunk* Layer-1 per-route rate)** — chẳng hạn `avg_separation_at_pass_forward` (hoặc phương án dự phòng schema Ngày 1–2 là `yards_per_route_run`) trên nhóm tân binh đạt ngưỡng *exposure* tối thiểu đã chốt trước, và có thể truyền thêm **`sample_weight = clip(sqrt(n_routes))`** vào `.fit(X, y, sample_weight=...)` của `Ridge` / `LightGBM` để cầu thủ chạy nhiều route có trọng số tin cậy cao hơn mà không làm biến dạng thang đo mục tiêu.
  2. **Empirical Shrinkage $\hat{\theta}_i = w_i \bar{y}_i + (1-w_i)\mu_0$** (với $\mu_0$ tính hoàn toàn trên các khóa Train) được dành riêng cho **bảng xếp hạng Case Study** trong tài liệu nộp/báo cáo (`05_...md`, ví dụ nhận diện *Ngọc Ẩn* hay *Workout Warrior*), giúp xếp hạng cầu thủ công bằng khi số route chênh lệch.
- **Mối liên hệ với `Ridge` ($L_2$):** Hàm mục tiêu $\min_\beta \|y - X\beta\|_2^2 + \alpha \|\beta\|_2^2$ tự động co hệ số các đặc trưng tương quan về gần 0, giúp mô hình ổn định trên $n \approx 106\text{–}113$.

#### Nhóm 2: Từ *TabPFN v2* $\to$ `Ridge` / `Lasso` + `RandomForest` + Depth-Capped `LightGBM` + `SHAP`

- **Vì sao chọn đúng bộ 3–4 họ mô hình này:** Tham chiếu `credit_scoring_capstone_y3_ds/projects/project_2_temporal_leakage_seq_dl/src/models_tabular_vs_dl.py`, nhóm nên đối chiếu công bằng giữa họ tuyến tính và họ cây quyết định:
  1. **Baseline tuyến tính chuẩn:** `Ridge` (đầu bảng khi $n \approx 100$, giữ mọi đặc trưng sau co rút $L_2$) và `Lasso` (kiểm tra chọn lọc đặc trưng thưa).
  2. **Họ cây song song (`Bagging`):** `RandomForestRegressor` với `max_depth=3..4`, `min_samples_leaf=8..12`, `n_estimators=200`, `random_state=42`.
  3. **Họ tăng cường độ dốc (`Boosting`):** `LightGBM` (`LGBMRegressor`, đã xác nhận `lightgbm=True`) hoặc `HistGradientBoostingRegressor` với ràng buộc chống overfit nghiêm ngặt cho $n \approx 100$:
     - `max_depth=3` (tối đa `4`), `num_leaves=7..15`
     - `min_child_samples=10..15` (cực kỳ quan trọng: tránh lá cây chỉ có 1–3 cầu thủ)
     - `learning_rate=0.03..0.05`, `n_estimators=80..150`
     - `subsample=0.8`, `colsample_bytree=0.8`, `reg_alpha`/`reg_lambda` > 0.
- **Giải thích mô hình:**
  - `LinearExplainer` / chuẩn hóa hệ số $\beta$ (vì đã qua `StandardScaler` trong `Pipeline`) cho `Ridge`/`Lasso`.
  - `shap.TreeExplainer` cho `LightGBM`/`RandomForest` (`shap=True` trong Python `3.12.2`).
  - `sklearn.inspection.permutation_importance` trên tập OOF (`LODO-CV`) — đúng chuẩn đã cài đặt tại `compute_oot_permutation_importance` trong `models_tabular_vs_dl.py`.

#### Nhóm 3: Từ *Unconstrained GAM / `pygam`* $\to$ `SplineTransformer(degree=2, n_knots=3)` + `Ridge` & `SHAP` Dependence

- **Khóa chính sách (`SPEC.md` §2.3 & §4):** `pygam` **bị cấm hoàn toàn** trong pipeline chính (`pygam: False` trong môi trường thực tế).
- **Giải pháp thay thế chuẩn Y3–Y4 DS:**
  - Để kiểm tra hiệu ứng phi tuyến mượt (ví dụ hiệu ứng chữ U ngược hoặc ngưỡng bão hòa của tốc độ đỉnh hay gia tốc xuất phát):
    1. **Nhánh 1 (Tuyến tính mở rộng có kiểm soát):** Dùng `sklearn.preprocessing.SplineTransformer(degree=2, n_knots=3, include_bias=False)` (hoặc chỉ thêm số hạng bậc 2 $x^2$ cho 2–3 biến động học chủ lực đã chọn trước) đặt trong `ColumnTransformer`, rồi đưa vào `Ridge(alpha=...)`. Với `degree=2, n_knots=3`, mỗi biến chỉ sinh thêm vài cột cơ sở trơn bậc 2 nên không làm nổ chiều dữ liệu khi $n \approx 100$.
    2. **Nhánh 2 (Đối chiếu phi tham số):** Dùng `LightGBM` nông (`max_depth=3`, `min_child_samples=10..15`) và vẽ **`SHAP dependence plot`** hoặc **`PartialDependenceDisplay`** để quan sát trực quan hình dạng phi tuyến (ví dụ ngưỡng tốc độ tối thiểu để tách hậu vệ).
  - **Tiêu chí chấp nhận mô hình phi tuyến:** Chỉ giữ `SplineTransformer + Ridge` hoặc `LightGBM` làm mô hình khuyến nghị nếu thắng `Ridge` tuyến tính thuần túy một cách ổn định trên `LODO-CV` và khoảng tin cậy Bootstrap; nếu không thắng rõ ràng, **ưu tiên chọn `Ridge` tuyến tính theo nguyên tắc tiết kiệm (*Occam's razor*)**.

#### Nhóm 4 & Nhóm 5: Từ *FPCA / MiniRocket / Savitzky-Golay / Butterworth / `jerk` & `dis`* $\to$ Làm mượt Trung bình trượt có tâm + Sai phân trung tâm `(x, y)` + Đặc trưng phân pha

Đây là phần trực tiếp hóa giải **Bẫy #2, #3, #4, #5 và #8** trong `ORIGINAL_REQUEST.md`:
1. **Lọc đúng thực thể (`PLAYER` vs `BALL`):** Trong `combine_tracking.csv` (`463,189` dòng / `6,310` attempts), bắt buộc lọc `entity_type == 'PLAYER'` trước mọi phép tính động học (vì có `551` attempts `BALL` trên `54` WR/TE năm `2025` vẫn mang `nfl_id` cầu thủ — `discussion/747108`).
2. **Không dùng `dis` và `jerk = Δa/Δt` thô:**
   - Cột `dis` trong `combine_tracking.csv` bị lệch tỷ lệ `~1/3` so với quãng đường tính từ `(x, y)` (`discussion/751545`, `764565`).
   - Cột `a` là độ lớn không âm (`a >= 0`, `discussion/761103`, `750096`), không phải $ds/dt$ có dấu, nên $\Delta a / \Delta t$ không phản ánh đúng độ giật có hướng và bị nhiễu `15–23 cm` ở `10 Hz` phá hủy hoàn toàn.
3. **Làm mượt chuỗi `(x, y)` bằng Trung bình trượt có tâm (Centered Moving Average):**
   - Với tần số lấy mẫu `10 Hz` ($\Delta t = 0.1\text{ s}$), dùng cửa sổ trượt có tâm độ dài lẻ $W \in \{3, 5\}$ frame (tương ứng `0.3s–0.5s`):
     $$\tilde{x}_t = \frac{1}{W} \sum_{j=-k}^{k} x_{t+j}, \qquad \tilde{y}_t = \frac{1}{W} \sum_{j=-k}^{k} y_{t+j} \quad (k = \lfloor W/2 \rfloor)$$
   - Tại các biên (`min_periods=1` hoặc giữ nguyên cửa sổ co giãn đối xứng ở 1–2 frame đầu/cuối), phép trung bình có tâm **không tạo độ trễ pha (zero phase lag)** như trung bình trượt nhân quả, giúp giữ đúng thời điểm bứt tốc và đổi hướng.
   - Đồng thời, trên chuỗi Combine `2023–2024` bị lượng tử hóa `1/60 yd` (`~1.52 cm`) so với `2025`, cửa sổ `3–5` frame làm mượt tự nhiên bước nhảy rời rạc trước khi lấy đạo hàm.
4. **Tính Vận tốc & Gia tốc bằng Sai phân trung tâm (Central Difference):**
   - Tại các điểm bên trong ($t = 1, \dots, T-2$):
     $$v_{x,t} = \frac{\tilde{x}_{t+1} - \tilde{x}_{t-1}}{2 \Delta t}, \qquad v_{y,t} = \frac{\tilde{y}_{t+1} - \tilde{y}_{t-1}}{2 \Delta t}, \qquad s_t = \sqrt{v_{x,t}^2 + v_{y,t}^2}$$
   - Gia tốc tiếp tuyến có dấu (tăng tốc vs giảm tốc) và độ lớn gia tốc:
     $$a_{\text{signed}, t} = \frac{s_{t+1} - s_{t-1}}{2 \Delta t}, \qquad a_{x,t} = \frac{v_{x,t+1} - v_{x,t-1}}{2 \Delta t}, \qquad a_{y,t} = \frac{v_{y,t+1} - v_{y,t-1}}{2 \Delta t}$$
     $$a_{\text{total}, t} = \sqrt{a_{x,t}^2 + a_{y,t}^2}$$
   - Ở hai đầu mút ($t=0$ và $t=T-1$), dùng sai phân tiến/lùi một phía bậc 1 (hoặc `np.gradient(..., 0.1)` trong NumPy, vốn dùng sai phân trung tâm bậc 2 ở toàn bộ điểm trong và sai phân một phía ở biên!).
5. **Đặc trưng động học phân pha trực quan thay cho FPCA / MiniRocket & `jerk`:**
   - **Pha 1 — Xuất phát / Bứt tốc (`0–1.0s` sau thời điểm bắt đầu chuyển động `s_t > v_start_thresh`):**
     - `cb_burst_speed_1s`: vận tốc đạt được tại mốc `+1.0s` (hoặc `max(s_t)` trong `[0, 1.0s]`).
     - `cb_peak_accel_p95`: phân vị thứ `95` của $a_{\text{total}, t}$ (hoặc $a_{\text{signed}, t} > 0$) thay cho `max` cực đoan và thay hoàn toàn cho `jerk` thô.
     - `cb_time_to_peak_speed`: thời gian từ lúc vượt ngưỡng xuất phát đến khi đạt `90%` tốc độ đỉnh.
   - **Pha 2 — Tốc độ đỉnh & Duy trì:**
     - `cb_peak_speed_p95`: phân vị thứ `95` của $s_t$ trong bài tập (tránh 1 frame nhiễu đơn lẻ của `max`).
   - **Pha 3 — Giảm tốc & Chuyển hướng (COD — Change of Direction):**
     - `cb_peak_decel_p05`: phân vị thứ `5` của $a_{\text{signed}, t}$ (đo độ hãm phanh mạnh nhất trước khi cắt góc).
     - `cb_cod_speed_retention`: tỷ số giữa tốc độ tối thiểu quanh góc cắt hướng (nơi góc $\Delta \theta_t$ giữa vector $\vec{v}_t$ và $\vec{v}_{t+1}$ vượt ngưỡng, ví dụ $\ge 45^\circ$) trên `cb_peak_speed_p95` trước khi cắt.
     - *Lưu ý Bẫy #8 (`ORIGINAL_REQUEST.md`):* Với drill `BACK_PEDAL_AND_TRANSITION_45_DEGREE_REACTION` năm `2024` bị cắt cụt ở trung vị `6.0s` vs `11.6s` năm `2023`, chỉ tính đặc trưng trên **cửa sổ pha đầu chuẩn hóa thời lượng** (ví dụ `[0, 5.0s]` từ lúc kích hoạt chuyển động, hoặc kiểm tra tỷ lệ hoàn thành từng pha — `[CHƯA XÁC THỰC / CẦN KIỂM TRA TRÊN DATA THỰC]`). Với `PASS_RUSH_DRILL` / `PASS_RUSH_DROP` không có nhãn trái/phải, dùng các đại lượng bất biến đối xứng gương (tốc độ, góc đổi hướng tuyệt đối $|\Delta \theta_t|$, độ lớn gia tốc ngang/dọc) để không phụ thuộc hướng rẽ trái hay phải.

#### Nhóm 6: Từ *Block-Permutation + Benjamini-Hochberg FDR* $\to$ `LODO-CV` + Paired Bootstrap 95% CI + `Wilcoxon`/`Spearman`

1. **Chốt trước Vị trí, Target & 1 Metric chính (*Pre-specification*):** Trước khi nhìn kết quả test, nhóm chốt thống nhất theo `01_...md`:
   - **Vị trí khóa chính:** **WR (`~106` cầu thủ)**; **Phương án dự phòng:** **DL/EDGE (`~113` cầu thủ)**.
   - **Biến mục tiêu Layer-1 khóa ở Step 0 (cho WR):** **`avg_separation_at_pass_forward`** trên các pha bóng hợp lệ của mùa tân binh (với phương án dự phòng kiểm tra schema Ngày 1–2 là **`yards_per_route_run`** nếu độ phủ non-null của `separation_at_pass_forward` không đạt ngưỡng `[CHƯA XÁC THỰC / CẦN KIỂM TRA TRÊN DATA THỰC]`).
   - **Metric đánh giá chính chốt trước:** **`OOF Spearman` $\rho$** (kèm metric phụ `OOF RMSE` / `R^2` trên thang đo *unshrunk* Layer-1), so sánh trên 1 bảng cố định giữa:
     - *Model 0 (Stopwatch + Draft Baseline):* `draft_overall_pick` (xử lý UDFA xác định theo Train fold), `is_udfa`, `forty`, `vertical`, `broad_jump`, `cone`, `shuttle`.
     - *Model 1 (Kinematics Only):* chỉ dùng các đặc trưng động học `cb_*` từ `combine_tracking.csv`.
     - *Model 2 (Combined Beyond-Stopwatch):* `Baseline + cb_*` (chứng minh giá trị gia tăng của dữ liệu 10 Hz vượt lên trên đồng hồ bấm giờ).
2. **`LODO-CV` (Leave-One-Draft-Out Cross-Validation):**
   - Dữ liệu chia làm 3 fold theo `draft_year` / khóa tuyển (`2023`, `2024`, `2025`), mỗi fold test có `~30–40` cầu thủ (tùy vị trí chọn).
   - Toàn bộ tiền xử lý (`SimpleImputer`, `StandardScaler`, `SplineTransformer`, và tham số chuẩn hóa cohort nếu có) chỉ được `fit` trên 2 khóa Train và `transform` trên 1 khóa Test.
3. **Ước lượng độ bất định bằng Paired Bootstrap 95% CI (`B = 1000..2000`):**
   - Thu thập toàn bộ dự báo OOF (`out-of-fold predictions`) của $N$ cầu thủ: $(\hat{y}_i^{\text{base}}, \hat{y}_i^{\text{new}}, y_i)_{i=1}^N$.
   - Với $b = 1, \dots, B$ (`seed=42`): lấy mẫu có hoàn lại (có thể phân tầng theo `draft_year` fold để giữ cấu trúc LODO) $N$ cặp chỉ số, tính hiệu năng $\Delta_b = M(\hat{y}^{\text{new}, *b}, y^{*b}) - M(\hat{y}^{\text{base}, *b}, y^{*b})$.
   - Trích khoảng tin cậy `95% CI = [quantile(2.5%), quantile(97.5%)]` cho cả giá trị tuyệt đối lẫn phần cải thiện $\Delta$ so với Stopwatch Baseline.
4. **Kiểm định phi tham số trên OOF (`scipy.stats`):**
   - **`Spearman` rank correlation (`scipy.stats.spearmanr`)**: đo độ khớp thứ hạng giữa dự đoán OOF và hiệu suất thực tế (rất phù hợp khi biến mục tiêu NFL bị lệch phân phối hoặc có outlier).
   - **`Wilcoxon signed-rank test` (`scipy.stats.wilcoxon`)**: so sánh sai số tuyệt đối ghép cặp $|y_i - \hat{y}_i^{\text{new}}|$ vs $|y_i - \hat{y}_i^{\text{base}}|$ xem mô hình mới có giảm sai số có ý nghĩa thống kê trên từng cầu thủ không.
   - **Chống p-hacking tuyệt đối & Quy tắc Pivot 3 vùng tại M2:** Báo cáo đầy đủ toàn bộ các lần thử theo ngưỡng 3 vùng đã khóa trong `01_...md`: (1) **GO** nếu `CI_low > -0.02` và $P(\text{win}) \ge 75\%$ trên Paired Bootstrap; (2) **Vùng xám** $\to$ kiểm tra mở rộng đặc trưng trên `game_tracking`; (3) **Hard PIVOT** sang phương án dự phòng (`DL/EDGE ~113`) chỉ khi $P(\text{win}) < 50\%$ và `OOF Spearman ρ < 0.15` (tránh trường hợp mẫu nhỏ làm CI chạm nhẹ qua `0` gây pivot hoảng loạn giả).

---

## 3. Chứng minh Tính Tương đương Khoa học & Khung Pipeline Y3–Y4 DS Chuẩn hóa

### 3.1. Tại sao Pipeline Y3–Y4 DS vẫn bảo toàn toàn bộ sự chặt chẽ khoa học?

Giảng viên phản biện thường lo ngại: *"Liệu hạ từ Bayesian MCMC / TabPFN / Savitzky-Golay / FDR xuống Ridge / LightGBM nông / Moving Average / Bootstrap có làm mất tính chặt chẽ khoa học hay không?"*. Bốn chứng minh sau trả lời trực diện câu hỏi này:

1. **Bảo toàn kiểm soát phương sai (*Bias–Variance Trade-off*) khi $n \approx 106\text{–}113$:**
   - Trong không gian nhỏ ($n \approx 70\text{–}75$ mẫu Train mỗi fold LODO-CV), sai số tổng quát hóa bị chi phối bởi **phương sai (variance)** nếu số bậc tự do lớn.
   - `Ridge` giới hạn chuẩn $L_2$ của vector hệ số (giảm bậc tự do hiệu dụng $df(\alpha) = \sum_j \frac{\sigma_j^2}{\sigma_j^2 + \alpha} < p$), tương đương toán học với *Gaussian prior shrinkage* của mô hình Bayes tuyến tính.
   - `LightGBM` giới hạn `max_depth=3..4` và `min_child_samples=10..15` ép mỗi cây tối đa chỉ chia `~4–7` vùng dữ liệu, ngăn chặn tuyệt đối việc mô hình hóa nhiễu cá biệt của vài cầu thủ.
2. **Bảo toàn tuyệt đối nguyên tắc chống rò rỉ dữ liệu (*Zero-Leakage Guarantee*):**
   - Tham khảo trực tiếp kiến trúc trong `credit_scoring_capstone_y3_ds/projects/project_2_temporal_leakage_seq_dl/src/models_tabular_vs_dl.py` và tiêu chí `C3` trong `smr_rcp_bearing_fdd/docs/05_audit_verdict_c1_c7.md` (`Split-Before-Scaling`):
     - Ngoại trừ `draft_overall_pick` được tách riêng để điền xác định cho UDFA bên trong từng Train fold (`max_pick_in_train + 5`, ví dụ `265` sau vòng 7, đi kèm `is_udfa = 1`) — tuyệt đối **không** đưa vào `SimpleImputer(strategy="median")` — toàn bộ các đặc trưng số Combine khác đi qua `SimpleImputer(strategy="median", add_indicator=True)`, `StandardScaler()`, `OneHotEncoder(handle_unknown="ignore")`, và `SplineTransformer(degree=2, n_knots=3)` bên trong `ColumnTransformer` thuộc `sklearn.pipeline.Pipeline`.
     - Khi chạy `LODO-CV`, `pipe.fit(X_train, y_train)` **chỉ nhìn thấy 2 khóa draft huấn luyện**. Khóa test hoàn toàn bị cách ly.
     - Ngoài ra, nhóm thực hiện **Leakage Audit** (so sánh `LODO-CV` với `Naive Random KFold` và kiểm tra tương quan ngẫu nhiên/rò rỉ cột tương lai) giống hệt thí nghiệm `run_split_leakage_audit` trong `models_tabular_vs_dl.py`.
3. **Bảo toàn tỷ số Tín hiệu/Nhiễu (*SNR*) trên dữ liệu tracking 10 Hz (`15–23 cm` jitter):**
   - Xét sai số vị trí $\epsilon_x \sim (0, \sigma_\epsilon^2)$ với $\sigma_\epsilon \approx 0.15\text{–}0.23\text{ m}$ ở `10 Hz` ($\Delta t = 0.1\text{ s}$).
   - Nếu lấy sai phân tiến 1 bước $(x_{t+1}-x_t)/\Delta t$, phương sai nhiễu vận tốc là $\frac{2\sigma_\epsilon^2}{\Delta t^2} = 200\,\sigma_\epsilon^2$ (khuếch đại độ lệch chuẩn lên `~14.1x` $\approx 2.1\text{–}3.2\text{ m/s}$!).
   - Nếu áp dụng trung bình trượt có tâm $W=5$ kết hợp sai phân trung tâm bước $2\Delta t$: tốc độ thực chất tỷ lệ với $(\bar{x}_{t+2..t+3} - \bar{x}_{t-3..t-2})$ — phương sai nhiễu vị trí giảm đi $\sim W$ lần và mẫu số tăng lên $2\Delta t$ (hoặc hiệu khối trượt không chồng lấp), giảm độ lệch chuẩn nhiễu vận tốc xuống nhiều lần mà không cần cài đặt bộ lọc IIR/FIR bậc cao dễ gây méo biên ở đoạn tracking ngắn.
4. **Bảo toàn tính trung thực của suy luận thống kê (*Statistical Honesty*):**
   - Bỏ `Benjamini-Hochberg FDR` **không** có nghĩa là bỏ kiểm soát dương tính giả (*Type I error*). Ngược lại, bằng cách **chốt trước duy nhất 1 metric chính và 1 giả thuyết chính** (*"Combine 10 Hz kinematics cải thiện dự báo hiệu suất NFL vượt trên Baseline Stopwatch + Draft"*), bài toán chỉ còn đúng **1 kiểm định giả thuyết chính** (không cần hiệu chỉnh đa kiểm định), đồng thời báo cáo kèm **Paired Bootstrap 95% CI** để thể hiện rõ độ rộng khoảng tin cậy khi $n \approx 106\text{–}113$.

### 3.2. Khóa Hợp đồng Phương pháp Chuẩn Y3–Y4 DS (Y3–Y4 Locked Method Stack)

Khối thông số kỹ thuật dưới đây được **khóa làm chuẩn chung** cho Wave 2 (`02_...md`) kiểm định chéo và Wave 3 (`04_...md`, `05_...md`) triển khai mã nguồn/báo cáo:

- **Phạm vi Vị trí, Target & Metric đã khóa (`01_...md` sync):**
  - **Vị trí chính:** **WR (`~106`)** | **Phương án dự phòng:** **DL/EDGE (`~113`)**.
  - **Target Layer-1 (unshrunk):** **`avg_separation_at_pass_forward`** (fallback kiểm tra schema Ngày 1–2: **`yards_per_route_run`**). Đánh giá `LODO-CV` bắt buộc trên nhãn **unshrunk** (tùy chọn `sample_weight = clip(sqrt(n_routes))` khi `.fit()`), còn Empirical Shrinkage $\hat{\theta}_i$ (với $\mu_0$ tính từ Train folds) chỉ dùng cho xếp hạng Case Study ở `05_...md`.
  - **Metric chính chốt trước:** **`OOF Spearman` $\rho$**.
- **Tái lập (`Determinism`):** `SEED = 42` cố định cho mọi bước tách tập, mô hình (`random_state=42`), permutation (`random_state=42`), và Bootstrap (`np.random.default_rng(42)`).
- **Xử lý động học Combine 10 Hz (TV1):**
  - Bắt buộc lọc `entity_type == 'PLAYER'` (loại dòng `BALL`).
  - Bắt buộc tính từ `(x, y)` đã làm mượt bằng **Centered Moving Average (`window=3` hoặc `5`, đối chứng nhạy cả 2)** + **Central Difference (`np.gradient(..., 0.1)`)**.
  - Tuyệt đối không dùng cột `dis` và không tính `jerk = Δa / Δt`.
  - Dùng thống kê phân vị bền vững (`p95`, `p05`) và đặc trưng phân pha (`0–1s` burst, peak speed, deceleration/COD ratio) với ngưỡng minh bạch.
- **Chuẩn hóa dữ liệu bảng & thiếu dữ liệu (`master_table`, TV3):**
  - Giữ các cờ ngữ nghĩa đã xác thực từ Turn 1: `is_udfa` (`draft_overall_pick` null cho UDFA), cờ tham dự/bỏ bài tập Combine (`opt_out_flag` xử lý MNAR — không mù quáng điền trung bình như thể họ là cầu thủ trung bình mà phải giữ cột chỉ báo thiếu `missing_indicator` hoặc mô hình hóa riêng nhóm có/không có drill!).
  - `ColumnTransformer`:
    - **Nhánh `draft_overall_pick` (tách khỏi `SimpleImputer(median)`):** Điền xác định bên trong Train fold cho UDFA bằng **`max_pick_in_train + 5`** (ví dụ `265`, sau vòng 7) kết hợp cờ **`is_udfa = 1`**, rồi qua `StandardScaler()`.
    - Nhánh số Combine còn lại (`num_combine`): `SimpleImputer(strategy="median", add_indicator=True)` + `StandardScaler()`
    - Nhánh phân loại (`cat`): `SimpleImputer(strategy="most_frequent")` + `OneHotEncoder(handle_unknown="ignore", sparse_output=False)`
    - Nhánh phi tuyến có kiểm soát (chỉ cho mô hình `SplineRidge`): `SplineTransformer(degree=2, n_knots=3, include_bias=False)` trên tối đa `2–3` biến động học cốt lõi đã chốt trước.
- **Bộ mô hình chuẩn Y3–Y4 (4 đại diện rõ vai trò):**
  1. `Baseline_Ridge`: `Ridge(alpha=...)` chỉ trên `draft_overall_pick`, `is_udfa`, và các chỉ số Stopwatch (`forty`, `vertical`, `broad_jump`, `cone`, `shuttle`).
  2. `Linear_Ridge_ElasticNet`: `Ridge` (và `Lasso`/`ElasticNet` đối chứng chọn biến) trên `Baseline + cb_*`.
  3. `Spline_Ridge`: `SplineTransformer(degree=2, n_knots=3)` + `Ridge` (thay thế hoàn toàn `pygam`/GAM).
  4. `Tree_Shallow`: `RandomForestRegressor(n_estimators=200, max_depth=3, min_samples_leaf=10, random_state=42)` & `LGBMRegressor(max_depth=3, num_leaves=7, min_child_samples=12, learning_rate=0.04, n_estimators=100, subsample=0.8, colsample_bytree=0.8, reg_lambda=1.0, random_state=42, verbosity=-1)`.
- **Thẩm định & Giải thích:**
  - `LODO-CV` 3 folds theo `draft_year` (`2023`, `2024`, `2025`), đánh giá trên **unshrunk** Layer-1 per-route rates (`avg_separation_at_pass_forward` / `yards_per_route_run`), đối chiếu thêm `Naive Random KFold` chỉ để kiểm toán độ chênh lệch rò rỉ/drift.
  - Metric chính **`OOF Spearman` $\rho$** + `Paired Bootstrap 95% CI (B=1000..2000)` + `Wilcoxon signed-rank` trên sai số OOF + Quy tắc Pivot 3 vùng (`CI_low > -0.02` & $P(\text{win}) \ge 75\%$ $\to$ GO; vùng xám kiểm tra `game_tracking`; `P(win) < 50%` & $\rho < 0.15$ $\to$ Hard PIVOT).
  - Explainability: `SHAP` (`TreeExplainer` / `LinearExplainer`), `SHAP dependence plot` (thay cho biểu đồ mượt của `pygam`), và `permutation_importance` trên OOF.

---

## 4. Bộ 10 Câu hỏi Vấn đáp "Hóc búa" từ Giảng viên & Câu trả lời Mẫu Chuẩn 10 điểm

| STT | Câu hỏi "hóc búa" từ Giảng viên | Câu trả lời mẫu chuẩn 10 điểm (Súc tích, đúng bản chất khoa học) |
| :-: | :--- | :--- |
| **Q1** | *"Trong file `combine_tracking.csv` có sẵn cột `dis` và gia tốc `a`. Tại sao nhóm lại bỏ `dis` và không tính `jerk = Δa/Δt` như kế hoạch ban đầu?"* | *"Dạ thưa thầy/cô, qua kiểm chứng kỹ thuật BDB 2027 từ Host Tom Bliss: thứ nhất, cột `dis` trong `combine_tracking.csv` bị lệch tỷ lệ chỉ bằng ~1/3 quãng đường thực tính từ `(x, y)` (`discussion/751545`, `764565`); thứ hai, cột `a` là độ lớn không âm (`>= 0`, `discussion/761103`), nên lấy `Δa/Δt` ở tần số `10 Hz` với nhiễu vị trí `15–23 cm` sẽ khuếch đại sai số đạo hàm bậc 3, làm `jerk` chìm hoàn toàn dưới nhiễu. Vì vậy nhóm tự tính vận tốc và gia tốc có hướng từ `(x, y)` sau khi làm mượt, và dùng `Peak Acceleration p95` / `Time-to-Peak Speed` ổn định hơn nhiều."* |
| **Q2** | *"Tại sao không dùng `Savitzky-Golay` hay `Butterworth` để lọc nhiễu 10 Hz? Liệu dùng Moving Average có quá thô sơ không?"* | *"Thưa thầy/cô, `Savitzky-Golay` và `Butterworth` đòi hỏi lựa chọn bậc lọc và tần số cắt tối ưu theo phổ tín hiệu — nếu chỉnh sai trên đoạn tracking ngắn (chỉ vài giây, có bài tập năm 2024 chỉ dài trung vị `6.0s`) sẽ gây méo biên (*edge ringing*) hoặc mất đỉnh bứt tốc. Trung bình trượt có tâm 3–5 frame (`0.3–0.5s`) kết hợp sai phân trung tâm `np.gradient` đảm bảo **zero phase shift** (không bị trễ pha như trung bình trượt một phía), triệt tốt nhiễu `15–23 cm` và lượng tử hóa `1/60 yd`, đồng thời nhóm có thể kiểm tra độ nhạy trực tiếp giữa `W=3` và `W=5` để chứng minh kết quả không phụ thuộc vào độ dài cửa sổ."* |
| **Q3** | *"Dữ liệu bảng cỡ nhỏ ($n \approx 106\text{–}113$) là sân chơi của `TabPFN v2` hoặc `Hierarchical Bayesian MCMC`. Nhóm bỏ cả hai thì mô hình có bị yếu đi không?"* | *"Thưa thầy/cô, ngược lại: trên $n \approx 100$ với 3 khóa draft, `TabPFN v2` là Transformer hộp đen không giúp HLV hiểu tại sao một tân binh được đánh giá cao, còn MCMC đa tầng rất dễ không hội tụ hoặc phụ thuộc nặng vào lựa chọn hyperprior. Nhóm thay bằng `Ridge` (tương đương nghiệm MAP với prior Gauss), Empirical Shrinkage $w_i \bar{y}_i + (1-w_i)\mu_0$, và `LightGBM` nông có chặn `min_child_samples=10..15`. Các phương pháp này kiểm soát phương sai rất chặt, minh bạch từng hệ số và `SHAP`, đúng nguyên tắc Y3–Y4 DS."* |
| **Q4** | *"Kế hoạch cũ ghi dùng `GAM` (`pygam`). Tại sao nhóm lại cấm `pygam` và chuyển sang `SplineTransformer + Ridge`?"* | *"Thưa thầy/cô, kiểm tra môi trường cho thấy `pygam` không cài đặt sẵn (`pygam=False`), và bản chất `GAM` không ràng buộc dùng thuật toán Penalized IRLS / GCV rất dễ tạo đường cong dao động giả khi dữ liệu chỉ có ~70 điểm train mỗi fold. Nhóm thay bằng `SplineTransformer(degree=2, n_knots=3)` kết hợp `Ridge` — tức giữ đường cong bậc 2 với ít nút cố định dưới sự co rút $L_2$ — và đối chiếu với `SHAP dependence` của `LightGBM` nông. Nếu mô hình spline không thắng rõ ràng `Ridge` tuyến tính trên `LODO-CV`, nhóm ưu tiên giữ `Ridge` đơn giản nhất."* |
| **Q5** | *"Với $n \approx 106\text{–}113$ (chỉ ~35 cầu thủ/fold test), làm sao kết luận cải thiện của mô hình có ý nghĩa khoa học chứ không phải ăn may?"* | *"Thưa thầy/cô, chính vì $n \approx 110$ nên nhóm không bao giờ chỉ báo cáo một con số `R^2` hay `OOF Spearman ρ` điểm đơn lẻ. Nhóm áp dụng **3 lớp bảo vệ**: (1) chốt trước duy nhất vị trí WR (`~106`), target Layer-1 (`avg_separation_at_pass_forward`, fallback `yards_per_route_run`) và metric chính `OOF Spearman ρ`; (2) dùng **Paired Bootstrap 95% CI (`B=1000..2000`)** trên dự báo OOF để đo khoảng tin cậy của chênh lệch $\Delta$ so với Stopwatch Baseline kèm `Wilcoxon signed-rank`; và (3) áp dụng **quy tắc Pivot 3 vùng**: `CI_low > -0.02` và $P(\text{win}) \ge 75\%$ $\to$ **GO**, vùng xám $\to$ kiểm tra mở rộng `game_tracking`, chỉ khi $P(\text{win}) < 50\%$ và `ρ < 0.15` mới **Hard PIVOT** sang `DL/EDGE (~113)` — tránh việc CI chạm nhẹ qua `0` do $n$ nhỏ gây pivot hoảng loạn giả."* |
| **Q6** | *"Làm sao nhóm chứng minh với hội đồng là pipeline `LODO-CV` không hề bị `data leakage`?"* | *"Thưa thầy/cô, nhóm bảo đảm chống leakage ở cả 3 tầng: (1) mọi phép xử lý thiếu dữ liệu (`SimpleImputer`), chuẩn hóa (`StandardScaler`), `OneHotEncoder`, `SplineTransformer` và công thức tính $\mu_0$ đều đặt bên trong `sklearn.pipeline.Pipeline` chỉ `fit` trên 2 khóa draft Train trong từng fold `LODO-CV`; (2) tách rạch ròi biến đầu vào trước khi vào NFL (Combine) với biến mục tiêu ở NFL (`player_play` / `player_career_successes`), tuyệt đối không dùng bất kỳ thống kê NFL nào làm feature; và (3) viết unit test kiểm tra không trùng lặp `nfl_id` giữa train/test và đối chiếu `LODO-CV` với `Random Split` để minh chứng mức độ lạc quan giả nếu chia ngẫu nhiên."* |
| **Q7** | *"Tại sao không dùng `Benjamini-Hochberg FDR` và `Block-Permutation` như thiết kế ban đầu?"* | *"Thưa thầy/cô, `Benjamini-Hochberg FDR` chỉ phát huy tác dụng khi ta kiểm định đồng thời hàng chục đến hàng trăm giả thuyết/đặc trưng để chọn biến có ý nghĩa — điều dễ biến thành data dredging trên cỡ mẫu $n \approx 110$. Nhóm đổi sang tư duy chuẩn hơn cho cỡ mẫu nhỏ: gom biến có ý nghĩa vật lý từ trước thành một số lượng nhỏ đặc trưng đại diện, chốt trước 1 metric chính trên `LODO-CV`, và báo cáo công khai toàn bộ kết quả ablation (cả mô hình thắng lẫn thua) kèm `Paired Bootstrap CI`."* |
| **Q8** | *"Khóa `2023` đã đá 3 mùa NFL còn khóa `2025` mới đá 1 mùa. Nếu lấy tổng thành tích sự nghiệp trong `player_career_successes.csv` thì chẳng phải khóa `2023` mặc định cao gấp 3 lần sao?"* | *"Dạ đúng ạ, đây là bẫy lệch thời gian phục vụ (cohort tenure skew) cực kỳ nghiêm trọng. Nhóm giải quyết triệt để bằng cách tách làm 2 tầng: ở **Layer-1 (`player_play.csv`)**, nhóm chỉ lọc **mùa giải tân binh (*rookie season*)** tương ứng với `draft_year` của từng cầu thủ và chuẩn hóa theo tỷ lệ mỗi pha bóng (*per-snap / per-route / per-rush rate*); ở **Layer-3 (`player_career_successes.csv`)**, nếu không có phân tách từng mùa thì bắt buộc phải chuẩn hóa theo số mùa/số trận đã thi đấu (hoặc chỉ dùng Layer-3 làm kiểm chứng phụ, không trộn trực tiếp tổng số tích lũy 3 năm với 1 năm vào cùng biến mục tiêu thô)."* |
| **Q9** | *"Nhiều cầu thủ ngôi sao chủ động bỏ không chạy bài tập Combine (*opt-out*, cơ chế MNAR — Missing Not At Random). Nếu nhóm dùng `SimpleImputer(median)` thì chẳng phải gán họ thành người chạy tốc độ trung bình sao?"* | *"Thưa thầy/cô, nhận xét này rất chính xác! Việc cầu thủ bỏ bài tập Combine có tính chọn lọc (ví dụ top đầu dự đoán vòng 1 thường bỏ để bảo toàn vị thế, hoặc cầu thủ chấn thương bỏ tập), tức là cơ chế **MNAR**. Vì vậy nhóm **không** chỉ điền median đơn thuần, mà: (1) bật `add_indicator=True` trong `SimpleImputer` để giữ cờ nhị phân `opt_out_*` cho mô hình biết ai đã bỏ bài tập; (2) giữ `draft_overall_pick` và cờ `is_udfa` ở Baseline để nhận diện nhóm top đầu; và (3) báo cáo tách riêng hiệu năng trên tập đầy đủ có `opt_out` và tập con có đủ dữ liệu tracking (*complete-case sensitivity analysis*)."* |
| **Q10** | *"Làm sao xử lý `draft_overall_pick` bị null cho cầu thủ không được draft (UDFA) và lỗi lệch dữ liệu năm `2024` (`BACK_PEDAL` dài `6.0s` vs `11.6s` năm `2023`)?"* | *"Thưa thầy/cô, với `draft_overall_pick` bị null cho UDFA, nhóm tách riêng cột này khỏi `SimpleImputer(strategy='median')` (tránh gán nhầm UDFA thành pick trung vị vòng 3–4!), giữ cờ nhị phân `is_udfa = 1` và điền xác định ngay bên trong từng Train fold bằng `max_pick_in_train + 5` (ví dụ `265`, sau vòng 7) để giữ trọn vẹn cohort và phục vụ kịch bản 'Ngọc Ẩn'. Còn với lỗi cắt cụt drill DB năm `2024` (`6.0s` vs `11.6s`), nếu giữ nguyên toàn bộ thời lượng để tính tổng quãng đường hay thời gian thì mô hình sẽ học nhầm năm `2024` chạy ít hơn; nhóm khắc phục bằng cách chuẩn hóa cửa sổ đo pha đầu (ví dụ chỉ lấy `0–5.0s` đầu kể từ thời điểm xuất phát) hoặc kiểm tra tỷ lệ hoàn thành pha, đảm bảo công bằng giữa khóa `2023` và `2024` trên `LODO-CV`."* |

---

## 5. Checklist Tương thích cho Wave 2 (`02_...md`) & Wave 3 (`04_...md`, `05_...md`)

- [x] Khóa cấm tuyệt đối `pygam`, `GAM` hộp đen, `TabPFN v2`, `Hierarchical Bayesian Partial Pooling`, `FPCA/MiniRocket`, `Savitzky-Golay/Butterworth`, `Block-Permutation + FDR` trong pipeline chính.
- [x] Khóa sửa 2 lỗi công thức PDF p.5: cấm `dis` (lệch ~1/3) và cấm `jerk = Δa/Δt` thô (`a >= 0` + nhiễu 10 Hz `15–23 cm`); bắt buộc lọc `entity_type == 'PLAYER'`, dùng Centered Moving Average (`W=3..5`) + Central Difference trên `(x, y)` + đặc trưng phân pha (`p95`/`p05`).
- [x] Khóa stack mô hình Y3–Y4: `Baseline_Ridge`, `Linear_Ridge`/`ElasticNet`, `SplineTransformer(degree=2, n_knots=3) + Ridge`, `RandomForest` nông, `LightGBM` giới hạn độ sâu (`max_depth=3..4`, `min_child_samples=10..15`), giải thích bằng `SHAP` + `permutation_importance`.
- [x] Khóa giao thức thẩm định & đồng bộ `01_...md`: Vị trí chính **`WR (~106)`**, dự phòng **`DL/EDGE (~113)`**, target Layer-1 **unshrunk** **`avg_separation_at_pass_forward`** (fallback schema Ngày 1–2: **`yards_per_route_run`**, tùy chọn `sample_weight = clip(sqrt(n_routes))`; Empirical Shrinkage $\hat{\theta}_i$ với $\mu_0$ từ Train chỉ dùng cho xếp hạng Case Study ở `05_...md`), metric chính **`OOF Spearman` $\rho$**, `LODO-CV` 3 folds (`2023/2024/2025`), `Pipeline(ColumnTransformer -> Model)` fit bên trong từng fold (`draft_overall_pick` tách khỏi `SimpleImputer(median)` để điền `max_pick_in_train + 5` + `is_udfa = 1`), `seed=42`, `Paired Bootstrap 95% CI (B=1000..2000)` kèm quy tắc Pivot 3 vùng (`CI_low > -0.02` & $P(\text{win}) \ge 75\%$ $\to$ GO; vùng xám kiểm tra `game_tracking`; `P(win) < 50%` & $\rho < 0.15$ $\to$ Hard PIVOT), `Wilcoxon`/`Spearman`, xử lý `opt_out` MNAR và tách rõ `Layer-1` vs `Layer-3`.
- [x] Không bịa bất kỳ số liệu thực nghiệm BDB 2027 nào; giữ nguyên trích dẫn MEMANTO (`d461a026-2a6b-474d-8092-6d043370dc7d`, `eb19ea2f-f9f2-4d09-8447-f381215bcbe9`, `8f723691-64d9-4ecf-83ad-1207ebe8d770`) và các file chuẩn trong workspace.
