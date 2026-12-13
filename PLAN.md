# PLAN.md — Lộ trình thực hiện dự án (Checklist cho Agent & Sinh viên)

> **Cách sử dụng:** Bạn chỉ cần yêu cầu AI Agent: *"Đọc `AGENTS.md` và `PLAN.md`, thực hiện Giai đoạn X"*. Agent sẽ tự đọc đặc tả, viết/chạy code, kiểm tra kết quả và cập nhật checklist này.

---

## Giai đoạn 0: Thiết lập môi trường & Tải dữ liệu
- [x] **0.1. Cài đặt môi trường Python:** Đã xác nhận Python 3.12.10 với `numpy`, `scikit-learn`, `matplotlib`, `scipy` hoạt động ổn định (bỏ phụ thuộc `pandas`/`seaborn` do Windows Application Control chặn `pandas._libs.testing`).
- [x] **0.2. Tải dữ liệu Viêm ruột thừa lâm sàng:** Do thư mục `uebungen` trên `wolfgangertel.de` bị lỗi 404, đã tải bộ dữ liệu thật **Regensburg Pediatric Appendicitis** (UCI / St. Hedwig Hospital, Đức) vào `data/raw/app_data.csv` (430 ca, 15 đặc trưng lâm sàng & xét nghiệm tương đồng LEXMED).
- [x] **0.3. Kiểm tra định dạng dữ liệu:** Đã hoàn thiện và chạy kiểm thử `src/data_loader.py` (chia stratified 2/3 Train – 1/3 Test, giữ `NaN` cho EDA/Decision Tree, lọc `NaN` + Min-Max `[0, 1]` fit trên Train cho kNN/RProp/Least Squares).

---

## Giai đoạn 1: Phân tích dữ liệu khám phá (EDA) — Phục vụ Chương 3
- [x] **1.1. Thống kê mô tả & Giá trị thiếu:**
  - Đã hoàn thiện `src/eda.py` (thuần `numpy` + `matplotlib` + `csv`).
  - Đã xuất `results/tables/descriptive_stats.csv` & `.md`: 430 ca, 346 ca đủ 15 đặc trưng (80.47%), 84 ca thiếu ≥1 giá trị (19.53% — chủ yếu `NeutrophilPerc` 10.47% và `PsoasSign` 8.60%).
  - Đã xuất `results/figures/class_distribution.png`: 246 ca Viêm ruột thừa (57.21%) vs 184 ca Âm tính (42.79%), giữ nguyên tỷ lệ sau chia stratified 2/3 Train – 1/3 Test.
- [x] **1.2. Ma trận tương quan (đối chiếu Bảng 8.3 & Hình 8.6 trong sách):**
  - Đã xuất `results/tables/correlation_matrix.csv`, `results/tables/target_correlations.csv` và `results/figures/correlation_heatmap.png` (2 biểu đồ: $r$ có dấu và $|r|$).
  - Top tương quan với `Appendicitis`: `Peritonitis` (`+0.5294`), `NeutrophilPerc` (`+0.4278`), `WBCCount` (`+0.4151`, tương đồng `Leukocytes ~0.44` trong sách), `CRPEntry` (`+0.2647`), `BodyTemp` (`+0.2001`).
  - Top cặp biến tương quan chéo: `WBCCount`–`NeutrophilPerc` (`+0.6244`), `Age`–`BMI` (`+0.4580`), `CRPEntry`–`Peritonitis` (`+0.4364`).

---

## Giai đoạn 2: Xây dựng Baseline — Mô hình tuyến tính & Cây quyết định
- [x] **2.1. Mô hình tuyến tính (Least Squares Method — Mục 9.4.2):**
  - Đã hoàn thiện `src/models/least_squares.py`: giải $A\mathbf{w} = \mathbf{b}$ trên tập Train sạch (232 mẫu) và đánh giá trên Test sạch (114 mẫu).
  - Đã xuất công thức `AppScore` (`results/models/least_squares_weights.txt`, `results/tables/least_squares_weights.csv`) và đồ thị sai số theo $\Theta$ (`results/figures/least_squares_threshold.png`).
  - Kết quả tại $\Theta = 0.50$: **Acc = 73.68%** (Error = 26.32%, Sens = 74.19%, Spec = 73.08%, **AUC = 0.8061**).
- [x] **2.2. Cây quyết định (C4.5 / J48 — Mục 8.4.5):**
  - Đã hoàn thiện `src/models/decision_tree.py` (tiêu chí `entropy`, cắt tỉa bằng `ccp_alpha` tối ưu qua 10-fold CV trên Train).
  - Trước cắt tỉa: 95 nút (sâu 11), Train Acc = 100.00%, Test(144) Acc = 68.06% (quá khớp rõ rệt).
  - Sau cắt tỉa ($\alpha = 0.0276$): giảm còn **13 nút** (sâu 5), nút gốc `Peritonitis <= 0.50`, 10-fold CV = 77.32%, **Test(144) Acc = 75.69%** (Test sạch 114 ca: Acc = 73.68%, AUC = 0.6988).
  - So sánh xử lý missing: Native `NaN` (75.69%) = Median Impute (75.69%) > Drop `NaN` (71.05%).
  - Đã xuất `results/figures/dt_pruning_curve.png`, `results/figures/decision_tree_pruned.png`, `results/models/decision_tree_rules.txt`, `results/tables/dt_pruning_comparison.csv` & `dt_missing_comparison.csv`.

---

## Giai đoạn 3: Huấn luyện & Tối ưu kNN và Mạng Neural RProp
- [x] **3.1. Thuật toán k-Láng giềng gần nhất (kNN — Mục 8.3 & Bài tập 8.9):**
  - Đã hoàn thiện `src/models/knn.py` (dùng `Pipeline(MinMaxScaler, KNeighborsClassifier)` để không rò rỉ dữ liệu giữa các fold).
  - Đã chạy song song 10-fold CV & Leave-One-Out CV trên lưới $k \in \{1, 3, 5, \dots, 51\}$ cho cả 2 phiên bản đã chuẩn hóa `[0, 1]` và chưa chuẩn hóa → `results/tables/knn_cv_comparison.csv`, `results/figures/knn_cv_comparison.png`.
  - Kết quả: Đã chuẩn hóa ($k^* = 41$, 10-fold CV Err = **24.18%**) đạt Test Acc = **69.30%**, Sens = 80.65%, Spec = **55.77%**, **AUC = 0.7395** — vượt trội rõ so với chưa chuẩn hóa ($k^* = 51$, CV Err = 25.47%, Spec giảm còn 46.15%, AUC = 0.7139).
- [x] **3.2. Mạng Neural nhiều lớp với RProp (RProp MLP — Mục 9.5 & Hình 8.40):**
  - Đã hoàn thiện `src/models/rprop_mlp.py`: cài đặt thuần NumPy thuật toán **iRProp-** (15 input → $H$ hidden Sigmoid → 1 output Sigmoid, L2 = $2\times 10^{-3}$, 150 epochs).
  - Tối ưu $H \in \{2, 5, 10, 15, 20, 30\}$ bằng 10-fold CV (fit `MinMaxScaler` trong từng fold): chọn $H^* = 2$ (CV Err = **24.18% ± 7.43%**).
  - Kết quả Test (114 ca sạch): Acc = **70.18%**, Sens = **77.42%**, Spec = 61.54%, **ROC-AUC = 0.8065** (cao nhất trong 4 mô hình!).
  - Đã xuất `results/tables/rprop_hidden_cv.csv`, `results/figures/rprop_hidden_cv.png`, `results/figures/rprop_learning_curve.png`, `results/models/rprop_mlp_summary.txt`.

---

## Giai đoạn 4: Đánh giá toàn diện, ROC & Ma trận chi phí — Phục vụ Chương 4 & 5
- [x] **4.1. Tổng hợp chỉ số & Ma trận nhầm lẫn:**
  - Đã hoàn thiện `src/evaluate.py` và `run_all.py` (chạy trọn vẹn pipeline từ đầu đến cuối với exit code 0).
  - Đã xuất `results/tables/model_comparison.csv` & `.md` và `results/figures/confusion_matrices.png` (lưới 2×2 cho 4 mô hình trên cùng tập Test sạch `n = 114`).
  - Kết quả nổi bật (`n = 114`): **RProp MLP** dẫn đầu **ROC-AUC = 0.8065**; **Least Squares** đạt **Acc = 73.68%**, AUC = 0.8061; **Decision Tree C4.5/J48** đạt **Acc = 73.68%** (và **75.69%** trên toàn bộ `144` ca có `NaN`), ít mổ nhầm nhất (`FP = 12`); **kNN** ($k=41$, scaled) đạt độ nhạy cao nhất (**Sens = 80.65%**, ít bỏ sót nhất `FN = 12`).
- [x] **4.2. Đường cong ROC (giống Hình 7.10):**
  - Đã xuất `results/figures/roc_comparison.png` so sánh đường cong ROC của cả 4 mô hình kèm AUC và điểm hoạt động tại ngưỡng 0.50.
- [x] **4.3. Phân tích Ma trận chi phí (Cost Matrix — Mục 7.3.5):**
  - Đã xuất `results/figures/cost_matrix_analysis.png` và `results/tables/cost_matrix_analysis.csv` trên mô hình có AUC cao nhất (`RProp MLP`, $H=2$) với các tỷ lệ $k = C_{FP}/C_{FN} \in \{0.2, 0.5, 1.0, 2.0, 5.0\}$, chứng minh việc dịch chuyển ngưỡng Bayes $\tau^* = k/(1+k)$ giúp giảm mạnh số ca bỏ sót bệnh (`FN`) khi chi phí bỏ sót cao gấp 2–5 lần mổ nhầm.

---

## Giai đoạn 5: Hoàn thiện Báo cáo học thuật
- [x] **5.1. Viết nội dung 5 chương** bám sát `report/outline.md`, chèn đầy đủ số liệu từ `results/tables/`, luật mô hình từ `results/models/` và toàn bộ 11 biểu đồ 300 DPI từ `results/figures/` → `report/bao_cao_do_an.md`.
- [x] **5.2. Kiểm tra chéo:** Đã đối chiếu toàn bộ số liệu (thống kê mô tả, tương quan, kết quả 4 mô hình, ma trận nhầm lẫn, ROC-AUC, ma trận chi phí) trực tiếp với các file CSV và log thực nghiệm `run_all.py`, trích dẫn đầy đủ giáo trình Wolfgang Ertel (2017).
- [ ] *(Tùy chọn)* **5.3. Đối chiếu trên KNIME:** Nếu giảng viên yêu cầu ảnh chụp workflow KNIME (Hình 8.39 & 8.40), dựng nhanh 2 workflow J48 và RProp trên KNIME để chụp màn hình bổ sung vào phụ lục.
