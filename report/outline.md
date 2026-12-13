# BÁO CÁO ĐỒ ÁN MÔN NHẬP MÔN TRÍ TUỆ NHÂN TẠO

**Đề tài:** So sánh các thuật toán Học máy trong bài toán hỗ trợ chẩn đoán viêm ruột thừa (Dữ liệu LEXMED)  
**Tài liệu tham khảo chính:** Wolfgang Ertel (2017), *Introduction to Artificial Intelligence*, 2nd Edition, Springer.

---

## Chương 1: Đặt vấn đề và Giới thiệu bài toán
- **1.1. Bối cảnh chẩn đoán viêm ruột thừa cấp:** Tỷ lệ phẫu thuật nhầm (~20% ruột thừa cắt bỏ không có tổn thương bệnh lý) và nguy cơ bỏ sót ca bệnh dẫn đến biến chứng nguy hiểm (Mục 7.3.1).
- **1.2. Hạn chế của hệ thống tính điểm tuyến tính truyền thống:** Các thang điểm cộng tuyến tính (như Ohmann Score) giả định các triệu chứng độc lập, không xét đến ngữ cảnh/tương tác giữa các triệu chứng (Mục 7.3.1 & 8.7).
- **1.3. Mục tiêu và phạm vi nghiên cứu:** Phân loại nhị phân (0/1) từ 15 triệu chứng lâm sàng; so sánh trực tiếp 3 nhóm thuật toán phi tuyến (C4.5/J48, kNN, RProp MLP) với mốc tuyến tính (Least Squares).

---

## Chương 2: Cơ sở lý thuyết các thuật toán
- **2.1. Phương pháp Bình phương tối thiểu (Least Squares Method):** Thiết lập hệ phương trình chuẩn $A\mathbf{w} = \mathbf{b}$ và áp dụng ngưỡng quyết định $\Theta$ (Mục 9.4.1–9.4.2).
- **2.2. Cây quyết định (C4.5 / J48):** Entropy $H(D)$, Độ lợi thông tin $G(D, A)$, tìm ngưỡng rời rạc hóa cho biến liên tục (ví dụ `Leukocytes <= 11030`), cắt tỉa cây (Pruning) theo nguyên lý Occam's razor, xử lý giá trị thiếu `?` (Mục 8.4).
- **2.3. k-Láng giềng gần nhất (kNN):** Cơ chế học lười (lazy learning), khoảng cách Euclid, vai trò chuẩn hóa dữ liệu và tham số $k$ làm mượt ranh giới phân loại (Mục 8.3).
- **2.4. Mạng Neural nhiều lớp (MLP) & Thuật toán RProp:** Từ Perceptron tuyến tính đến mạng nhiều lớp dùng hàm kích hoạt Sigmoid; Lan truyền ngược (Backpropagation) và cải tiến RProp giúp hội tụ nhanh, ổn định (Mục 9.1, 9.5).
- **2.5. Kiểm chứng chéo & Các độ đo đánh giá:** Cross-validation, Bias-Variance Tradeoff (Mục 8.5), Ma trận nhầm lẫn, Độ nhạy (Sensitivity), Độ đặc hiệu (Specificity), Đường cong ROC và AUC (Mục 7.3.6).

---

## Chương 3: Phân tích dữ liệu và Quy trình thực nghiệm
- **3.1. Mô tả bộ dữ liệu LEXMED:** 15 thuộc tính lâm sàng và nhãn `Appendicitis` (Bảng 8.2), kích thước tập Train/Test.
  - *Chèn bảng:* `results/tables/descriptive_stats.csv`
  - *Chèn hình:* `results/figures/class_distribution.png`
- **3.2. Phân tích tương quan:**
  - *Chèn bảng/hình:* `results/tables/correlation_matrix.csv` và `results/figures/correlation_heatmap.png`
  - Nhận xét nhóm triệu chứng tương quan mạnh nhất (`Leukocytes`, `Rebound_tenderness`, `Local_guarding`, `Pain_on_tapping`) và các cặp biến tương quan lẫn nhau.
- **3.3. Tiền xử lý dữ liệu:**
  - Xử lý giá trị thiếu `?` (so sánh cách xử lý của C4.5 với lọc dòng cho kNN/RProp/Least Squares).
  - Chuẩn hóa Min-Max về `[0, 1]` (fit trên Train, transform lên Test để tránh data leakage).
- **3.4. Quy trình huấn luyện và tối ưu tham số:**
  - Least Squares: Quét ngưỡng $\Theta$ → *Chèn hình:* `results/figures/least_squares_threshold.png`
  - Cây quyết định: So sánh trước/sau cắt tỉa → *Chèn hình:* `results/figures/dt_pruning_curve.png`, `results/figures/decision_tree_pruned.png`
  - kNN: Cross-validation tìm $k$, so sánh có/không chuẩn hóa → *Chèn hình:* `results/figures/knn_cv_comparison.png`
  - RProp MLP: Cross-validation chọn số neuron ẩn, theo dõi hội tụ → *Chèn hình:* `results/figures/rprop_hidden_cv.png`, `results/figures/rprop_learning_curve.png`

---

## Chương 4: Kết quả thực nghiệm và Thảo luận
- **4.1. Bảng tổng hợp so sánh các mô hình trên tập kiểm thử:**
  - *Chèn bảng:* `results/tables/model_comparison.csv`
  - Đối chiếu với mốc trong sách (J48 ~76,49%, RProp ~78,09%).
- **4.2. Phân tích Ma trận nhầm lẫn (Góc độ lâm sàng):**
  - *Chèn hình:* `results/figures/confusion_matrices.png`
  - Phân tích riêng Dương tính giả (FP — mổ nhầm) và Âm tính giả (FN — bỏ sót ca bệnh).
- **4.3. So sánh Đường cong ROC và chỉ số AUC:**
  - *Chèn hình:* `results/figures/roc_comparison.png`
- **4.4. Thảo luận ưu – nhược điểm thực tế:**
  - Khả năng diễn giải (Cây quyết định sinh luật `if-then-else` trong `results/models/decision_tree_rules.txt` minh bạch cho bác sĩ) vs độ chính xác cao hơn nhưng dạng "hộp đen" của RProp MLP; tốc độ dự đoán của kNN (lazy learning).

---

## Chương 5: Kết luận và Hướng phát triển
- **5.1. Kết luận:** Tổng kết mô hình phù hợp nhất tùy mục tiêu ứng dụng (sàng lọc ưu tiên độ nhạy cao hay công cụ giải thích cho bác sĩ).
- **5.2. Hướng phát triển — Tích hợp Ma trận chi phí (Cost Matrix):**
  - *Chèn hình:* `results/figures/cost_matrix_analysis.png`
  - Giải thích cơ chế tối ưu quyết định theo rủi ro thực tế $\begin{pmatrix} 0 & k \\ 1 & 0 \end{pmatrix}$ (Mục 7.3.5) thay vì ngưỡng mặc định 0.5.

---

## Tài liệu tham khảo
1. Ertel, W. (2017). *Introduction to Artificial Intelligence* (2nd ed.). Springer International Publishing.
2. Schramm, M., & Ertel, W. (2000). Reasoning with Probabilities and Maximum Entropy: The System PIT and its Application in LEXMED.
3. Riedmiller, M., & Braun, H. (1993). A direct adaptive method for faster backpropagation learning: The RPROP algorithm. *IEEE ICNN*.
4. Quinlan, J. R. (1993). *C4.5: Programs for Machine Learning*. Morgan Kaufmann.
