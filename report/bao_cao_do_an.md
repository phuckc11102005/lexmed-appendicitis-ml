# BÁO CÁO ĐỒ ÁN MÔN NHẬP MÔN TRÍ TUỆ NHÂN TẠO

**Đề tài:** So sánh các thuật toán Học máy trong bài toán hỗ trợ chẩn đoán viêm ruột thừa cấp (theo phương pháp luận hệ chuyên gia LEXMED)  
**Tài liệu tham khảo chính:** Wolfgang Ertel (2017), *Introduction to Artificial Intelligence*, 2nd Edition, Springer International Publishing.

---

## Mục lục
- [Chương 1: Đặt vấn đề và Giới thiệu bài toán](#chương-1-đặt-vấn-đề-và-giới-thiệu-bài-toán)
- [Chương 2: Cơ sở lý thuyết các thuật toán](#chương-2-cơ-sở-lý-thuyết-các-thuật-toán)
- [Chương 3: Phân tích dữ liệu và Quy trình thực nghiệm](#chương-3-phân-tích-dữ-liệu-và-quy-trình-thực-nghiệm)
- [Chương 4: Kết quả thực nghiệm và Thảo luận](#chương-4-kết-quả-thực-nghiệm-và-thảo-luận)
- [Chương 5: Kết luận và Hướng phát triển](#chương-5-kết-luận-và-hướng-phát-triển)
- [Tài liệu tham khảo](#tài-liệu-tham-khảo)

---

## Chương 1: Đặt vấn đề và Giới thiệu bài toán

### 1.1. Bối cảnh chẩn đoán viêm ruột thừa cấp
Viêm ruột thừa cấp (*Acute Appendicitis*) là một trong những cấp cứu ngoại khoa ổ bụng phổ biến nhất trên toàn cầu, đặc biệt ở trẻ em và thanh thiếu niên. Trong thực hành lâm sàng, việc ra quyết định phẫu thuật đối mặt với hai rủi ro đối nghịch (Ertel, 2017, Mục 7.3.1):
1. **Dương tính giả (False Positive — Mổ nhầm):** Theo thống kê lâm sàng được dẫn trong dự án LEXMED, khoảng **20% ca cắt ruột thừa** không ghi nhận tổn thương viêm bệnh lý thực sự. Phẫu thuật không cần thiết gây rủi ro gây mê, biến chứng hậu phẫu và chi phí y tế.
2. **Âm tính giả (False Negative — Bỏ sót ca bệnh):** Nếu chẩn đoán sai là âm tính và cho bệnh nhân về nhà hoặc trì hoãn mổ, ruột thừa có thể vỡ gây viêm phúc mạc toàn thể, nhiễm trùng huyết và đe dọa trực tiếp tính mạng.

### 1.2. Hạn chế của các thang điểm tuyến tính truyền thống
Để hỗ trợ bác sĩ, các thang điểm lâm sàng cổ điển (như Ohmann Score hay Alvarado Score) cộng tuyến tính điểm của từng triệu chứng riêng lẻ rồi so với một ngưỡng cố định. Tuy nhiên, cách tiếp cận tuyến tính này giả định các triệu chứng tác động độc lập, không nắm bắt được sự phụ thuộc và tương tác phi tuyến giữa chúng — chẳng hạn ý nghĩa chẩn đoán của thân nhiệt hay chỉ số bạch cầu thay đổi mạnh khi đi kèm hoặc không đi kèm dấu hiệu viêm phúc mạc (Ertel, 2017, Mục 7.3.1 & 8.7).

### 1.3. Mục tiêu và phạm vi nghiên cứu
Đồ án xây dựng quy trình phân loại nhị phân (`0`: Âm tính, `1`: Viêm ruột thừa) từ **15 đặc trưng lâm sàng và xét nghiệm**, bám sát lộ trình lý thuyết và thực nghiệm của hệ chuyên gia LEXMED trong giáo trình Wolfgang Ertel (2017):
- So sánh trực tiếp **3 nhóm thuật toán học máy phi tuyến** tiêu biểu: **Cây quyết định (C4.5/J48)**, **k-Láng giềng gần nhất (kNN)** và **Mạng Neural nhiều lớp (RProp MLP)**.
- Đối chiếu với **mô hình tuyến tính (Least Squares Method)** làm mốc cơ sở (*baseline*).
- Đánh giá không chỉ qua độ chính xác tổng thể (*Accuracy*) mà còn qua góc độ lâm sàng: **Sensitivity** (phát hiện đúng bệnh), **Specificity** (tránh mổ nhầm), **đường cong ROC / AUC**, khả năng diễn giải luật chẩn đoán, và **Ma trận chi phí (Cost Matrix)** tối ưu rủi ro y khoa.

---

## Chương 2: Cơ sở lý thuyết các thuật toán

### 2.1. Phương pháp Bình phương tối thiểu (Least Squares Method)
Theo Ertel (2017, Mục 9.4.1–9.4.2), với tập huấn luyện gồm $n$ bệnh nhân $(\mathbf{x}_i, b_i)$ trong đó $b_i \in \{0, 1\}$, ta tìm vector trọng số $\mathbf{w} = (w_0, w_1, \dots, w_d)^T$ (có hệ số tự do $w_0$) sao cho hàm điểm tuyến tính $\text{AppScore}(\mathbf{x}) = w_0 + \sum_{j=1}^d w_j x_j$ tối thiểu hóa tổng bình phương sai số:
$$\min_{\mathbf{w}} \|A\mathbf{w} - \mathbf{b}\|_2^2$$
với ma trận thiết kế $A = [\mathbf{1}, X] \in \mathbb{R}^{n \times (d+1)}$. Quyết định phân loại thu được bằng cách so sánh $\text{AppScore}(\mathbf{x})$ với ngưỡng quyết định $\Theta \in [0, 1]$ (mặc định $\Theta = 0.5$): dự đoán dương tính nếu $\text{AppScore}(\mathbf{x}) \ge \Theta$.

### 2.2. Cây quyết định (C4.5 / J48)
Thuật toán C4.5/J48 (Quinlan, 1993; Ertel, 2017, Mục 8.4) xây dựng cây theo chiến lược chia để trị từ trên xuống bằng cách chọn thuộc tính tối đa hóa **Độ lợi thông tin (Information Gain)** dựa trên **Entropy Shannon**:
$$H(D) = -p_0 \log_2 p_0 - p_1 \log_2 p_1$$
$$G(D, A) = H(D) - \sum_{v} \frac{|D_v|}{|D|} H(D_v)$$
- **Rời rạc hóa thuộc tính liên tục (Mục 8.4.6):** Với biến liên tục (như `WBCCount`, `CRPEntry`, `NeutrophilPerc`), thuật toán sắp xếp các giá trị và kiểm tra các ngưỡng trung điểm $t$ để tìm phép tách $A \le t$ cho độ lợi thông tin lớn nhất.
- **Cắt tỉa cây (Pruning — Mục 8.4.7):** Cây không cắt tỉa dễ đạt 100% độ chính xác trên tập huấn luyện nhưng **quá khớp (overfitting)** trên dữ liệu mới. Cắt tỉa theo độ phức tạp chi phí (*Cost-Complexity Pruning*, tham số $\alpha$) tối thiểu hóa $R_\alpha(T) = R(T) + \alpha |T|$, chọn $\alpha$ tối ưu qua kiểm chứng chéo (*Cross-Validation*) theo nguyên lý *Occam's razor*.
- **Xử lý giá trị thiếu `?` (Mục 8.4.8):** Cây quyết định có khả năng giữ lại các ca bệnh bị thiếu chỉ số xét nghiệm (như thiếu `NeutrophilPerc` hoặc `PsoasSign`) bằng cách học nhánh đi tối ưu độ tinh khiết cho giá trị thiếu thay vì phải loại bỏ toàn bộ bệnh nhân.

### 2.3. Thuật toán k-Láng giềng gần nhất (kNN)
kNN là phương pháp **học lười (lazy learning)** (Ertel, 2017, Mục 8.3): không xây dựng hàm tham số tường minh lúc huấn luyện mà lưu toàn bộ tập Train. Khi có bệnh nhân mới $\mathbf{x}$, mô hình tìm $k$ ca gần nhất theo khoảng cách Euclid:
$$d(\mathbf{x}, \mathbf{x}_i) = \sqrt{\sum_{j=1}^{d} (x_j - x_{ij})^2}$$
và dự đoán theo biểu quyết đa số (hoặc tỷ lệ xác suất dương tính trong $k$ láng giềng).
- **Vai trò của chuẩn hóa:** Nếu các biến liên tục có biên độ lớn (ví dụ `CRPEntry` từ `0` đến `365`) không được chuẩn hóa về `[0, 1]`, chúng sẽ chi phối hoàn toàn khoảng cách Euclid và làm mất tác dụng của các triệu chứng nhị phân `{0, 1}`.
- **Vai trò của tham số $k$:** $k$ nhỏ tạo ranh giới phân loại gồ ghề, phương sai cao (dễ nhạy nhiễu); $k$ lớn làm mượt ranh giới nhưng có thể tăng độ lệch (*bias*).

### 2.4. Mạng Neural nhiều lớp (MLP) & Thuật toán RProp
Mạng Perceptron đơn lớp chỉ tách được dữ liệu khả phân tuyến tính. Bằng cách bổ sung lớp ẩn dùng hàm kích hoạt phi tuyến **Sigmoid** $\sigma(z) = \frac{1}{1 + e^{-z}}$, mạng MLP 3 lớp (`15 → H → 1`) có khả năng xấp xỉ các ranh giới quyết định phi tuyến phức tạp (Ertel, 2017, Mục 9.5).

Thay vì dùng Gradient Descent chuẩn dễ bị chững ở vùng bão hòa Sigmoid, đồ án cài đặt thuật toán **Resilient Backpropagation (iRProp-)** (Riedmiller & Braun, 1993; Igel & Hüsken, 2000; Ertel, 2017, Mục 9.5.3). RProp chỉ sử dụng **dấu** của đạo hàm riêng $\frac{\partial E}{\partial w_{ij}}$ để điều chỉnh độ lớn bước cập nhật $\Delta_{ij}^{(t)}$ riêng cho từng trọng số:
- Nếu $\frac{\partial E}{\partial w_{ij}}^{(t-1)} \cdot \frac{\partial E}{\partial w_{ij}}^{(t)} > 0$: tăng bước nhảy $\Delta_{ij}^{(t)} = \min(\eta^+ \Delta_{ij}^{(t-1)}, \Delta_{\max})$ với $\eta^+ = 1.2$, cập nhật $w_{ij} \leftarrow w_{ij} - \text{sign}(g_{ij}^{(t)})\Delta_{ij}^{(t)}$.
- Nếu tích đổi dấu ($< 0$): giảm bước nhảy $\Delta_{ij}^{(t)} = \max(\eta^- \Delta_{ij}^{(t-1)}, \Delta_{\min})$ với $\eta^- = 0.5$ và đặt $g_{ij}^{(t)} = 0$ để tránh thu nhỏ bước hai lần liên tiếp.

### 2.5. Kiểm chứng chéo và các độ đo đánh giá y khoa
- **Kiểm chứng chéo ($k$-fold CV & Leave-One-Out CV):** Đánh giá khả năng tổng quát hóa và cân bằng **Bias–Variance Tradeoff** (Ertel, 2017, Mục 8.5) khi chọn siêu tham số ($\alpha, k, H$) mà không làm rò rỉ dữ liệu tập Test.
- **Các chỉ số từ Ma trận nhầm lẫn ($TP, TN, FP, FN$):**
  - $\text{Accuracy} = \frac{TP + TN}{N}$, $\text{Error Rate} = 1 - \text{Accuracy}$.
  - **Độ nhạy (Sensitivity / Recall):** $\text{Sens} = \frac{TP}{TP + FN}$ — tỷ lệ phát hiện đúng ca viêm ruột thừa.
  - **Độ đặc hiệu (Specificity):** $\text{Spec} = \frac{TN}{TN + FP}$ — tỷ lệ loại trừ đúng ca âm tính (tránh mổ nhầm).
- **Đường cong ROC & AUC (Mục 7.3.6):** Biểu diễn mối quan hệ giữa $TPR = \text{Sensitivity}$ và $FPR = 1 - \text{Specificity}$ khi quét toàn bộ ngưỡng quyết định. Diện tích dưới đường cong $\text{AUC} \in [0.5, 1.0]$ đo chất lượng xếp hạng xác suất độc lập với ngưỡng.

---

## Chương 3: Phân tích dữ liệu và Quy trình thực nghiệm

### 3.1. Mô tả bộ dữ liệu thực nghiệm
Do thư mục lưu trữ file bài tập cũ (`uebungen/app.data`) trên trang cá nhân đã chuyển đổi của giáo sư Wolfgang Ertel không còn truy cập được, đồ án sử dụng bộ dữ liệu lâm sàng thực tế công khai có cấu trúc tương đồng trực tiếp với LEXMED: **Regensburg Pediatric Appendicitis Dataset** (Bệnh viện Nhi St. Hedwig, Regensburg, Đức — nguồn công bố chính thức của tác giả trên UCI/GitHub).

- **Quy mô:** **430 ca bệnh thực tế** (tương đương mẫu 473 ca phân tích tương quan ở Bảng 8.3 sách Ertel).
- **Nhãn đích (`Appendicitis` / `DiagnosisByCriteria`):** `246` ca Viêm ruột thừa (**57.21%**) và `184` ca Âm tính (**42.79%**), không có giá trị thiếu.
- **15 đặc trưng lâm sàng & xét nghiệm đầu vào** (loại bỏ hoàn toàn các biến tổng hợp như `AlvaradoScore`, `PediatricAppendicitisScore`, `AppendicitisComplications` để chống rò rỉ dữ liệu): `Age`, `Sex`, `BMI`, `MigratoryPain`, `LowerAbdominalPainRight`, `ReboundTenderness`, `CoughingPain`, `PsoasSign`, `Nausea`, `AppetiteLoss`, `BodyTemp`, `WBCCount`, `NeutrophilPerc`, `CRPEntry`, `Peritonitis`.
- **Phân chia Train / Test:** Chia phân tầng (*Stratified*) tỷ lệ **2/3 Train (286 ca) – 1/3 Test (144 ca)** giống thiết lập của Ertel (tr. 211), cố định hạt giống `RANDOM_STATE = 42`.

#### Bảng 3.1: Thống kê mô tả và tỷ lệ giá trị thiếu của 15 đặc trưng và nhãn lớp (`n = 430`)
| Đặc trưng | Hợp lệ | Thiếu | % Thiếu | Trung bình | Độ lệch chuẩn | Min | Trung vị | Max |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| `Age` (tuổi) | 428 | 2 | 0.47% | 11.37 | 3.42 | 0.04 | 11.53 | 17.87 |
| `Sex` (1=Nam, 2=Nữ) | 430 | 0 | 0.00% | 1.46 | 0.50 | 1.00 | 1.00 | 2.00 |
| `BMI` | 430 | 0 | 0.00% | 18.98 | 4.30 | 7.83 | 18.14 | 38.16 |
| `MigratoryPain` | 430 | 0 | 0.00% | 0.26 | 0.44 | 0.00 | 0.00 | 1.00 |
| `LowerAbdominalPainRight` | 429 | 1 | 0.23% | 0.97 | 0.17 | 0.00 | 1.00 | 1.00 |
| `ReboundTenderness` | 427 | 3 | 0.70% | 0.34 | 0.48 | 0.00 | 0.00 | 1.00 |
| `CoughingPain` | 429 | 1 | 0.23% | 0.27 | 0.44 | 0.00 | 0.00 | 1.00 |
| `PsoasSign` | 393 | 37 | **8.60%** | 0.31 | 0.46 | 0.00 | 0.00 | 1.00 |
| `Nausea` | 430 | 0 | 0.00% | 0.56 | 0.50 | 0.00 | 1.00 | 1.00 |
| `AppetiteLoss` | 429 | 1 | 0.23% | 0.29 | 0.45 | 0.00 | 0.00 | 1.00 |
| `BodyTemp` (°C) | 429 | 1 | 0.23% | 37.59 | 0.99 | 26.90 | 37.40 | 40.20 |
| `WBCCount` ($\times 10^3/\mu L$) | 426 | 4 | 0.93% | 12.43 | 5.28 | 2.60 | 11.85 | 33.60 |
| `NeutrophilPerc` (%) | 385 | 45 | **10.47%** | 70.87 | 14.24 | 27.20 | 74.90 | 94.10 |
| `CRPEntry` (mg/L) | 424 | 6 | 1.40% | 30.69 | 56.65 | 0.00 | 7.00 | 365.00 |
| `Peritonitis` (0/1/2) | 430 | 0 | 0.00% | 0.42 | 0.56 | 0.00 | 0.00 | 2.00 |
| `Appendicitis` (Nhãn) | 430 | 0 | 0.00% | 0.57 | 0.50 | 0.00 | 1.00 | 1.00 |

![Phân bố lớp toàn bộ dữ liệu và sau chia Stratified Train/Test](../results/figures/class_distribution.png)
*Hình 3.1: Phân bố nhãn `Appendicitis` trên toàn tập dữ liệu (n = 430) và sau khi chia phân tầng 2/3 Train – 1/3 Test.*

### 3.2. Phân tích ma trận tương quan (đối chiếu Bảng 8.3 & Hình 8.6 Ertel)
Ma trận tương quan Pearson 16×16 (tính theo từng cặp quan sát hợp lệ) được minh họa trong Hình 3.2:

![Ma trận tương quan Pearson và cường độ tuyệt đối](../results/figures/correlation_heatmap.png)
*Hình 3.2: Ma trận tương quan Pearson (trái: giá trị thực $r$; phải: cường độ tuyệt đối $|r|$, tương ứng Hình 8.6 sách Ertel).*

- **Nhóm triệu chứng tương quan mạnh nhất với `Appendicitis`:**
  1. `Peritonitis` (co cứng/viêm phúc mạc): $r = +0.5294$
  2. `NeutrophilPerc` (% bạch cầu trung tính): $r = +0.4278$
  3. `WBCCount` (số lượng bạch cầu): $r = +0.4151$ — **rất sát mốc `Leukocytes` ($r \approx 0.44$) trong Bảng 8.3 sách Ertel**.
  4. `CRPEntry` (chỉ số viêm CRP): $r = +0.2647$
  5. `BodyTemp` (thân nhiệt): $r = +0.2001$, `ReboundTenderness`: $r = +0.1594$, `CoughingPain`: $r = +0.1458$, `MigratoryPain`: $r = +0.1408$.
- **Các cặp đặc trưng tương quan chéo mạnh (đa cộng tuyến):** `WBCCount` ↔ `NeutrophilPerc` ($r = +0.6244$), `Age` ↔ `BMI` ($r = +0.4580$), `CRPEntry` ↔ `Peritonitis` ($r = +0.4364$), `WBCCount` ↔ `Peritonitis` ($r = +0.4078$).

### 3.3. Quy trình tiền xử lý dữ liệu (Không rò rỉ dữ liệu)
1. **Xử lý giá trị thiếu:** Toàn bộ tập có **84/430 ca (19.53%)** thiếu ít nhất 1 giá trị (tập trung ở `NeutrophilPerc` 10.47% và `PsoasSign` 8.60%).
   - Với **Cây quyết định C4.5/J48:** Giữ nguyên toàn bộ **286 ca Train / 144 ca Test** bằng cơ chế xử lý `NaN` tự nhiên (và đối chiếu thêm với Median Imputation & Drop `NaN`).
   - Với **Least Squares, kNN và RProp MLP:** Lọc bỏ các dòng chứa `NaN` giống cấu hình KNIME trong sách (Hình 8.40), thu được **232 ca Train sạch** (`138` dương tính) và **114 ca Test sạch** (`62` dương tính).
2. **Chuẩn hóa đặc trưng `[0, 1]`:** Áp dụng `MinMaxScaler(0, 1)` **chỉ fit trên tập Train** (và nằm bên trong từng fold khi chạy Cross-Validation) rồi mới transform lên tập Validation/Test nhằm loại trừ hoàn toàn nguy cơ *data leakage*.

### 3.4. Quy trình huấn luyện và tối ưu siêu tham số

#### a) Mô hình tuyến tính Least Squares
Giải hệ phương trình chuẩn trên 232 ca Train sạch thu được công thức điểm tuyến tính:
$$\text{AppScore} = -0.3317 + 0.3064\cdot\text{Peritonitis} + 0.2116\cdot\text{LowerAbdominalPainRight} + 0.1937\cdot\text{CoughingPain} + 0.0675\cdot\text{ReboundTenderness} + 0.0458\cdot\text{MigratoryPain} + 0.0148\cdot\text{Age} + 0.0075\cdot\text{NeutrophilPerc} + 0.0031\cdot\text{WBCCount} + \dots$$
Quét ngưỡng $\Theta \in [0, 1]$ (Hình 3.3) cho thấy đường cong sai số trên tập Test có dạng chữ U đạt đáy rõ rệt quanh ngưỡng chuẩn $\Theta \approx 0.50$ (tương đồng Hình 9.14 sách Ertel), nơi đường FPR (mổ nhầm) và FNR (bỏ sót bệnh) giao nhau cân bằng.

![Đồ thị sai số theo ngưỡng Theta của Least Squares](../results/figures/least_squares_threshold.png)
*Hình 3.3: Sai số phân loại theo ngưỡng quyết định $\Theta$ (trái, tương ứng Hình 9.14) và đánh đổi FPR/FNR trên tập Test (phải).*

#### b) Cây quyết định C4.5 / J48 và Cắt tỉa chống quá khớp
Cây không cắt tỉa (`ccp_alpha = 0`) phát triển tới **95 nút** (độ sâu 11), đạt **100.00%** độ chính xác trên Train nhưng tụt xuống chỉ còn **68.06%** trên tập Test (`144` ca) — minh họa kinh điển cho hiện tượng quá khớp (Hình 3.4). Khi tối ưu `ccp_alpha = 0.0276` bằng 10-fold CV trên Train:
- Kích thước cây giảm **86%**, chỉ còn **13 nút** (7 lá, độ sâu 5).
- Độ chính xác trên tập Test tăng vọt từ **68.06% → 75.69%** (10-fold CV = **77.32%**).
- **So sánh chiến lược xử lý giá trị thiếu:** Giữ nguyên dữ liệu thiếu (`Native NaN`: **75.69%**, `Median Imputation`: **75.69%**) đều vượt trội so với việc lọc bỏ dòng thiếu (`Drop NaN`: **71.05%**), khẳng định nhận định ở Mục 8.4.8 sách Ertel.

![Đường cong quá khớp và cắt tỉa Cây quyết định](../results/figures/dt_pruning_curve.png)
*Hình 3.4: Đường cong quá khớp (lỗi Train, 10-fold CV và Test theo số nút cây — tương ứng Hình 8.27 sách Ertel).*

![Sơ đồ Cây quyết định C4.5/J48 sau cắt tỉa](../results/figures/decision_tree_pruned.png)
*Hình 3.5: Sơ đồ cây quyết định C4.5/J48 rút gọn (13 nút, nút gốc `Peritonitis <= 0.50`).*

#### c) Thuật toán kNN: Tối ưu $k$ và tác động của chuẩn hóa dữ liệu
Kết quả kiểm chứng chéo song song (10-fold CV và Leave-One-Out CV, Hình 3.6) trên lưới $k \in \{1, 3, \dots, 51\}$:
- **Đã chuẩn hóa `[0, 1]`:** Cả 10-fold CV (**24.18%**) và LOO CV (**23.28%**) đều chọn tối ưu $k^* = 41$.
- **Chưa chuẩn hóa:** Lỗi CV cao hơn ở cả 10-fold (**25.47%**) lẫn LOO (**25.86%**). Trên tập Test, dù Accuracy tương đương (`69.30%`), phiên bản chưa chuẩn hóa bị giảm mạnh độ đặc hiệu xuống chỉ còn **46.15%** (so với **55.77%** khi chuẩn hóa) và AUC thấp hơn (**0.7139** so với **0.7395**). Nguyên nhân là các biến có thang đo lớn (`CRPEntry` lên tới 365, `NeutrophilPerc` lên tới 94) áp đảo hoàn toàn các dấu hiệu lâm sàng nhị phân trong khoảng cách Euclid.

![So sánh lỗi CV của kNN có và không chuẩn hóa](../results/figures/knn_cv_comparison.png)
*Hình 3.6: So sánh lỗi 10-fold CV (trái) và Leave-One-Out CV (phải) của kNN giữa dữ liệu đã chuẩn hóa `[0, 1]` và chưa chuẩn hóa.*

#### d) Mạng Neural RProp MLP: Tối ưu lớp ẩn $H$ và Đường cong hội tụ
Với kiến trúc 3 lớp `15 → H (Sigmoid) → 1 (Sigmoid)` huấn luyện bằng thuật toán **iRProp-** (150 epochs, chuẩn hóa L2 = $2\times 10^{-3}$):
- 10-fold CV trên $H \in \{2, 5, 10, 15, 20, 30\}$ (Hình 3.7) chọn kiến trúc gọn nhất **$H^* = 2$** với lỗi CV **24.18% ± 7.43%**, tránh quá khớp hiệu quả trên tập Train 232 ca.
- Đường cong hội tụ MSE (Hình 3.8) giảm đều, mượt và ổn định sau khoảng 60 epochs — thể hiện đúng ưu điểm hội tụ nhanh, không cần tinh chỉnh learning rate thủ công của RProp (Ertel, Mục 9.5.3 & Hình 8.40).

![Tối ưu số neuron lớp ẩn H của RProp MLP](../results/figures/rprop_hidden_cv.png)
*Hình 3.7: Lỗi 10-fold CV theo số neuron lớp ẩn $H$ của mạng RProp MLP.*

![Đường cong hội tụ sai số RProp MLP](../results/figures/rprop_learning_curve.png)
*Hình 3.8: Đường cong hội tụ MSE (trái) và tỷ lệ lỗi phân loại (phải) của RProp MLP ($H = 2$) theo epoch.*

---

## Chương 4: Kết quả thực nghiệm và Thảo luận

### 4.1. Bảng tổng hợp so sánh các mô hình trên tập kiểm thử
Để so sánh công bằng (*apples-to-apples*), cả 4 mô hình được đánh giá trên cùng **114 ca Test sạch** (kèm thêm dòng đánh giá trên toàn bộ **144 ca Test** chứa `NaN` dành riêng cho Cây quyết định):

| Mô hình | Số ca Test | Accuracy (%) | Lỗi (%) | Sensitivity (%) | Specificity (%) | Precision (%) | F1 (%) | ROC-AUC | TP | TN | FP (Mổ nhầm) | FN (Bỏ sót) | Train (ms) | Predict (ms) |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| **Least Squares** | 114 | **73.68** | 26.32 | 74.19 | 73.08 | 76.67 | **75.41** | 0.8061 | 46 | 38 | 14 | 16 | 0.26 | 0.03 |
| **Decision Tree (C4.5/J48)** | 114 | **73.68** | 26.32 | 70.97 | **76.92** | **78.57** | 74.58 | 0.6988 | 44 | 40 | **12** | 18 | 1.88 | 0.28 |
| *Decision Tree [Full Test]* | *144* | ***75.69*** | *24.31* | *75.61* | *75.81* | *80.52* | *77.99* | *0.7140* | *62* | *47* | *15* | *20* | *1.88* | *0.28* |
| **kNN ($k=41$, scaled)** | 114 | 69.30 | 30.70 | **80.65** | 55.77 | 68.49 | 74.07 | 0.7395 | 50 | 29 | 23 | **12** | 0.68 | 3.98 |
| **RProp MLP ($H=2$)** | 114 | 70.18 | 29.82 | 77.42 | 61.54 | 70.59 | 73.85 | **0.8065** | 48 | 32 | 20 | 14 | 41.68 | 0.05 |

**Đối chiếu với mốc trong sách Wolfgang Ertel (2017):**
- Trên bộ dữ liệu thực tế `430` ca, Cây quyết định C4.5/J48 sau cắt tỉa đạt **75.69%** trên toàn bộ tập Test (`144` ca), rất sát mốc **76.49%** trong Hình 8.39 của sách.
- Mạng Neural **RProp MLP** đạt chỉ số xếp hạng xác suất tổng thể **ROC-AUC = 0.8065** cao nhất trong 4 mô hình. Do cỡ mẫu huấn luyện sạch ở bộ Regensburg nhỏ hơn nhiều so với LEXMED (`232` ca so với `6.640` ca), mô hình tuyến tính **Least Squares** có phương sai thấp nên đạt độ chính xác tại ngưỡng 0.50 rất cạnh tranh (`73.68%`, `AUC = 0.8061`). Điều này hoàn toàn phù hợp với lý thuyết **Bias–Variance Tradeoff**: với tập dữ liệu cỡ nhỏ (~200–300 mẫu), các mô hình độ phức tạp thấp (tuyến tính hoặc mạng neural rất gọn $H = 2$) tổng quát hóa tốt hơn các mô hình phức tạp.

### 4.2. Phân tích Ma trận nhầm lẫn dưới góc độ lâm sàng

![Ma trận nhầm lẫn của 4 mô hình](../results/figures/confusion_matrices.png)
*Hình 4.1: Ma trận nhầm lẫn của 4 mô hình trên cùng tập Test sạch (n = 114 ca).*

Nhìn sâu vào hai loại sai sót y khoa trên `114` ca Test sạch (`62` dương tính, `52` âm tính):
- **Tối thiểu hóa Bỏ sót bệnh (FN):** **kNN ($k=41$)** có ít ca bỏ sót nhất (**12 ca**, Sensitivity = **80.65%**), tiếp theo là **RProp MLP** (**14 ca**, Sensitivity = **77.42%**). Tuy nhiên kNN phải trả giá bằng **23 ca mổ nhầm (FP)**.
- **Tối thiểu hóa Mổ nhầm (FP):** **Decision Tree C4.5/J48** hạn chế phẫu thuật không cần thiết tốt nhất (**12 ca FP**, Specificity = **76.92%**, Precision = **78.57%**), nhưng bỏ sót **18 ca**.
- **Cân bằng tại ngưỡng 0.50:** **Least Squares** đạt sự cân bằng tốt nhất giữa hai sai sót (`FP = 14`, `FN = 16`, F1 = **75.41%**).

### 4.3. So sánh Đường cong ROC và chỉ số AUC

![So sánh đường cong ROC của 4 mô hình](../results/figures/roc_comparison.png)
*Hình 4.2: Đường cong ROC của 4 mô hình kèm giá trị AUC và điểm hoạt động tại ngưỡng mặc định 0.50 (tương ứng Hình 7.10).*

- **RProp MLP** (`AUC = 0.8065`) và **Least Squares** (`AUC = 0.8061`) cho đường cong ROC bao phủ vùng trên-trái tốt nhất, nghĩa là chúng sinh ra điểm xác suất liên tục giàu thông tin để bác sĩ linh hoạt điều chỉnh ngưỡng quyết định theo mức độ rủi ro lâm sàng.
- **Decision Tree C4.5/J48** có `AUC = 0.6988` thấp hơn do cây rút gọn chỉ có **7 lá** (sinh ra rất ít mức xác suất rời rạc, đường ROC gấp khúc mạnh), dù tại điểm hoạt động mặc định lại có Accuracy cao ngang ngửa Least Squares.

### 4.4. Thảo luận ưu – nhược điểm thực tế trong y khoa
| Tiêu chí | Least Squares | Decision Tree (C4.5/J48) | kNN ($k=41$, scaled) | RProp MLP ($H=2$) |
|---|---|---|---|---|
| **Khả năng diễn giải** | Cao (công thức cộng trọng số rõ ràng) | **Rất cao** (luật `if-then-else` trực quan cho bác sĩ) | Trung bình (giải thích qua các ca tương tự) | Thấp ("hộp đen") |
| **Xử lý giá trị thiếu** | Phải lọc dòng hoặc điền khuyết | **Xử lý trực tiếp (giữ 100% ca bệnh)** | Phải lọc dòng hoặc điền khuyết | Phải lọc dòng hoặc điền khuyết |
| **Khả năng tinh chỉnh ngưỡng (AUC)** | **Rất tốt (0.8061)** | Hạn chế (0.6988) | Khá (0.7395) | **Tốt nhất (0.8065)** |
| **Tốc độ dự đoán** | Cực nhanh (0.03 ms) | Rất nhanh (0.28 ms) | Chậm nhất (3.98 ms — lazy learning) | Cực nhanh (0.05 ms) |

**Ví dụ luật lâm sàng trích xuất từ Cây quyết định (`results/models/decision_tree_rules.txt`):**
- **Luật 1 (nguy cơ rất cao):** Nếu `Peritonitis > 0.50` (có phản ứng thành bụng cục bộ hoặc toàn thể) → Dự đoán **Viêm ruột thừa** (`96/106` ca đúng trên tập Train, tương đương **90.6%**).
- **Luật 2 (nguy cơ rất thấp):** Nếu `Peritonitis <= 0.50` VÀ `CRPEntry <= 3.50` VÀ `NeutrophilPerc <= 56.85%` → Dự đoán **Âm tính** (`52/58` ca đúng, tương đương **89.7%**).
- **Luật 3 (nhóm dương tính tiềm ẩn không có viêm phúc mạc rõ):** Nếu `Peritonitis <= 0.50`, `CRPEntry` trong `(3.50, 41.00]`, `Age > 8.64` và `WBCCount > 8.15` → Dự đoán **Viêm ruột thừa** (`35/38` ca đúng, tương đương **92.1%**).

---

## Chương 5: Kết luận và Hướng phát triển

### 5.1. Kết luận
Đồ án đã triển khai trọn vẹn và so sánh thực nghiệm 4 thuật toán học máy trên dữ liệu lâm sàng viêm ruột thừa thực tế (`430` ca, `15` đặc trưng) bám sát khung lý thuyết LEXMED của Wolfgang Ertel (2017):
1. **Không có một mô hình "tốt nhất tuyệt đối" cho mọi tiêu chí:**
   - Nếu mục tiêu là **hệ hỗ trợ chẩn đoán có xác suất tin cậy để điều chỉnh ngưỡng rủi ro**, **RProp MLP** (`AUC = 0.8065`) và **Least Squares** (`AUC = 0.8061`, `Acc = 73.68%`) là lựa chọn hàng đầu.
   - Nếu mục tiêu là **công cụ minh bạch để bác sĩ kiểm chứng từng bước và hoạt động ngay cả khi thiếu xét nghiệm**, **Cây quyết định C4.5/J48 sau cắt tỉa** (`13` nút, `Acc = 75.69%` trên toàn bộ `144` ca Test, `FP` thấp nhất) mang lại giá trị thực tiễn cao nhất.
   - Nếu mục tiêu là **sàng lọc ban đầu ít bỏ sót ca bệnh nhất tại ngưỡng mặc định**, **kNN đã chuẩn hóa** đạt độ nhạy cao nhất (**80.65%**).
2. **Các bài học kỹ thuật cốt lõi được kiểm chứng bằng thực nghiệm:** Cắt tỉa cây quyết định giảm 86% số nút và tăng +7.63% độ chính xác trên tập Test; chuẩn hóa `[0, 1]` giúp kNN giảm lỗi CV và tăng gần +10% độ đặc hiệu; và kiểm soát chặt rò rỉ dữ liệu (*No Data Leakage*) khi chuẩn hóa/tối ưu siêu tham số là bắt buộc để kết quả đánh giá trung thực.

### 5.2. Hướng phát triển — Tích hợp Ma trận chi phí (Cost Matrix)
Trong chẩn đoán viêm ruột thừa, việc dùng ngưỡng mặc định $\tau = 0.50$ ngầm coi chi phí mổ nhầm ($C_{FP}$) và chi phí bỏ sót bệnh ($C_{FN}$) là bằng nhau — điều không phù hợp thực tế y khoa. Theo **Mục 7.3.5 (Bảng 7.3) sách Ertel**, ta đưa vào **Ma trận chi phí**:
$$\mathbf{C} = \begin{pmatrix} 0 & k \\ 1 & 0 \end{pmatrix}, \quad k = \frac{C_{FP}}{C_{FN}}$$
Khi đó, quyết định tối ưu Bayes tối thiểu hóa chi phí kỳ vọng sẽ dự đoán Viêm ruột thừa khi xác suất hậu nghiệm $P(y=1 \mid \mathbf{x}) \ge \tau^* = \frac{k}{1 + k}$.

![Phân tích Ma trận chi phí trên RProp MLP](../results/figures/cost_matrix_analysis.png)
*Hình 5.1: Chi phí kỳ vọng theo ngưỡng xác suất $\tau$ (trái) và sự dịch chuyển số ca Bỏ sót (FN) vs Mổ nhầm (FP) theo tỷ lệ chi phí $k$ (phải) trên mô hình RProp MLP.*

#### Bảng 5.1: Hiệu quả tối ưu chi phí lâm sàng bằng ngưỡng Bayes trên RProp MLP (`n = 114`)
| Tỷ lệ $k = C_{FP}/C_{FN}$ | Mức nghiêm trọng $C_{FN}/C_{FP}$ | Ngưỡng Bayes $\tau^*$ | Chi phí tại $\tau = 0.50$ | Chi phí tại $\tau^*$ | Mức giảm chi phí | FP (Mổ nhầm) | FN (Bỏ sót) | Sensitivity (%) | Specificity (%) |
|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| **0.2** | Bỏ sót nặng gấp **5×** | **0.1667** | 0.1579 | **0.0912** | **-42.22%** | 52 | **0** | **100.00%** | 0.00% |
| **0.5** | Bỏ sót nặng gấp **2×** | **0.3333** | 0.2105 | **0.1974** | **-6.25%** | 43 | **1** | **98.39%** | 17.31% |
| 1.0 | Ngang nhau (1×) | 0.5000 | 0.2982 | 0.2982 | 0.00% | 20 | 14 | 77.42% | 61.54% |
| 2.0 | Mổ nhầm nặng gấp 2× | 0.6667 | 0.4737 | 0.3158 | -33.33% | 3 | 30 | 51.61% | 94.23% |
| 5.0 | Mổ nhầm nặng gấp 5× | 0.8333 | 1.0000 | 0.4912 | -50.88% | 0 | 56 | 9.68% | 100.00% |

Kết quả cho thấy khi tích hợp Ma trận chi phí với giả định bỏ sót bệnh nguy hiểm gấp **2–5 lần** mổ nhầm ($k = 0.5$ hoặc $0.2$), ngưỡng Bayes tự động hạ xuống $\tau^* \in [0.17, 0.33]$, giúp giảm số ca bỏ sót bệnh từ **14 ca xuống còn 0–1 ca** (độ nhạy đạt **98.39% – 100%**) và cắt giảm tới **42.22%** tổng chi phí rủi ro kỳ vọng. Trong hướng phát triển tiếp theo, mô hình có thể mở rộng sang **hệ 3 quyết định** giống LEXMED (Mổ ngay / Theo dõi ngoại trú / Cho về nhà) kết hợp thêm đặc trưng siêu âm ổ bụng để giảm đồng thời cả $FP$ và $FN$.

---

## Tài liệu tham khảo
1. Ertel, W. (2017). *Introduction to Artificial Intelligence* (2nd ed.). Springer International Publishing.
2. Schramm, M., & Ertel, W. (2000). Reasoning with Probabilities and Maximum Entropy: The System PIT and its Application in LEXMED. *Proceedings of the 23rd Annual German Conference on AI*.
3. Riedmiller, M., & Braun, H. (1993). A direct adaptive method for faster backpropagation learning: The RPROP algorithm. *IEEE International Conference on Neural Networks (ICNN)*, 586–591.
4. Igel, C., & Hüsken, M. (2000). Improving the Rprop Learning Algorithm. *Proceedings of the Second International ICSC Symposium on Neural Computation (NC 2000)*, 115–121.
5. Quinlan, J. R. (1993). *C4.5: Programs for Machine Learning*. Morgan Kaufmann Publishers.
6. Marcinkevičs, R., Reis Wolfertstetter, P., Klimiene, U., Ozkan, E., Chin-Cheong, K., Paschke, A., Zerres, J., Denzinger, M., Niederberger, D., Wellmann, S., Knorr, C., & Vogt, J. E. (2023). *Regensburg Pediatric Appendicitis Dataset* (UCI Machine Learning Repository / Children's Hospital St. Hedwig, Germany).
