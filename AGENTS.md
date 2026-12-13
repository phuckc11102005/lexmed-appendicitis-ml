# AGENTS.md — Hướng dẫn cho AI Agent thực hiện dự án LEXMED

Tài liệu này là **bản đặc tả kỹ thuật đầy đủ** để một AI Agent có thể đọc, hiểu và triển khai trọn vẹn đồ án môn Nhập môn Trí tuệ Nhân tạo:
> **"So sánh các thuật toán Học máy trong bài toán hỗ trợ chẩn đoán viêm ruột thừa (dữ liệu LEXMED)"**

---

## 1. Tài liệu gốc & Bối cảnh lý thuyết
Toàn bộ lý thuyết, cấu trúc dữ liệu và mốc đối chiếu bám sát giáo trình:
- **Wolfgang Ertel**, *Introduction to Artificial Intelligence* (Second Edition, Springer, 2017).
  - **Mục 7.3 (tr. 145–158):** Hệ chuyên gia LEXMED, bài toán chẩn đoán viêm ruột thừa, Ma trận chi phí (Mục 7.3.5, Bảng 7.3), Đường cong ROC (Mục 7.3.6, Hình 7.10).
  - **Mục 8.1 (tr. 180–183):** Phân tích dữ liệu, Bảng 8.2 (15 thuộc tính + nhãn), Bảng 8.3 & Hình 8.6 (Ma trận tương quan trên 473 ca).
  - **Mục 8.3 (tr. 189–197) & Bài tập 8.9 (tr. 240):** Thuật toán k-Láng giềng gần nhất (kNN), chuẩn hóa đặc trưng, Leave-one-out / k-fold Cross-validation, so sánh có/không chuẩn hóa.
  - **Mục 8.4 (tr. 198–213):** Cây quyết định C4.5/J48, Entropy, Information Gain, rời rạc hóa thuộc tính liên tục (Mục 8.4.6), cắt tỉa cây / Pruning (Mục 8.4.7, Hình 8.27), xử lý giá trị thiếu `?` (Mục 8.4.8).
  - **Mục 8.5 (tr. 213–215):** Cross-Validation, Overfitting và Bias-Variance Tradeoff.
  - **Mục 8.10.1 (tr. 233–236):** Thực hành KNIME/WEKA với J48 (Hình 8.39) và RProp MLP (Hình 8.40).
  - **Mục 9.4 (tr. 263–269) & Bài tập 9.4 (tr. 286):** Mô hình tuyến tính bằng phương pháp Bình phương tối thiểu (Least Squares Method), công thức `AppScore`, đồ thị sai số theo ngưỡng $\Theta$ (Hình 9.14).
  - **Mục 9.5 (tr. 269–275):** Mạng Neural nhiều lớp (MLP), hàm kích hoạt Sigmoid, Backpropagation và thuật toán cải tiến **RProp** (Mục 9.5.3).

---

## 2. Đặc tả bộ dữ liệu LEXMED

### 2.1. Nguồn dữ liệu
- Trang web của sách: `http://www.hs-weingarten.de/~ertel/aibook` hoặc `http://www.hs-weingarten.de/~ertel/kibuch/uebungen/` (tên miền mới của trường là `rwu.de` — nếu link cũ không truy cập được, Agent cần tìm bản lưu trữ hoặc bản mirror hợp lệ của `app1.data` / `app1.test` hoặc `app.data` / `app.test` / `app.names`).
- Lưu dữ liệu gốc tải về vào thư mục `data/raw/`.
- **Lưu ý quy mô:**
  - Bộ đầy đủ (Mục 8.4.5): 14.646 ca đã phẫu thuật → `app.data` (9.764 mẫu huấn luyện) & `app.test` (4.882 mẫu kiểm thử).
  - Hoặc cặp file bài tập `app1.data` / `app1.test` (Bài tập 8.9).
  - Dữ liệu chứa giá trị thiếu ký hiệu là `?` (ví dụ: thiếu `Temp_rectal` ở dòng 7 trong sách).
  - **Chú ý đơn vị nhiệt độ:** Trong `app.data` (tr. 208), nhiệt độ có thể được lưu dạng số nguyên nhân 10 (ví dụ `362` = 36.2°C, `378` = 37.8°C). Agent phải kiểm tra thực tế khi nạp dữ liệu!

### 2.2. Lược đồ 16 cột (Bảng 8.2, tr. 181 & `app.names`, tr. 207–208)
| STT | Tên cột chuẩn | Mô tả | Kiểu / Giá trị |
|---:|---|---|---|
| 1 | `Age` | Tuổi bệnh nhân | Liên tục |
| 2 | `Sex` | Giới tính (`1` = Nam, `2` = Nữ) | Rời rạc `{1, 2}` |
| 3 | `Pain_Quadrant1` | Đau góc phần tư bụng 1 | Nhị phân `{0, 1}` |
| 4 | `Pain_Quadrant2` | Đau góc phần tư bụng 2 | Nhị phân `{0, 1}` |
| 5 | `Pain_Quadrant3` | Đau góc phần tư bụng 3 (hố chậu phải) | Nhị phân `{0, 1}` |
| 6 | `Pain_Quadrant4` | Đau góc phần tư bụng 4 | Nhị phân `{0, 1}` |
| 7 | `Local_guarding` | Co cứng thành bụng cục bộ | Nhị phân `{0, 1}` |
| 8 | `Generalized_guarding` | Co cứng thành bụng toàn thể | Nhị phân `{0, 1}` |
| 9 | `Rebound_tenderness` | Phản ứng dội ngược (Blumberg) | Nhị phân `{0, 1}` |
| 10 | `Pain_on_tapping` | Đau khi gõ | Nhị phân `{0, 1}` |
| 11 | `Pain_during_rectal_examination` | Đau khi thăm trực tràng | Nhị phân `{0, 1}` |
| 12 | `Temp_axial` | Nhiệt độ nách | Liên tục |
| 13 | `Temp_rectal` | Nhiệt độ trực tràng | Liên tục |
| 14 | `Leukocytes` | Chỉ số bạch cầu | Liên tục |
| 15 | `Diabetes_mellitus` | Tiền sử tiểu đường | Nhị phân `{0, 1}` |
| 16 | `Appendicitis` | **Nhãn lớp (Target):** `0` = Âm tính, `1` = Viêm ruột thừa | Nhị phân `{0, 1}` |

---

## 3. Quy tắc Tiền xử lý dữ liệu (BẮT BUỘC tuân thủ)
1. **Không rò rỉ dữ liệu (No Data Leakage):** Mọi tham số chuẩn hóa (`min`, `max`) hoặc điền khuyết (`median`/`mode`) **chỉ được fit trên tập Train**, sau đó mới transform lên tập Test và Validation fold.
2. **Xử lý giá trị thiếu (`?`):**
   - **Cây quyết định (C4.5/J48):** Giữ lại mẫu có `?` nếu dùng thuật toán hỗ trợ missing value (hoặc ghi rõ phương pháp xử lý tương đương phân phối xác suất / surrogate / median imputation nếu dùng `scikit-learn` và so sánh tác động).
   - **kNN, RProp MLP, Least Squares:** Lọc bỏ các dòng chứa `?` giống cấu hình KNIME trong sách (Hình 8.40: Train còn ~6.640 mẫu, Test còn ~3.031 mẫu). Đồng thời ghi nhận rõ số lượng dòng bị loại bỏ trong báo cáo.
3. **Chuẩn hóa đặc trưng (Normalization):**
   - Đưa toàn bộ 15 thuộc tính về khoảng `[0, 1]` bằng **Min-Max Scaling** trước khi đưa vào **kNN** và **RProp MLP**.
   - Riêng với **kNN**, bắt buộc chạy thêm 1 thực nghiệm trên **dữ liệu chưa chuẩn hóa** để so sánh trực tiếp (theo Bài tập 8.9d).

---

## 4. Mốc kết quả tham khảo trong sách (Sanity Check)
Agent dùng các con số sau để kiểm chứng xem cài đặt có hợp lý không (sai số nhỏ ±1–2% là bình thường do khác biệt thư viện/seed):
- **Tương quan mạnh nhất với `Appendicitis` (Bảng 8.3, tr. 182):** `Leukocytes` (~0.44), `Rebound_tenderness` (~0.38), `Local_guarding` (~0.33), `Pain_on_tapping` (~0.32). Cặp tương quan chéo cao: `Temp_axial` & `Temp_rectal` (~0.72), `Rebound_tenderness` & `Pain_on_tapping` (~0.53).
- **Cây quyết định C4.5 / J48 (tr. 209–210 & Hình 8.39):**
  - Nút gốc thường là `Leukocytes <= 11030`.
  - Độ chính xác trên tập test (4.882 mẫu): **~76.49%** (lỗi ~23.5% trước cắt tỉa, ~23.6% sau cắt tỉa; số nút giảm từ 37 xuống 21).
- **Mạng Neural RProp MLP (Hình 8.40, tr. 235):**
  - Trên tập test sau lọc missing (3.031 mẫu): Độ chính xác **~78.09%** (lỗi ~21.91%, đúng 2.367 / sai 664).
- **Mô hình tuyến tính Least Squares (Mục 9.4.2, Hình 9.14, tr. 266):**
  - Sai số nhỏ nhất đạt quanh ngưỡng quyết định $\Theta \approx 0.5$ (lỗi ~22–24%), kém hơn nhẹ so với RProp ở vùng ngưỡng 0.2–0.9.

---

## 5. Cấu trúc thư mục dự án
```text
c:\phucIT\AI\
├── AGENTS.md                 # Tài liệu hướng dẫn này (Agent đọc đầu tiên)
├── PLAN.md                   # Lộ trình 6 giai đoạn & checklist chi tiết
├── README.md                 # Tổng quan dự án cho sinh viên
├── requirements.txt          # Các thư viện Python cần cài
├── run_all.py                # Script chạy toàn bộ pipeline thực nghiệm
├── data/
│   ├── raw/                  # Dữ liệu gốc tải từ trang sách (app.data, app.test, ...)
│   └── processed/            # Dữ liệu đã làm sạch / chuẩn hóa (nếu cần lưu)
├── src/
│   ├── config.py             # Hằng số, đường dẫn, tên cột, lưới siêu tham số
│   ├── data_loader.py        # Đọc dữ liệu, xử lý '?', chuẩn hóa [0, 1]
│   ├── eda.py                # Thống kê mô tả, phân tích missing, ma trận tương quan
│   ├── evaluate.py           # Confusion matrix, Sensitivity, Specificity, ROC, Cost Matrix
│   └── models/
│       ├── decision_tree.py  # C4.5/J48 (Entropy), Pruning curve, xuất luật if-then
│       ├── knn.py            # kNN, tối ưu k bằng CV, so sánh có/không chuẩn hóa
│       ├── rprop_mlp.py      # MLP Sigmoid + RProp, tối ưu hidden neurons, learning curve
│       └── least_squares.py  # Bình phương tối thiểu (A*w = b), quét ngưỡng Theta
├── results/
│   ├── figures/              # Toàn bộ biểu đồ PNG (300 DPI) dùng cho báo cáo
│   ├── tables/               # Bảng kết quả CSV / Markdown
│   └── models/               # Luật cây quyết định (text) & trọng số mô hình
└── report/
    └── outline.md            # Khung báo cáo 5 chương gắn sẵn vị trí bảng & hình
```

---

## 6. Quy chuẩn đầu ra khi Agent thực thi
1. **Mọi biểu đồ** lưu vào `results/figures/` định dạng `.png` (tối thiểu 150–300 DPI), có tiêu đề, nhãn trục, chú thích rõ ràng bằng tiếng Việt hoặc tiếng Anh thống nhất.
2. **Mọi bảng số liệu** lưu vào `results/tables/` dưới dạng `.csv` (và có thể kèm `.md` để dán thẳng vào báo cáo).
3. **Tính tái lập (Reproducibility):** Luôn cố định `RANDOM_STATE = 42` trong `src/config.py`.
4. **Cập nhật tiến độ:** Sau khi hoàn thành mỗi bước trong `PLAN.md`, đánh dấu `[x]` và ghi chú ngắn kết quả chính đạt được.
