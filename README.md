# So sánh các thuật toán Học máy trong hỗ trợ chẩn đoán viêm ruột thừa (Dữ liệu LEXMED)

Dự án môn **Nhập môn Trí tuệ Nhân tạo**, bám sát giáo trình *Introduction to Artificial Intelligence* (2nd Ed., Wolfgang Ertel, Springer 2017).

## Mục tiêu
Xây dựng và đánh giá quy trình phân loại nhị phân (có/không viêm ruột thừa) từ 15 triệu chứng lâm sàng, so sánh 4 mô hình:
1. **Least Squares Linear Model** (Bình phương tối thiểu — mốc tuyến tính, Mục 9.4.2)
2. **Decision Tree (C4.5 / J48)** (Cây quyết định Entropy + Cắt tỉa, Mục 8.4.5)
3. **k-Nearest Neighbors (kNN)** (Tối ưu $k$, so sánh có/không chuẩn hóa, Mục 8.3 & Bài tập 8.9)
4. **Multi-Layer Perceptron với RProp** (Mạng Neural lớp ẩn Sigmoid + RProp, Mục 9.5 & 8.10.1)

## Hướng dẫn nhanh
- **Đọc đặc tả cho Agent:** Xem [`AGENTS.md`](AGENTS.md)
- **Theo dõi tiến độ từng bước:** Xem [`PLAN.md`](PLAN.md)
- **Khung báo cáo 5 chương:** Xem [`report/outline.md`](report/outline.md)

## Cài đặt & Chạy
```powershell
python -m venv .venv
.\.venv\Scripts\Activate.ps1
pip install -r requirements.txt
python run_all.py
```
