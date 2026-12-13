"""Cấu hình trung tâm cho dự án phân loại viêm ruột thừa (dữ liệu Regensburg Pediatric Appendicitis — UCI)."""

from pathlib import Path

# Đường dẫn thư mục
ROOT_DIR = Path(__file__).resolve().parent.parent
DATA_RAW_DIR = ROOT_DIR / "data" / "raw"
DATA_PROCESSED_DIR = ROOT_DIR / "data" / "processed"
RESULTS_DIR = ROOT_DIR / "results"
FIGURES_DIR = RESULTS_DIR / "figures"
TABLES_DIR = RESULTS_DIR / "tables"
MODELS_DIR = RESULTS_DIR / "models"

# File dữ liệu gốc (Regensburg Pediatric Appendicitis Dataset, Children's Hospital St. Hedwig, Germany)
RAW_DATA_FILE = DATA_RAW_DIR / "app_data.csv"

# 15 đặc trưng lâm sàng & xét nghiệm tương đồng bộ LEXMED (không dùng AlvaradoScore/PAS để tránh data leakage)
FEATURE_COLUMNS = [
    "Age",                     # Tuổi (liên tục)
    "Sex",                     # Giới tính: male=1, female=2
    "BMI",                     # Chỉ số khối cơ thể (liên tục)
    "MigratoryPain",           # Đau di chuyển: no=0, yes=1
    "LowerAbdominalPainRight", # Đau hố chậu phải (tương đương Pain_Quadrant3): no=0, yes=1
    "ReboundTenderness",       # Phản ứng dội ngược (Blumberg): no=0, yes=1
    "CoughingPain",            # Đau khi ho/rung (tương đương Pain_on_tapping): no=0, yes=1
    "PsoasSign",               # Dấu hiệu cơ thắt lưng chậu: negative=0, positive=1
    "Nausea",                  # Buồn nôn: no=0, yes=1
    "AppetiteLoss",            # Chán ăn: no=0, yes=1
    "BodyTemp",                # Thân nhiệt °C (liên tục)
    "WBCCount",                # Bạch cầu x1000/uL (tương đương Leukocytes, liên tục)
    "NeutrophilPerc",          # Tỷ lệ bạch cầu trung tính % (liên tục)
    "CRPEntry",                # Chỉ số viêm CRP mg/L (liên tục)
    "Peritonitis",             # Co cứng/viêm phúc mạc: no=0, local=1, generalised=2
]

TARGET_COLUMN = "DiagnosisByCriteria"  # noAppendicitis=0, appendicitis=1
ALL_COLUMNS = FEATURE_COLUMNS + [TARGET_COLUMN]

CONTINUOUS_COLUMNS = ["Age", "BMI", "BodyTemp", "WBCCount", "NeutrophilPerc", "CRPEntry"]

# Ánh xạ giá trị chữ -> số
VALUE_MAPS = {
    "Sex": {"male": 1.0, "female": 2.0},
    "MigratoryPain": {"no": 0.0, "yes": 1.0},
    "LowerAbdominalPainRight": {"no": 0.0, "yes": 1.0},
    "ReboundTenderness": {"no": 0.0, "yes": 1.0},
    "CoughingPain": {"no": 0.0, "yes": 1.0},
    "PsoasSign": {"negative": 0.0, "positive": 1.0},
    "Nausea": {"no": 0.0, "yes": 1.0},
    "AppetiteLoss": {"no": 0.0, "yes": 1.0},
    "Peritonitis": {"no": 0.0, "local": 1.0, "generalised": 2.0},
    "DiagnosisByCriteria": {"noAppendicitis": 0, "appendicitis": 1},
}

# Cố định seed & tỷ lệ chia 2/3 Train - 1/3 Test (giống sách Wolfgang Ertel, tr. 211)
RANDOM_STATE = 42
TEST_SIZE = 1 / 3
CV_FOLDS = 10

# Lưới siêu tham số
KNN_K_GRID = [1, 3, 5, 7, 9, 11, 15, 21, 31, 41, 51]
RPROP_HIDDEN_GRID = [2, 5, 10, 15, 20, 30]
COST_RATIOS = [0.2, 0.5, 1.0, 2.0, 5.0]  # k = k2 / k1 (Mục 7.3.5)
