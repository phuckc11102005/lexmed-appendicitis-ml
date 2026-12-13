"""Nạp và tiền xử lý dữ liệu viêm ruột thừa bằng NumPy + csv (không phụ thuộc pandas DLL)."""

import csv
from pathlib import Path
from typing import Optional, Tuple

import numpy as np
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import MinMaxScaler

from src.config import (
    FEATURE_COLUMNS,
    RANDOM_STATE,
    RAW_DATA_FILE,
    TARGET_COLUMN,
    TEST_SIZE,
    VALUE_MAPS,
)

MISSING_TOKENS = {"", "NA", "NaN", "nan", "?", " ?"}


def load_raw_dataset(csv_path: Path = RAW_DATA_FILE) -> Tuple[np.ndarray, np.ndarray]:
    """Đọc file CSV gốc, mã hóa 15 đặc trưng lâm sàng thành mảng float (giữ np.nan cho giá trị thiếu)."""
    if not csv_path.exists():
        raise FileNotFoundError(f"Không tìm thấy file dữ liệu tại {csv_path}")

    X_rows = []
    y_rows = []

    with open(csv_path, newline="", encoding="utf-8") as f:
        reader = csv.DictReader(f)
        for row in reader:
            raw_target = row[TARGET_COLUMN].strip()
            if raw_target in MISSING_TOKENS:
                continue
            y_val = VALUE_MAPS[TARGET_COLUMN][raw_target]

            feat_vals = []
            for col in FEATURE_COLUMNS:
                raw_val = row[col].strip()
                if raw_val in MISSING_TOKENS:
                    feat_vals.append(np.nan)
                elif col in VALUE_MAPS:
                    feat_vals.append(VALUE_MAPS[col][raw_val])
                else:
                    feat_vals.append(float(raw_val))

            X_rows.append(feat_vals)
            y_rows.append(y_val)

    return np.asarray(X_rows, dtype=np.float64), np.asarray(y_rows, dtype=np.int64)


def load_train_test_raw(
    csv_path: Path = RAW_DATA_FILE,
) -> Tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    """Chia dữ liệu theo tỷ lệ 2/3 Train - 1/3 Test (stratified, giữ nguyên NaN)."""
    X, y = load_raw_dataset(csv_path)
    X_train, X_test, y_train, y_test = train_test_split(
        X,
        y,
        test_size=TEST_SIZE,
        random_state=RANDOM_STATE,
        stratify=y,
    )
    return X_train, y_train, X_test, y_test


def prepare_clean_and_scaled(
    X_train: np.ndarray,
    y_train: np.ndarray,
    X_test: np.ndarray,
    y_test: np.ndarray,
    scale: bool = True,
) -> Tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray, Optional[MinMaxScaler]]:
    """Lọc bỏ dòng thiếu giá trị (giống cấu hình KNIME RProp/kNN) và chuẩn hóa [0, 1] không rò rỉ dữ liệu."""
    train_mask = ~np.isnan(X_train).any(axis=1)
    test_mask = ~np.isnan(X_test).any(axis=1)

    X_tr = X_train[train_mask].copy()
    y_tr = y_train[train_mask].copy()
    X_te = X_test[test_mask].copy()
    y_te = y_test[test_mask].copy()

    scaler = None
    if scale:
        scaler = MinMaxScaler(feature_range=(0.0, 1.0))
        X_tr = scaler.fit_transform(X_tr)
        X_te = scaler.transform(X_te)

    return X_tr, y_tr, X_te, y_te, scaler


if __name__ == "__main__":
    X_tr_raw, y_tr_raw, X_te_raw, y_te_raw = load_train_test_raw()
    print(f"Raw Train: {X_tr_raw.shape} (pos={y_tr_raw.sum()}/{len(y_tr_raw)})")
    print(f"Raw Test : {X_te_raw.shape} (pos={y_te_raw.sum()}/{len(y_te_raw)})")

    X_tr_sc, y_tr_sc, X_te_sc, y_te_sc, _ = prepare_clean_and_scaled(
        X_tr_raw, y_tr_raw, X_te_raw, y_te_raw, scale=True
    )
    print(f"Clean Train (dropped NaN): {X_tr_sc.shape} (pos={y_tr_sc.sum()}/{len(y_tr_sc)})")
    print(f"Clean Test  (dropped NaN): {X_te_sc.shape} (pos={y_te_sc.sum()}/{len(y_te_sc)})")
    print(f"Scaled Train range: [{X_tr_sc.min():.2f}, {X_tr_sc.max():.2f}]")
