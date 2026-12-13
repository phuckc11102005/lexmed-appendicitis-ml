"""Mô hình tuyến tính bằng phương pháp Bình phương tối thiểu (Least Squares — Mục 9.4.1 & 9.4.2).

Đầu ra (Giai đoạn 2.1):
- results/models/least_squares_weights.txt (công thức AppScore)
- results/tables/least_squares_weights.csv (bảng trọng số theo đặc trưng)
- results/figures/least_squares_threshold.png (đồ thị sai số theo ngưỡng Theta, giống Hình 9.14)
"""

import csv
import time
from typing import Dict

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

from src.config import FEATURE_COLUMNS, FIGURES_DIR, MODELS_DIR, TABLES_DIR
from src.data_loader import load_train_test_raw, prepare_clean_and_scaled
from src.evaluate import compute_metrics


def fit_least_squares(X_train: np.ndarray, y_train: np.ndarray) -> np.ndarray:
    """Giải hệ phương trình chuẩn A*w = b (thêm cột bias = 1 ở đầu)."""
    A = np.column_stack([np.ones(len(X_train), dtype=np.float64), X_train])
    w, _, _, _ = np.linalg.lstsq(A, y_train.astype(np.float64), rcond=None)
    return w


def predict_score(X: np.ndarray, w: np.ndarray) -> np.ndarray:
    """Tính điểm tuyến tính AppScore = w_0 + sum(w_i * x_i)."""
    A = np.column_stack([np.ones(len(X), dtype=np.float64), X])
    return A @ w


def run_least_squares(save_outputs: bool = True) -> Dict:
    """Huấn luyện, quét ngưỡng Theta và đánh giá mô hình Least Squares."""
    FIGURES_DIR.mkdir(parents=True, exist_ok=True)
    TABLES_DIR.mkdir(parents=True, exist_ok=True)
    MODELS_DIR.mkdir(parents=True, exist_ok=True)

    X_tr_raw, y_tr_raw, X_te_raw, y_te_raw = load_train_test_raw()
    # Dùng dữ liệu gốc (không scale) để in công thức AppScore theo đơn vị lâm sàng thực tế;
    # nghiệm dự đoán của bình phương tối thiểu bất biến với phép co giãn tuyến tính.
    X_tr, y_tr, X_te, y_te, _ = prepare_clean_and_scaled(
        X_tr_raw, y_tr_raw, X_te_raw, y_te_raw, scale=False
    )

    t0 = time.perf_counter()
    w = fit_least_squares(X_tr, y_tr)
    train_time = time.perf_counter() - t0

    t1 = time.perf_counter()
    train_scores = predict_score(X_tr, w)
    test_scores = predict_score(X_te, w)
    predict_time = time.perf_counter() - t1

    # Quét ngưỡng quyết định Theta trong [0, 1] (giống Hình 9.14, Ertel tr. 266)
    thetas = np.linspace(0.0, 1.0, 101)
    train_errors = []
    test_errors = []
    test_fprs = []
    test_fnrs = []

    for theta in thetas:
        pred_tr = (train_scores >= theta).astype(int)
        pred_te = (test_scores >= theta).astype(int)
        train_errors.append(100.0 * np.mean(pred_tr != y_tr))
        test_errors.append(100.0 * np.mean(pred_te != y_te))

        neg_mask = y_te == 0
        pos_mask = y_te == 1
        test_fprs.append(100.0 * np.mean(pred_te[neg_mask] == 1))
        test_fnrs.append(100.0 * np.mean(pred_te[pos_mask] == 0))

    train_errors = np.array(train_errors)
    test_errors = np.array(test_errors)
    test_fprs = np.array(test_fprs)
    test_fnrs = np.array(test_fnrs)

    # Chọn ngưỡng tối ưu trên tập Train (tránh rò rỉ dữ liệu tập Test)
    best_idx_train = int(np.argmin(train_errors))
    best_theta_train = float(thetas[best_idx_train])

    y_pred_default = (test_scores >= 0.5).astype(int)
    y_pred_opt = (test_scores >= best_theta_train).astype(int)

    metrics_default = compute_metrics(y_te, y_pred_default, test_scores)
    metrics_opt = compute_metrics(y_te, y_pred_opt, test_scores)

    # Xuất trọng số và công thức AppScore
    if save_outputs:
        weights_csv = TABLES_DIR / "least_squares_weights.csv"
        with open(weights_csv, "w", newline="", encoding="utf-8") as f:
            writer = csv.writer(f)
            writer.writerow(["Term", "Weight"])
            writer.writerow(["Bias (w0)", f"{w[0]:.6f}"])
            for feat, coef in zip(FEATURE_COLUMNS, w[1:]):
                writer.writerow([feat, f"{coef:.6f}"])

        formula_lines = [
            "=== CÔNG THỨC TUYẾN TÍNH APPSCORE (LEAST SQUARES) ===",
            f"AppScore = {w[0]:+.6f}",
        ]
        for feat, coef in zip(FEATURE_COLUMNS, w[1:]):
            formula_lines.append(f"         {coef:+.6f} * {feat}")
        formula_lines.append("")
        formula_lines.append(
            f"Ngưỡng mặc định Theta = 0.50 -> Test Acc = {metrics_default['Accuracy']*100:.2f}% "
            f"(Error = {metrics_default['Error_Rate']*100:.2f}%, AUC = {metrics_default['ROC_AUC']:.4f})"
        )
        formula_lines.append(
            f"Ngưỡng tối ưu trên Train Theta* = {best_theta_train:.2f} -> Test Acc = {metrics_opt['Accuracy']*100:.2f}% "
            f"(Error = {metrics_opt['Error_Rate']*100:.2f}%, AUC = {metrics_opt['ROC_AUC']:.4f})"
        )
        (MODELS_DIR / "least_squares_weights.txt").write_text(
            "\n".join(formula_lines), encoding="utf-8"
        )

        # Vẽ đồ thị sai số theo ngưỡng Theta (giống Hình 9.14)
        fig, axes = plt.subplots(1, 2, figsize=(12.5, 4.8), dpi=300)

        axes[0].plot(thetas, train_errors, label="Lỗi Train (%)", color="#4C78A8", linewidth=2)
        axes[0].plot(thetas, test_errors, label="Lỗi Test (%)", color="#E45756", linewidth=2)
        axes[0].axvline(0.5, color="gray", linestyle="--", linewidth=1.2, label="Ngưỡng mặc định Θ = 0.50")
        axes[0].axvline(
            best_theta_train,
            color="#54A24B",
            linestyle=":",
            linewidth=1.8,
            label=f"Ngưỡng tối ưu Train Θ* = {best_theta_train:.2f}",
        )
        axes[0].set_title("Sai số phân loại theo ngưỡng Θ", fontsize=11, fontweight="bold")
        axes[0].set_xlabel("Ngưỡng quyết định Θ")
        axes[0].set_ylabel("Tỷ lệ lỗi (%)")
        axes[0].set_xlim(0.0, 1.0)
        axes[0].set_ylim(0, max(float(np.max(test_errors)), 65.0))
        axes[0].grid(True, linestyle="--", alpha=0.4)
        axes[0].legend(fontsize=8.5)

        axes[1].plot(thetas, test_fprs, label="FPR — Mổ nhầm (%)", color="#F58518", linewidth=2)
        axes[1].plot(thetas, test_fnrs, label="FNR — Bỏ sót bệnh (%)", color="#B279A2", linewidth=2)
        axes[1].axvline(0.5, color="gray", linestyle="--", linewidth=1.2, label="Θ = 0.50")
        axes[1].set_title("Đánh đổi Dương tính giả (FPR) và Âm tính giả (FNR)", fontsize=11, fontweight="bold")
        axes[1].set_xlabel("Ngưỡng quyết định Θ")
        axes[1].set_ylabel("Tỷ lệ sai sót trên tập Test (%)")
        axes[1].set_xlim(0.0, 1.0)
        axes[1].set_ylim(0, 102)
        axes[1].grid(True, linestyle="--", alpha=0.4)
        axes[1].legend(fontsize=8.5)

        fig.tight_layout()
        fig.savefig(FIGURES_DIR / "least_squares_threshold.png", dpi=300, bbox_inches="tight")
        plt.close(fig)

    print("=== KẾT QUẢ MÔ HÌNH TUYẾN TÍNH (LEAST SQUARES) ===")
    print(f"Tập Train sạch: {len(X_tr)} mẫu | Tập Test sạch: {len(X_te)} mẫu")
    print(
        f"Ngưỡng Theta = 0.50 : Acc = {metrics_default['Accuracy']*100:.2f}% | "
        f"Error = {metrics_default['Error_Rate']*100:.2f}% | "
        f"Sens = {metrics_default['Sensitivity']*100:.2f}% | "
        f"Spec = {metrics_default['Specificity']*100:.2f}% | "
        f"AUC = {metrics_default['ROC_AUC']:.4f}"
    )
    print(
        f"Ngưỡng Theta* = {best_theta_train:.2f}: Acc = {metrics_opt['Accuracy']*100:.2f}% | "
        f"Error = {metrics_opt['Error_Rate']*100:.2f}% | "
        f"Sens = {metrics_opt['Sensitivity']*100:.2f}% | "
        f"Spec = {metrics_opt['Specificity']*100:.2f}% | "
        f"AUC = {metrics_opt['ROC_AUC']:.4f}"
    )

    return {
        "name": "Least Squares",
        "y_test": y_te,
        "y_pred": y_pred_default,
        "y_score": test_scores,
        "train_time": train_time,
        "predict_time": predict_time,
        "metrics": metrics_default,
        "metrics_opt_theta": metrics_opt,
        "best_theta_train": best_theta_train,
        "weights": w,
    }


if __name__ == "__main__":
    run_least_squares(save_outputs=True)
