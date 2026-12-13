"""Thuật toán k-Láng giềng gần nhất (kNN — Mục 8.3 & Bài tập 8.9).

Đầu ra (Giai đoạn 3.1):
- results/tables/knn_cv_comparison.csv (so sánh 10-fold CV & LOO giữa đã chuẩn hóa [0,1] và chưa chuẩn hóa)
- results/figures/knn_cv_comparison.png (biểu đồ lỗi CV theo k giữa 2 phiên bản)
"""

import csv
import time
from typing import Dict

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
from sklearn.model_selection import LeaveOneOut, StratifiedKFold, cross_val_score
from sklearn.neighbors import KNeighborsClassifier
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import MinMaxScaler

from src.config import CV_FOLDS, FIGURES_DIR, KNN_K_GRID, RANDOM_STATE, TABLES_DIR
from src.data_loader import load_train_test_raw, prepare_clean_and_scaled
from src.evaluate import compute_metrics


def run_knn(save_outputs: bool = True) -> Dict:
    """Huấn luyện, tối ưu k bằng CV và so sánh có/không chuẩn hóa cho kNN."""
    FIGURES_DIR.mkdir(parents=True, exist_ok=True)
    TABLES_DIR.mkdir(parents=True, exist_ok=True)

    X_tr_raw, y_tr_raw, X_te_raw, y_te_raw = load_train_test_raw()
    # Lọc dòng thiếu NaN trước (giống cấu hình sách), giữ chưa chuẩn hóa để Pipeline tự fit scaler trong từng fold CV
    X_tr_clean, y_tr, X_te_clean, y_te, _ = prepare_clean_and_scaled(
        X_tr_raw, y_tr_raw, X_te_raw, y_te_raw, scale=False
    )

    cv10 = StratifiedKFold(n_splits=CV_FOLDS, shuffle=True, random_state=RANDOM_STATE)
    loo = LeaveOneOut()

    cv10_scaled_err, cv10_scaled_std = [], []
    cv10_raw_err, cv10_raw_std = [], []
    loo_scaled_err, loo_raw_err = [], []

    for k in KNN_K_GRID:
        # 1) Đã chuẩn hóa [0, 1] trong Pipeline (không rò rỉ dữ liệu giữa các fold)
        pipe_scaled = Pipeline(
            [
                ("scaler", MinMaxScaler(feature_range=(0.0, 1.0))),
                ("knn", KNeighborsClassifier(n_neighbors=k, metric="euclidean")),
            ]
        )
        s10 = cross_val_score(pipe_scaled, X_tr_clean, y_tr, cv=cv10, scoring="accuracy")
        sloo = cross_val_score(pipe_scaled, X_tr_clean, y_tr, cv=loo, scoring="accuracy")
        cv10_scaled_err.append(100.0 * (1.0 - float(np.mean(s10))))
        cv10_scaled_std.append(100.0 * float(np.std(s10)))
        loo_scaled_err.append(100.0 * (1.0 - float(np.mean(sloo))))

        # 2) Chưa chuẩn hóa (raw)
        clf_raw = KNeighborsClassifier(n_neighbors=k, metric="euclidean")
        r10 = cross_val_score(clf_raw, X_tr_clean, y_tr, cv=cv10, scoring="accuracy")
        rloo = cross_val_score(clf_raw, X_tr_clean, y_tr, cv=loo, scoring="accuracy")
        cv10_raw_err.append(100.0 * (1.0 - float(np.mean(r10))))
        cv10_raw_std.append(100.0 * float(np.std(r10)))
        loo_raw_err.append(100.0 * (1.0 - float(np.mean(rloo))))

    best_idx_scaled = int(np.argmin(cv10_scaled_err))
    best_k_scaled = int(KNN_K_GRID[best_idx_scaled])

    best_idx_raw = int(np.argmin(cv10_raw_err))
    best_k_raw = int(KNN_K_GRID[best_idx_raw])

    # Huấn luyện mô hình cuối cùng trên toàn bộ Train sạch và đánh giá trên Test sạch
    scaler = MinMaxScaler(feature_range=(0.0, 1.0))
    X_tr_scaled = scaler.fit_transform(X_tr_clean)
    X_te_scaled = scaler.transform(X_te_clean)

    t0 = time.perf_counter()
    best_knn_scaled = KNeighborsClassifier(n_neighbors=best_k_scaled, metric="euclidean")
    best_knn_scaled.fit(X_tr_scaled, y_tr)
    train_time = time.perf_counter() - t0

    t1 = time.perf_counter()
    y_pred_scaled = best_knn_scaled.predict(X_te_scaled)
    y_prob_scaled = best_knn_scaled.predict_proba(X_te_scaled)[:, 1]
    predict_time = time.perf_counter() - t1
    metrics_scaled = compute_metrics(y_te, y_pred_scaled, y_prob_scaled)

    # Mô hình chưa chuẩn hóa để đối chiếu (Bài tập 8.9d)
    best_knn_raw = KNeighborsClassifier(n_neighbors=best_k_raw, metric="euclidean")
    best_knn_raw.fit(X_tr_clean, y_tr)
    y_pred_raw = best_knn_raw.predict(X_te_clean)
    y_prob_raw = best_knn_raw.predict_proba(X_te_clean)[:, 1]
    metrics_raw = compute_metrics(y_te, y_pred_raw, y_prob_raw)

    if save_outputs:
        with open(TABLES_DIR / "knn_cv_comparison.csv", "w", newline="", encoding="utf-8") as f:
            writer = csv.writer(f)
            writer.writerow(
                [
                    "k",
                    "CV10_Error_Scaled_Pct",
                    "CV10_Std_Scaled_Pct",
                    "LOO_Error_Scaled_Pct",
                    "CV10_Error_Raw_Pct",
                    "CV10_Std_Raw_Pct",
                    "LOO_Error_Raw_Pct",
                ]
            )
            for i, k in enumerate(KNN_K_GRID):
                writer.writerow(
                    [
                        k,
                        f"{cv10_scaled_err[i]:.2f}",
                        f"{cv10_scaled_std[i]:.2f}",
                        f"{loo_scaled_err[i]:.2f}",
                        f"{cv10_raw_err[i]:.2f}",
                        f"{cv10_raw_std[i]:.2f}",
                        f"{loo_raw_err[i]:.2f}",
                    ]
                )

        # Vẽ biểu đồ so sánh lỗi CV theo k giữa đã chuẩn hóa & chưa chuẩn hóa
        fig, axes = plt.subplots(1, 2, figsize=(12.5, 4.8), dpi=300)

        # Panel 1: 10-fold CV
        axes[0].plot(
            KNN_K_GRID,
            cv10_scaled_err,
            "o-",
            color="#4C78A8",
            linewidth=2,
            label=f"Đã chuẩn hóa [0, 1] (tối ưu k={best_k_scaled}: {cv10_scaled_err[best_idx_scaled]:.2f}%)",
        )
        axes[0].plot(
            KNN_K_GRID,
            cv10_raw_err,
            "s--",
            color="#E45756",
            linewidth=2,
            label=f"Chưa chuẩn hóa (tối ưu k={best_k_raw}: {cv10_raw_err[best_idx_raw]:.2f}%)",
        )
        axes[0].axvline(best_k_scaled, color="#4C78A8", linestyle=":", alpha=0.8)
        axes[0].set_title("Lỗi 10-fold Cross-Validation theo k", fontsize=11, fontweight="bold")
        axes[0].set_xlabel("Số láng giềng k")
        axes[0].set_ylabel("Tỷ lệ lỗi CV (%)")
        axes[0].set_xticks(KNN_K_GRID)
        axes[0].grid(True, linestyle="--", alpha=0.4)
        axes[0].legend(fontsize=8.5)

        # Panel 2: Leave-One-Out CV (Bài tập 8.9)
        best_loo_sc = int(np.argmin(loo_scaled_err))
        best_loo_rw = int(np.argmin(loo_raw_err))
        axes[1].plot(
            KNN_K_GRID,
            loo_scaled_err,
            "o-",
            color="#54A24B",
            linewidth=2,
            label=f"Đã chuẩn hóa [0, 1] (LOO tối ưu k={KNN_K_GRID[best_loo_sc]}: {loo_scaled_err[best_loo_sc]:.2f}%)",
        )
        axes[1].plot(
            KNN_K_GRID,
            loo_raw_err,
            "s--",
            color="#F58518",
            linewidth=2,
            label=f"Chưa chuẩn hóa (LOO tối ưu k={KNN_K_GRID[best_loo_rw]}: {loo_raw_err[best_loo_rw]:.2f}%)",
        )
        axes[1].set_title("Lỗi Leave-One-Out (LOO) CV theo k", fontsize=11, fontweight="bold")
        axes[1].set_xlabel("Số láng giềng k")
        axes[1].set_ylabel("Tỷ lệ lỗi LOO (%)")
        axes[1].set_xticks(KNN_K_GRID)
        axes[1].grid(True, linestyle="--", alpha=0.4)
        axes[1].legend(fontsize=8.5)

        fig.tight_layout()
        fig.savefig(FIGURES_DIR / "knn_cv_comparison.png", dpi=300, bbox_inches="tight")
        plt.close(fig)

    print("=== KẾT QUẢ THUẬT TOÁN k-LÁNG GIỀNG GẦN NHẤT (kNN) ===")
    print(
        f"Đã chuẩn hóa [0,1] -> k* = {best_k_scaled:>2} (10-fold CV Err = {cv10_scaled_err[best_idx_scaled]:.2f}%) | "
        f"Test Acc = {metrics_scaled['Accuracy']*100:.2f}% | "
        f"Sens = {metrics_scaled['Sensitivity']*100:.2f}% | "
        f"Spec = {metrics_scaled['Specificity']*100:.2f}% | "
        f"AUC = {metrics_scaled['ROC_AUC']:.4f}"
    )
    print(
        f"Chưa chuẩn hóa     -> k* = {best_k_raw:>2} (10-fold CV Err = {cv10_raw_err[best_idx_raw]:.2f}%) | "
        f"Test Acc = {metrics_raw['Accuracy']*100:.2f}% | "
        f"Sens = {metrics_raw['Sensitivity']*100:.2f}% | "
        f"Spec = {metrics_raw['Specificity']*100:.2f}% | "
        f"AUC = {metrics_raw['ROC_AUC']:.4f}"
    )

    return {
        "name": f"kNN (k={best_k_scaled}, scaled)",
        "y_test": y_te,
        "y_pred": y_pred_scaled,
        "y_score": y_prob_scaled,
        "train_time": train_time,
        "predict_time": predict_time,
        "metrics": metrics_scaled,
        "metrics_raw": metrics_raw,
        "best_k_scaled": best_k_scaled,
        "best_k_raw": best_k_raw,
    }


if __name__ == "__main__":
    run_knn(save_outputs=True)
