"""Mạng Neural nhiều lớp (MLP) dùng hàm Sigmoid & thuật toán RProp (Mục 9.5 & Hình 8.40).

Cài đặt chuẩn thuật toán iRProp- (Riedmiller & Braun 1993; Igel & Hüsken 2000) bằng NumPy thuần:
- Kiến trúc 3 lớp: 15 input -> H hidden (Sigmoid) -> 1 output (Sigmoid).
- Hàm mất mát: MSE + chuẩn hóa L2 nhẹ để chống bão hòa Sigmoid và giảm quá khớp.

Đầu ra (Giai đoạn 3.2):
- results/tables/rprop_hidden_cv.csv (tối ưu số neuron ẩn H bằng 10-fold CV)
- results/figures/rprop_hidden_cv.png (biểu đồ lỗi CV theo H)
- results/figures/rprop_learning_curve.png (đường cong hội tụ sai số theo epoch, giống Hình 8.40)
- results/models/rprop_mlp_summary.txt (tóm tắt kiến trúc và kết quả)
"""

import csv
import time
from typing import Dict, List, Optional, Tuple

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
from sklearn.model_selection import StratifiedKFold
from sklearn.preprocessing import MinMaxScaler

from src.config import (
    CV_FOLDS,
    FIGURES_DIR,
    MODELS_DIR,
    RANDOM_STATE,
    RPROP_HIDDEN_GRID,
    TABLES_DIR,
)
from src.data_loader import load_train_test_raw, prepare_clean_and_scaled
from src.evaluate import compute_metrics


def _sigmoid(z: np.ndarray) -> np.ndarray:
    z_clip = np.clip(z, -500.0, 500.0)
    return 1.0 / (1.0 + np.exp(-z_clip))


class RPropMLP:
    """Mạng Neural 1 lớp ẩn Sigmoid huấn luyện bằng Resilient Backpropagation (iRProp-)."""

    def __init__(
        self,
        n_hidden: int = 10,
        max_epochs: int = 150,
        eta_plus: float = 1.2,
        eta_minus: float = 0.5,
        delta_init: float = 0.01,
        delta_min: float = 1e-6,
        delta_max: float = 50.0,
        l2_reg: float = 2e-3,
        random_state: int = RANDOM_STATE,
    ) -> None:
        self.n_hidden = n_hidden
        self.max_epochs = max_epochs
        self.eta_plus = eta_plus
        self.eta_minus = eta_minus
        self.delta_init = delta_init
        self.delta_min = delta_min
        self.delta_max = delta_max
        self.l2_reg = l2_reg
        self.random_state = random_state

        self.W1: Optional[np.ndarray] = None
        self.b1: Optional[np.ndarray] = None
        self.W2: Optional[np.ndarray] = None
        self.b2: Optional[np.ndarray] = None
        self.history_: Dict[str, List[float]] = {}

    def _init_weights(self, n_features: int) -> None:
        rng = np.random.default_rng(self.random_state)
        limit1 = np.sqrt(6.0 / (n_features + self.n_hidden))
        limit2 = np.sqrt(6.0 / (self.n_hidden + 1))
        self.W1 = rng.uniform(-limit1, limit1, size=(n_features, self.n_hidden))
        self.b1 = np.zeros((1, self.n_hidden), dtype=np.float64)
        self.W2 = rng.uniform(-limit2, limit2, size=(self.n_hidden, 1))
        self.b2 = np.zeros((1, 1), dtype=np.float64)

    def _forward(self, X: np.ndarray) -> Tuple[np.ndarray, np.ndarray]:
        a1 = _sigmoid(X @ self.W1 + self.b1)
        a2 = _sigmoid(a1 @ self.W2 + self.b2)
        return a1, a2

    def fit(
        self,
        X: np.ndarray,
        y: np.ndarray,
        X_val: Optional[np.ndarray] = None,
        y_val: Optional[np.ndarray] = None,
    ) -> "RPropMLP":
        n_samples, n_features = X.shape
        y_col = y.reshape(-1, 1).astype(np.float64)
        self._init_weights(n_features)

        params = [self.W1, self.b1, self.W2, self.b2]
        prev_grads = [np.zeros_like(p) for p in params]
        deltas = [np.full_like(p, self.delta_init) for p in params]

        self.history_ = {
            "train_mse": [],
            "train_err": [],
            "val_mse": [],
            "val_err": [],
        }

        for _ in range(self.max_epochs):
            # Forward pass (full-batch — chuẩn RProp)
            a1, a2 = self._forward(X)
            diff = a2 - y_col  # d/da2 [0.5 * (a2 - y)^2]

            # Ghi nhận lịch sử hội tụ
            train_mse = float(0.5 * np.mean(diff ** 2))
            train_err = float(100.0 * np.mean((a2.ravel() >= 0.5).astype(int) != y))
            self.history_["train_mse"].append(train_mse)
            self.history_["train_err"].append(train_err)

            if X_val is not None and y_val is not None:
                _, a2_val = self._forward(X_val)
                val_mse = float(0.5 * np.mean((a2_val.ravel() - y_val) ** 2))
                val_err = float(100.0 * np.mean((a2_val.ravel() >= 0.5).astype(int) != y_val))
                self.history_["val_mse"].append(val_mse)
                self.history_["val_err"].append(val_err)

            # Backpropagation (hàm mất mát MSE + L2 nhẹ trên trọng số)
            delta2 = (diff * a2 * (1.0 - a2)) / n_samples
            gW2 = a1.T @ delta2 + self.l2_reg * self.W2
            gb2 = np.sum(delta2, axis=0, keepdims=True)

            delta1 = (delta2 @ self.W2.T) * a1 * (1.0 - a1)
            gW1 = X.T @ delta1 + self.l2_reg * self.W1
            gb1 = np.sum(delta1, axis=0, keepdims=True)

            grads = [gW1, gb1, gW2, gb2]

            # Cập nhật trọng số theo quy tắc iRProp-
            for idx in range(len(params)):
                g = grads[idx]
                g_prev = prev_grads[idx]
                d = deltas[idx]
                p = params[idx]

                prod = g_prev * g
                pos = prod > 0
                neg = prod < 0
                zero = ~(pos | neg)

                d[pos] = np.minimum(d[pos] * self.eta_plus, self.delta_max)
                p[pos] -= np.sign(g[pos]) * d[pos]

                d[neg] = np.maximum(d[neg] * self.eta_minus, self.delta_min)
                # iRProp-: đặt gradient về 0 khi đổi dấu để không giảm bước lặp 2 lần liên tiếp
                g_next = g.copy()
                g_next[neg] = 0.0

                p[zero] -= np.sign(g[zero]) * d[zero]

                prev_grads[idx] = g_next

        return self

    def predict_proba(self, X: np.ndarray) -> np.ndarray:
        _, a2 = self._forward(X)
        return a2.ravel()

    def predict(self, X: np.ndarray, threshold: float = 0.5) -> np.ndarray:
        return (self.predict_proba(X) >= threshold).astype(int)


def run_rprop_mlp(save_outputs: bool = True) -> Dict:
    """Tối ưu số neuron ẩn H bằng 10-fold CV, huấn luyện RProp MLP và đánh giá trên Test."""
    FIGURES_DIR.mkdir(parents=True, exist_ok=True)
    TABLES_DIR.mkdir(parents=True, exist_ok=True)
    MODELS_DIR.mkdir(parents=True, exist_ok=True)

    X_tr_raw, y_tr_raw, X_te_raw, y_te_raw = load_train_test_raw()
    X_tr_clean, y_tr, X_te_clean, y_te, _ = prepare_clean_and_scaled(
        X_tr_raw, y_tr_raw, X_te_raw, y_te_raw, scale=False
    )

    cv = StratifiedKFold(n_splits=CV_FOLDS, shuffle=True, random_state=RANDOM_STATE)
    max_epochs = 150

    cv_err_means, cv_err_stds, cv_auc_means = [], [], []
    for h in RPROP_HIDDEN_GRID:
        fold_errs = []
        fold_aucs = []
        for fold_idx, (tr_idx, val_idx) in enumerate(cv.split(X_tr_clean, y_tr)):
            # Chuẩn hóa [0, 1] strictly bên trong từng fold để tránh data leakage
            scaler_fold = MinMaxScaler(feature_range=(0.0, 1.0))
            X_f_tr = scaler_fold.fit_transform(X_tr_clean[tr_idx])
            X_f_val = scaler_fold.transform(X_tr_clean[val_idx])

            mlp = RPropMLP(
                n_hidden=h,
                max_epochs=max_epochs,
                random_state=RANDOM_STATE + fold_idx,
            )
            mlp.fit(X_f_tr, y_tr[tr_idx])
            probs = mlp.predict_proba(X_f_val)
            preds = (probs >= 0.5).astype(int)
            m = compute_metrics(y_tr[val_idx], preds, probs)
            fold_errs.append(100.0 * m["Error_Rate"])
            fold_aucs.append(m["ROC_AUC"])

        cv_err_means.append(float(np.mean(fold_errs)))
        cv_err_stds.append(float(np.std(fold_errs)))
        cv_auc_means.append(float(np.mean(fold_aucs)))

    best_idx = int(np.argmin(cv_err_means))
    best_h = int(RPROP_HIDDEN_GRID[best_idx])

    # Huấn luyện mô hình cuối cùng trên toàn bộ Train sạch đã chuẩn hóa [0, 1]
    scaler = MinMaxScaler(feature_range=(0.0, 1.0))
    X_tr_sc = scaler.fit_transform(X_tr_clean)
    X_te_sc = scaler.transform(X_te_clean)

    t0 = time.perf_counter()
    final_mlp = RPropMLP(
        n_hidden=best_h,
        max_epochs=max_epochs,
        random_state=RANDOM_STATE,
    )
    final_mlp.fit(X_tr_sc, y_tr, X_val=X_te_sc, y_val=y_te)
    train_time = time.perf_counter() - t0

    t1 = time.perf_counter()
    y_prob = final_mlp.predict_proba(X_te_sc)
    y_pred = (y_prob >= 0.5).astype(int)
    predict_time = time.perf_counter() - t1

    metrics = compute_metrics(y_te, y_pred, y_prob)

    if save_outputs:
        # Bảng CV theo số neuron ẩn H
        with open(TABLES_DIR / "rprop_hidden_cv.csv", "w", newline="", encoding="utf-8") as f:
            writer = csv.writer(f)
            writer.writerow(["Hidden_Neurons", "CV10_Error_Mean_Pct", "CV10_Error_Std_Pct", "CV10_AUC_Mean"])
            for h, em, es, am in zip(RPROP_HIDDEN_GRID, cv_err_means, cv_err_stds, cv_auc_means):
                writer.writerow([h, f"{em:.2f}", f"{es:.2f}", f"{am:.4f}"])

        # Biểu đồ tối ưu số neuron lớp ẩn H
        fig, ax = plt.subplots(figsize=(8.0, 4.8), dpi=300)
        ax.errorbar(
            RPROP_HIDDEN_GRID,
            cv_err_means,
            yerr=cv_err_stds,
            fmt="o-",
            color="#4C78A8",
            ecolor="#9ECAE9",
            elinewidth=1.5,
            capsize=4,
            linewidth=2,
            label="Lỗi 10-fold CV ± 1 SD (%)",
        )
        ax.axvline(
            best_h,
            color="#E45756",
            linestyle="--",
            linewidth=1.5,
            label=f"Tối ưu H* = {best_h} (CV Err = {cv_err_means[best_idx]:.2f}%)",
        )
        ax.set_title("Tối ưu số neuron lớp ẩn H của RProp MLP (10-fold CV)", fontsize=11, fontweight="bold")
        ax.set_xlabel("Số neuron lớp ẩn (H)")
        ax.set_ylabel("Tỷ lệ lỗi CV (%)")
        ax.set_xticks(RPROP_HIDDEN_GRID)
        ax.grid(True, linestyle="--", alpha=0.4)
        ax.legend(fontsize=9)
        fig.tight_layout()
        fig.savefig(FIGURES_DIR / "rprop_hidden_cv.png", dpi=300, bbox_inches="tight")
        plt.close(fig)

        # Đường cong hội tụ sai số theo epoch (giống Hình 8.40 Ertel)
        epochs = np.arange(1, max_epochs + 1)
        fig, axes = plt.subplots(1, 2, figsize=(12.5, 4.8), dpi=300)

        axes[0].plot(epochs, final_mlp.history_["train_mse"], label="Train MSE", color="#4C78A8", linewidth=2)
        axes[0].plot(epochs, final_mlp.history_["val_mse"], label="Test MSE", color="#E45756", linewidth=2)
        axes[0].set_title(f"Đường cong hội tụ MSE (RProp MLP, H = {best_h})", fontsize=11, fontweight="bold")
        axes[0].set_xlabel("Epoch")
        axes[0].set_ylabel("Mean Squared Error (0.5 * MSE)")
        axes[0].grid(True, linestyle="--", alpha=0.4)
        axes[0].legend(fontsize=9)

        axes[1].plot(epochs, final_mlp.history_["train_err"], label="Lỗi Train (%)", color="#4C78A8", linewidth=2)
        axes[1].plot(epochs, final_mlp.history_["val_err"], label="Lỗi Test (%)", color="#E45756", linewidth=2)
        axes[1].set_title("Tỷ lệ lỗi phân loại theo Epoch", fontsize=11, fontweight="bold")
        axes[1].set_xlabel("Epoch")
        axes[1].set_ylabel("Tỷ lệ lỗi (%)")
        axes[1].grid(True, linestyle="--", alpha=0.4)
        axes[1].legend(fontsize=9)

        fig.tight_layout()
        fig.savefig(FIGURES_DIR / "rprop_learning_curve.png", dpi=300, bbox_inches="tight")
        plt.close(fig)

        # Tóm tắt mô hình
        summary = (
            "=== TÓM TẮT MẠNG NEURAL RPROP MLP ===\n"
            f"Kiến trúc: 15 (input) -> {best_h} (hidden, Sigmoid) -> 1 (output, Sigmoid)\n"
            f"Thuật toán: iRProp- (eta+=1.2, eta-=0.5, L2=2e-3, epochs={max_epochs})\n"
            f"10-fold CV Error (H*={best_h}): {cv_err_means[best_idx]:.2f}% ± {cv_err_stds[best_idx]:.2f}%\n"
            f"Test (114 ca sạch): Acc = {metrics['Accuracy']*100:.2f}% | "
            f"Error = {metrics['Error_Rate']*100:.2f}% | "
            f"Sens = {metrics['Sensitivity']*100:.2f}% | "
            f"Spec = {metrics['Specificity']*100:.2f}% | "
            f"AUC = {metrics['ROC_AUC']:.4f}\n"
        )
        (MODELS_DIR / "rprop_mlp_summary.txt").write_text(summary, encoding="utf-8")

    print("=== KẾT QUẢ MẠNG NEURAL RPROP MLP ===")
    print(
        f"Tối ưu 10-fold CV: H* = {best_h} (CV Err = {cv_err_means[best_idx]:.2f}% ± {cv_err_stds[best_idx]:.2f}%)"
    )
    print(
        f"Test (114 ca sạch): Acc = {metrics['Accuracy']*100:.2f}% | "
        f"Error = {metrics['Error_Rate']*100:.2f}% | "
        f"Sens = {metrics['Sensitivity']*100:.2f}% | "
        f"Spec = {metrics['Specificity']*100:.2f}% | "
        f"AUC = {metrics['ROC_AUC']:.4f}"
    )

    return {
        "name": f"RProp MLP (H={best_h})",
        "y_test": y_te,
        "y_pred": y_pred,
        "y_score": y_prob,
        "train_time": train_time,
        "predict_time": predict_time,
        "metrics": metrics,
        "best_hidden": best_h,
    }


if __name__ == "__main__":
    run_rprop_mlp(save_outputs=True)
