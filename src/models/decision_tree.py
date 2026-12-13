"""Cây quyết định (C4.5 / J48 — Entropy & Information Gain, Mục 8.4.5, 8.4.7, 8.4.8).

Đầu ra (Giai đoạn 2.2):
- results/tables/dt_pruning_comparison.csv (so sánh trước & sau cắt tỉa)
- results/tables/dt_missing_comparison.csv (so sánh giữ NaN gốc vs điền median vs lọc NaN)
- results/figures/dt_pruning_curve.png (đường cong quá khớp theo kích thước cây, giống Hình 8.27)
- results/figures/decision_tree_pruned.png (sơ đồ cây rút gọn)
- results/models/decision_tree_rules.txt (luật if-then-else cho bác sĩ)
"""

import csv
import time
from typing import Dict

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
from sklearn.impute import SimpleImputer
from sklearn.model_selection import StratifiedKFold, cross_val_score
from sklearn.tree import DecisionTreeClassifier, export_text, plot_tree

from src.config import (
    CV_FOLDS,
    FEATURE_COLUMNS,
    FIGURES_DIR,
    MODELS_DIR,
    RANDOM_STATE,
    TABLES_DIR,
)
from src.data_loader import load_train_test_raw, prepare_clean_and_scaled
from src.evaluate import compute_metrics


def _select_best_alpha_cv(X_train: np.ndarray, y_train: np.ndarray, ccp_alphas: np.ndarray):
    """Chọn ccp_alpha tối ưu bằng Stratified k-fold CV trên tập Train (tránh data leakage)."""
    cv = StratifiedKFold(n_splits=CV_FOLDS, shuffle=True, random_state=RANDOM_STATE)
    unique_alphas = np.unique(np.maximum(ccp_alphas, 0.0))

    cv_means = []
    for alpha in unique_alphas:
        clf = DecisionTreeClassifier(
            criterion="entropy",
            ccp_alpha=float(alpha),
            random_state=RANDOM_STATE,
        )
        scores = cross_val_score(clf, X_train, y_train, cv=cv, scoring="accuracy")
        cv_means.append(float(np.mean(scores)))

    cv_means = np.array(cv_means)
    # Nếu nhiều alpha cùng đạt độ chính xác CV cao nhất, ưu tiên alpha lớn hơn (cây gọn hơn)
    max_acc = np.max(cv_means)
    best_candidates = np.where(np.isclose(cv_means, max_acc, atol=1e-9))[0]
    best_idx = int(best_candidates[-1])
    return unique_alphas, cv_means, float(unique_alphas[best_idx]), float(cv_means[best_idx])


def run_decision_tree(save_outputs: bool = True) -> Dict:
    """Huấn luyện, cắt tỉa, so sánh xử lý missing và xuất luật Cây quyết định C4.5/J48."""
    FIGURES_DIR.mkdir(parents=True, exist_ok=True)
    TABLES_DIR.mkdir(parents=True, exist_ok=True)
    MODELS_DIR.mkdir(parents=True, exist_ok=True)

    # 1) Dữ liệu đầy đủ (giữ nguyên NaN — sklearn >=1.3 hỗ trợ native missing values tương tự C4.5)
    X_tr_raw, y_tr_raw, X_te_raw, y_te_raw = load_train_test_raw()

    # Cây gốc không cắt tỉa (Unpruned)
    unpruned = DecisionTreeClassifier(criterion="entropy", random_state=RANDOM_STATE)
    unpruned.fit(X_tr_raw, y_tr_raw)
    unpruned_tr_acc = float(unpruned.score(X_tr_raw, y_tr_raw))
    unpruned_te_pred = unpruned.predict(X_te_raw)
    unpruned_te_prob = unpruned.predict_proba(X_te_raw)[:, 1]
    unpruned_metrics = compute_metrics(y_te_raw, unpruned_te_pred, unpruned_te_prob)

    # Đường cắt tỉa Cost-Complexity Pruning (chọn alpha tối ưu bằng 10-fold CV trên Train)
    path = unpruned.cost_complexity_pruning_path(X_tr_raw, y_tr_raw)
    unique_alphas, cv_accs, best_alpha, best_cv_acc = _select_best_alpha_cv(
        X_tr_raw, y_tr_raw, path.ccp_alphas
    )

    node_counts = []
    train_errors = []
    cv_errors = 100.0 * (1.0 - cv_accs)
    test_errors = []
    for alpha in unique_alphas:
        clf = DecisionTreeClassifier(
            criterion="entropy",
            ccp_alpha=float(alpha),
            random_state=RANDOM_STATE,
        )
        clf.fit(X_tr_raw, y_tr_raw)
        node_counts.append(int(clf.tree_.node_count))
        train_errors.append(100.0 * (1.0 - clf.score(X_tr_raw, y_tr_raw)))
        test_errors.append(100.0 * (1.0 - clf.score(X_te_raw, y_te_raw)))

    # Huấn luyện cây đã cắt tỉa (Pruned) tại best_alpha
    t0 = time.perf_counter()
    pruned = DecisionTreeClassifier(
        criterion="entropy",
        ccp_alpha=best_alpha,
        random_state=RANDOM_STATE,
    )
    pruned.fit(X_tr_raw, y_tr_raw)
    train_time = time.perf_counter() - t0

    t1 = time.perf_counter()
    pruned_te_pred = pruned.predict(X_te_raw)
    pruned_te_prob = pruned.predict_proba(X_te_raw)[:, 1]
    predict_time = time.perf_counter() - t1

    pruned_tr_acc = float(pruned.score(X_tr_raw, y_tr_raw))
    pruned_metrics_full = compute_metrics(y_te_raw, pruned_te_pred, pruned_te_prob)

    # Đánh giá trên tập Test sạch (114 mẫu không NaN) để so sánh công bằng với kNN, RProp, Least Squares
    clean_test_mask = ~np.isnan(X_te_raw).any(axis=1)
    X_te_clean_eval = X_te_raw[clean_test_mask]
    y_te_clean_eval = y_te_raw[clean_test_mask]
    pruned_clean_pred = pruned.predict(X_te_clean_eval)
    pruned_clean_prob = pruned.predict_proba(X_te_clean_eval)[:, 1]
    pruned_metrics_clean_subset = compute_metrics(
        y_te_clean_eval, pruned_clean_pred, pruned_clean_prob
    )

    # 2) So sánh chiến lược xử lý giá trị thiếu: Native NaN vs Median Imputation vs Drop NaN
    # a) Median Imputation (fit trên Train, transform trên Test -> không data leakage)
    imputer = SimpleImputer(strategy="median")
    X_tr_imp = imputer.fit_transform(X_tr_raw)
    X_te_imp = imputer.transform(X_te_raw)
    imp_path = DecisionTreeClassifier(criterion="entropy", random_state=RANDOM_STATE).cost_complexity_pruning_path(
        X_tr_imp, y_tr_raw
    )
    _, _, imp_alpha, imp_cv_acc = _select_best_alpha_cv(X_tr_imp, y_tr_raw, imp_path.ccp_alphas)
    dt_imp = DecisionTreeClassifier(criterion="entropy", ccp_alpha=imp_alpha, random_state=RANDOM_STATE)
    dt_imp.fit(X_tr_imp, y_tr_raw)
    imp_metrics = compute_metrics(y_te_raw, dt_imp.predict(X_te_imp), dt_imp.predict_proba(X_te_imp)[:, 1])

    # b) Drop NaN (cùng tập 232 Train / 114 Test với kNN, RProp, Least Squares)
    X_tr_drop, y_tr_drop, X_te_drop, y_te_drop, _ = prepare_clean_and_scaled(
        X_tr_raw, y_tr_raw, X_te_raw, y_te_raw, scale=False
    )
    drop_path = DecisionTreeClassifier(criterion="entropy", random_state=RANDOM_STATE).cost_complexity_pruning_path(
        X_tr_drop, y_tr_drop
    )
    _, _, drop_alpha, drop_cv_acc = _select_best_alpha_cv(X_tr_drop, y_tr_drop, drop_path.ccp_alphas)
    dt_drop = DecisionTreeClassifier(criterion="entropy", ccp_alpha=drop_alpha, random_state=RANDOM_STATE)
    dt_drop.fit(X_tr_drop, y_tr_drop)
    drop_metrics = compute_metrics(
        y_te_drop, dt_drop.predict(X_te_drop), dt_drop.predict_proba(X_te_drop)[:, 1]
    )

    root_feat_idx = int(pruned.tree_.feature[0])
    root_feat_name = FEATURE_COLUMNS[root_feat_idx] if root_feat_idx >= 0 else "Leaf"
    root_threshold = float(pruned.tree_.threshold[0])

    if save_outputs:
        # Bảng so sánh Trước vs Sau cắt tỉa
        with open(TABLES_DIR / "dt_pruning_comparison.csv", "w", newline="", encoding="utf-8") as f:
            writer = csv.writer(f)
            writer.writerow(
                [
                    "Variant",
                    "ccp_alpha",
                    "Nodes",
                    "Leaves",
                    "Depth",
                    "Train_Acc",
                    "Train_Error",
                    "Test_Acc_Full144",
                    "Test_Error_Full144",
                    "Test_AUC_Full144",
                ]
            )
            writer.writerow(
                [
                    "Unpruned",
                    "0.0000",
                    unpruned.tree_.node_count,
                    unpruned.get_n_leaves(),
                    unpruned.get_depth(),
                    f"{unpruned_tr_acc:.4f}",
                    f"{1.0 - unpruned_tr_acc:.4f}",
                    f"{unpruned_metrics['Accuracy']:.4f}",
                    f"{unpruned_metrics['Error_Rate']:.4f}",
                    f"{unpruned_metrics['ROC_AUC']:.4f}",
                ]
            )
            writer.writerow(
                [
                    "Pruned (10-fold CV)",
                    f"{best_alpha:.4f}",
                    pruned.tree_.node_count,
                    pruned.get_n_leaves(),
                    pruned.get_depth(),
                    f"{pruned_tr_acc:.4f}",
                    f"{1.0 - pruned_tr_acc:.4f}",
                    f"{pruned_metrics_full['Accuracy']:.4f}",
                    f"{pruned_metrics_full['Error_Rate']:.4f}",
                    f"{pruned_metrics_full['ROC_AUC']:.4f}",
                ]
            )

        # Bảng so sánh xử lý giá trị thiếu
        with open(TABLES_DIR / "dt_missing_comparison.csv", "w", newline="", encoding="utf-8") as f:
            writer = csv.writer(f)
            writer.writerow(
                [
                    "Missing_Strategy",
                    "Train_N",
                    "Test_N",
                    "Nodes",
                    "CV_Acc",
                    "Test_Acc",
                    "Test_Sens",
                    "Test_Spec",
                    "Test_AUC",
                ]
            )
            writer.writerow(
                [
                    "Native NaN (C4.5-like)",
                    len(X_tr_raw),
                    len(X_te_raw),
                    pruned.tree_.node_count,
                    f"{best_cv_acc:.4f}",
                    f"{pruned_metrics_full['Accuracy']:.4f}",
                    f"{pruned_metrics_full['Sensitivity']:.4f}",
                    f"{pruned_metrics_full['Specificity']:.4f}",
                    f"{pruned_metrics_full['ROC_AUC']:.4f}",
                ]
            )
            writer.writerow(
                [
                    "Median Imputation (fit Train)",
                    len(X_tr_imp),
                    len(X_te_imp),
                    dt_imp.tree_.node_count,
                    f"{imp_cv_acc:.4f}",
                    f"{imp_metrics['Accuracy']:.4f}",
                    f"{imp_metrics['Sensitivity']:.4f}",
                    f"{imp_metrics['Specificity']:.4f}",
                    f"{imp_metrics['ROC_AUC']:.4f}",
                ]
            )
            writer.writerow(
                [
                    "Drop NaN Rows",
                    len(X_tr_drop),
                    len(X_te_drop),
                    dt_drop.tree_.node_count,
                    f"{drop_cv_acc:.4f}",
                    f"{drop_metrics['Accuracy']:.4f}",
                    f"{drop_metrics['Sensitivity']:.4f}",
                    f"{drop_metrics['Specificity']:.4f}",
                    f"{drop_metrics['ROC_AUC']:.4f}",
                ]
            )

        # Xuất luật if-then-else cho bác sĩ
        rules_text = export_text(
            pruned,
            feature_names=FEATURE_COLUMNS,
            decimals=2,
            show_weights=True,
        )
        header = (
            "=== LUẬT CÂY QUYẾT ĐỊNH C4.5/J48 SAU CẮT TỈA (ENTROPY) ===\n"
            f"ccp_alpha tối ưu (10-fold CV): {best_alpha:.4f} | CV Acc: {best_cv_acc*100:.2f}%\n"
            f"Số nút: {pruned.tree_.node_count} | Số lá: {pruned.get_n_leaves()} | Độ sâu: {pruned.get_depth()}\n"
            f"Nút gốc: {root_feat_name} <= {root_threshold:.2f}\n"
            f"Test (đầy đủ 144 ca): Acc = {pruned_metrics_full['Accuracy']*100:.2f}%, AUC = {pruned_metrics_full['ROC_AUC']:.4f}\n"
            f"Test (114 ca đủ dữ liệu): Acc = {pruned_metrics_clean_subset['Accuracy']*100:.2f}%, AUC = {pruned_metrics_clean_subset['ROC_AUC']:.4f}\n"
            "----------------------------------------------------------\n"
        )
        (MODELS_DIR / "decision_tree_rules.txt").write_text(header + rules_text, encoding="utf-8")

        # Biểu đồ đường cong quá khớp & cắt tỉa (giống Hình 8.27 Ertel)
        order = np.argsort(node_counts)
        nodes_sorted = np.array(node_counts)[order]
        tr_err_sorted = np.array(train_errors)[order]
        cv_err_sorted = np.array(cv_errors)[order]
        te_err_sorted = np.array(test_errors)[order]

        fig, ax = plt.subplots(figsize=(8.5, 5.0), dpi=300)
        ax.plot(nodes_sorted, tr_err_sorted, "o-", label="Lỗi Train (%)", color="#4C78A8", linewidth=1.8, markersize=4)
        ax.plot(nodes_sorted, cv_err_sorted, "s--", label="Lỗi 10-fold CV (%)", color="#54A24B", linewidth=1.8, markersize=4)
        ax.plot(nodes_sorted, te_err_sorted, "^-", label="Lỗi Test (%)", color="#E45756", linewidth=2.0, markersize=5)
        ax.axvline(
            pruned.tree_.node_count,
            color="#F58518",
            linestyle=":",
            linewidth=2.0,
            label=f"Cây cắt tỉa tối ưu ({pruned.tree_.node_count} nút, α={best_alpha:.4f})",
        )
        ax.set_title("Đường cong quá khớp & cắt tỉa Cây quyết định", fontsize=11, fontweight="bold")
        ax.set_xlabel("Kích thước cây (số nút)")
        ax.set_ylabel("Tỷ lệ lỗi (%)")
        ax.set_ylim(-1, max(float(np.max(te_err_sorted)), float(np.max(cv_err_sorted))) + 6)
        ax.grid(True, linestyle="--", alpha=0.4)
        ax.legend(fontsize=8.5)
        fig.tight_layout()
        fig.savefig(FIGURES_DIR / "dt_pruning_curve.png", dpi=300, bbox_inches="tight")
        plt.close(fig)

        # Vẽ sơ đồ cây quyết định sau cắt tỉa
        fig_w = max(10.0, pruned.get_n_leaves() * 2.4)
        fig_h = max(5.5, (pruned.get_depth() + 1) * 1.8)
        fig, ax = plt.subplots(figsize=(min(fig_w, 20.0), min(fig_h, 12.0)), dpi=300)
        plot_tree(
            pruned,
            feature_names=FEATURE_COLUMNS,
            class_names=["Âm tính (0)", "Viêm ruột thừa (1)"],
            filled=True,
            rounded=True,
            impurity=True,
            proportion=False,
            fontsize=9,
            ax=ax,
        )
        ax.set_title(
            f"Cây quyết định C4.5/J48 sau cắt tỉa (Entropy, {pruned.tree_.node_count} nút, α = {best_alpha:.4f})",
            fontsize=12,
            fontweight="bold",
            pad=12,
        )
        fig.tight_layout()
        fig.savefig(FIGURES_DIR / "decision_tree_pruned.png", dpi=300, bbox_inches="tight")
        plt.close(fig)

    print("=== KẾT QUẢ CÂY QUYẾT ĐỊNH C4.5/J48 (ENTROPY) ===")
    print(f"Nút gốc cây cắt tỉa: {root_feat_name} <= {root_threshold:.2f}")
    print(
        f"Trước cắt tỉa : {unpruned.tree_.node_count:>3} nút (sâu {unpruned.get_depth()}) | "
        f"Train Acc = {unpruned_tr_acc*100:.2f}% | Test(144) Acc = {unpruned_metrics['Accuracy']*100:.2f}% "
        f"(Err = {unpruned_metrics['Error_Rate']*100:.2f}%)"
    )
    print(
        f"Sau cắt tỉa   : {pruned.tree_.node_count:>3} nút (sâu {pruned.get_depth()}, α={best_alpha:.4f}) | "
        f"Train Acc = {pruned_tr_acc*100:.2f}% | 10-fold CV = {best_cv_acc*100:.2f}% | "
        f"Test(144) Acc = {pruned_metrics_full['Accuracy']*100:.2f}% (AUC = {pruned_metrics_full['ROC_AUC']:.4f})"
    )
    print(
        f"Sau cắt tỉa trên tập Test sạch (114 ca): "
        f"Acc = {pruned_metrics_clean_subset['Accuracy']*100:.2f}% | "
        f"Sens = {pruned_metrics_clean_subset['Sensitivity']*100:.2f}% | "
        f"Spec = {pruned_metrics_clean_subset['Specificity']*100:.2f}% | "
        f"AUC = {pruned_metrics_clean_subset['ROC_AUC']:.4f}"
    )
    print(
        f"So sánh missing -> Native NaN: {pruned_metrics_full['Accuracy']*100:.2f}% | "
        f"Median Impute: {imp_metrics['Accuracy']*100:.2f}% | "
        f"Drop NaN (114 ca): {drop_metrics['Accuracy']*100:.2f}%"
    )

    return {
        "name": "Decision Tree (C4.5/J48)",
        "y_test": y_te_clean_eval,
        "y_pred": pruned_clean_pred,
        "y_score": pruned_clean_prob,
        "y_test_full": y_te_raw,
        "y_pred_full": pruned_te_pred,
        "y_score_full": pruned_te_prob,
        "train_time": train_time,
        "predict_time": predict_time,
        "metrics": pruned_metrics_clean_subset,
        "metrics_full": pruned_metrics_full,
        "best_alpha": best_alpha,
        "node_count": int(pruned.tree_.node_count),
    }


if __name__ == "__main__":
    run_decision_tree(save_outputs=True)
