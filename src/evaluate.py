"""Đánh giá mô hình: Confusion Matrix, Sensitivity, Specificity, ROC/AUC, Cost Matrix.

Đầu ra (Giai đoạn 4):
- results/tables/model_comparison.csv & .md
- results/tables/cost_matrix_analysis.csv
- results/figures/confusion_matrices.png (300 DPI)
- results/figures/roc_comparison.png (300 DPI, giống Hình 7.10)
- results/figures/cost_matrix_analysis.png (300 DPI, phân tích Ma trận chi phí Mục 7.3.5)
"""

import csv
from pathlib import Path
from typing import Dict, List

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
from sklearn.metrics import (
    accuracy_score,
    confusion_matrix,
    f1_score,
    precision_score,
    roc_auc_score,
    roc_curve,
)


def compute_metrics(
    y_true: np.ndarray,
    y_pred: np.ndarray,
    y_prob: np.ndarray | None = None,
) -> Dict[str, float]:
    """Tính đầy đủ chỉ số đánh giá y khoa cho bài toán phân loại nhị phân."""
    tn, fp, fn, tp = confusion_matrix(y_true, y_pred).ravel()
    acc = accuracy_score(y_true, y_pred)
    sensitivity = tp / (tp + fn) if (tp + fn) > 0 else 0.0
    specificity = tn / (tn + fp) if (tn + fp) > 0 else 0.0
    auc = roc_auc_score(y_true, y_prob) if y_prob is not None else float("nan")

    return {
        "Accuracy": acc,
        "Error_Rate": 1.0 - acc,
        "Sensitivity": sensitivity,
        "Specificity": specificity,
        "Precision": precision_score(y_true, y_pred, zero_division=0),
        "F1": f1_score(y_true, y_pred, zero_division=0),
        "ROC_AUC": auc,
        "TP": int(tp),
        "TN": int(tn),
        "FP": int(fp),
        "FN": int(fn),
    }


def save_comparison_table(
    results_list: List[Dict],
    csv_path: Path,
    md_path: Path,
) -> None:
    """Xuất bảng so sánh tổng hợp 4 mô hình ra CSV và Markdown."""
    headers = [
        "Model",
        "Test_N",
        "Accuracy_Pct",
        "Error_Pct",
        "Sensitivity_Pct",
        "Specificity_Pct",
        "Precision_Pct",
        "F1_Pct",
        "ROC_AUC",
        "TP",
        "TN",
        "FP_FalseSurgery",
        "FN_Missed",
        "Train_ms",
        "Predict_ms",
    ]

    rows = []
    for res in results_list:
        m = res["metrics"]
        rows.append(
            [
                res["name"],
                len(res["y_test"]),
                f"{m['Accuracy']*100:.2f}",
                f"{m['Error_Rate']*100:.2f}",
                f"{m['Sensitivity']*100:.2f}",
                f"{m['Specificity']*100:.2f}",
                f"{m['Precision']*100:.2f}",
                f"{m['F1']*100:.2f}",
                f"{m['ROC_AUC']:.4f}",
                m["TP"],
                m["TN"],
                m["FP"],
                m["FN"],
                f"{res['train_time']*1000:.2f}",
                f"{res['predict_time']*1000:.2f}",
            ]
        )
        # Bổ sung thêm dòng đánh giá trên toàn bộ 144 ca (có NaN) riêng cho Decision Tree
        if "metrics_full" in res:
            mf = res["metrics_full"]
            rows.append(
                [
                    f"{res['name']} [Full Test]",
                    len(res["y_test_full"]),
                    f"{mf['Accuracy']*100:.2f}",
                    f"{mf['Error_Rate']*100:.2f}",
                    f"{mf['Sensitivity']*100:.2f}",
                    f"{mf['Specificity']*100:.2f}",
                    f"{mf['Precision']*100:.2f}",
                    f"{mf['F1']*100:.2f}",
                    f"{mf['ROC_AUC']:.4f}",
                    mf["TP"],
                    mf["TN"],
                    mf["FP"],
                    mf["FN"],
                    f"{res['train_time']*1000:.2f}",
                    f"{res['predict_time']*1000:.2f}",
                ]
            )

    with open(csv_path, "w", newline="", encoding="utf-8") as f:
        writer = csv.writer(f)
        writer.writerow(headers)
        writer.writerows(rows)

    with open(md_path, "w", encoding="utf-8") as f:
        f.write("| " + " | ".join(headers) + " |\n")
        f.write("|" + "|".join(["---"] + ["---:"] * (len(headers) - 1)) + "|\n")
        for r in rows:
            f.write("| " + " | ".join(str(x) for x in r) + " |\n")


def plot_confusion_matrices(results_list: List[Dict], save_path: Path) -> None:
    """Vẽ lưới 2x2 Ma trận nhầm lẫn của cả 4 mô hình trên cùng tập Test sạch (114 ca)."""
    fig, axes = plt.subplots(2, 2, figsize=(11.5, 9.2), dpi=300)
    axes_flat = axes.ravel()

    cell_tags = [["TN\n(Đúng âm tính)", "FP\n(Mổ nhầm)"], ["FN\n(Bỏ sót bệnh)", "TP\n(Đúng dương tính)"]]

    for ax, res in zip(axes_flat, results_list):
        cm = confusion_matrix(res["y_test"], res["y_pred"])
        m = res["metrics"]
        im = ax.imshow(cm, cmap="Blues", vmin=0, vmax=max(int(cm.max()), 1))

        ax.set_title(
            f"{res['name']}\nAcc={m['Accuracy']*100:.1f}% | Sens={m['Sensitivity']*100:.1f}% | Spec={m['Specificity']*100:.1f}%",
            fontsize=10.5,
            fontweight="bold",
            pad=8,
        )
        ax.set_xticks([0, 1])
        ax.set_yticks([0, 1])
        ax.set_xticklabels(["Dự đoán: Âm (0)", "Dự đoán: Viêm (1)"], fontsize=9)
        ax.set_yticklabels(["Thực tế: Âm (0)", "Thực tế: Viêm (1)"], fontsize=9)

        thresh = cm.max() * 0.55
        for i in range(2):
            for j in range(2):
                val = int(cm[i, j])
                pct = 100.0 * val / cm.sum()
                color = "white" if val > thresh else "black"
                ax.text(
                    j,
                    i,
                    f"{val} ({pct:.1f}%)\n{cell_tags[i][j]}",
                    ha="center",
                    va="center",
                    fontsize=9,
                    fontweight="bold",
                    color=color,
                )
        fig.colorbar(im, ax=ax, fraction=0.046, pad=0.04)

    fig.suptitle(
        "Ma trận nhầm lẫn của 4 thuật toán trên cùng tập Test sạch (n = 114 ca)",
        fontsize=12.5,
        fontweight="bold",
        y=0.99,
    )
    fig.tight_layout()
    fig.savefig(save_path, dpi=300, bbox_inches="tight")
    plt.close(fig)


def plot_roc_comparison(results_list: List[Dict], save_path: Path) -> None:
    """Vẽ đường cong ROC chung của 4 mô hình kèm AUC (tương ứng Hình 7.10 Ertel)."""
    fig, ax = plt.subplots(figsize=(8.2, 6.4), dpi=300)
    colors = ["#4C78A8", "#54A24B", "#F58518", "#E45756"]
    linestyles = ["-", "--", "-.", "-"]

    for res, color, ls in zip(results_list, colors, linestyles):
        fpr, tpr, _ = roc_curve(res["y_test"], res["y_score"])
        auc = res["metrics"]["ROC_AUC"]
        ax.plot(
            fpr,
            tpr,
            color=color,
            linestyle=ls,
            linewidth=2.2,
            label=f"{res['name']} (AUC = {auc:.4f})",
        )
        # Đánh dấu điểm hoạt động tại ngưỡng mặc định 0.50
        m = res["metrics"]
        op_fpr = 1.0 - m["Specificity"]
        op_tpr = m["Sensitivity"]
        ax.scatter([op_fpr], [op_tpr], color=color, s=45, zorder=5, edgecolor="black", linewidth=0.7)

    ax.plot([0, 1], [0, 1], color="gray", linestyle=":", linewidth=1.4, label="Phân loại ngẫu nhiên (AUC = 0.5000)")
    ax.set_title("So sánh đường cong ROC của 4 mô hình", fontsize=12, fontweight="bold")
    ax.set_xlabel("Tỷ lệ Dương tính giả — FPR = 1 − Specificity (Mổ nhầm)")
    ax.set_ylabel("Tỷ lệ Dương tính thật — TPR = Sensitivity (Phát hiện đúng)")
    ax.set_xlim(-0.02, 1.02)
    ax.set_ylim(-0.02, 1.02)
    ax.grid(True, linestyle="--", alpha=0.4)
    ax.legend(loc="lower right", fontsize=9, frameon=True)

    fig.tight_layout()
    fig.savefig(save_path, dpi=300, bbox_inches="tight")
    plt.close(fig)


def analyze_cost_matrix(
    y_true: np.ndarray,
    y_prob: np.ndarray,
    model_name: str,
    cost_ratios: List[float],
    save_fig_path: Path,
    save_csv_path: Path,
) -> None:
    """Phân tích Ma trận chi phí (Mục 7.3.5, Bảng 7.3 Ertel).

    Ma trận chi phí: C_FN = k1 = 1.0 (bỏ sót bệnh), C_FP = k2 = k (mổ nhầm).
    Tỷ lệ k = k2 / k1:
    - k = 0.2: chi phí bỏ sót bệnh cao gấp 5 lần mổ nhầm -> ngưỡng Bayes tau* = k/(1+k) = 0.167
    - k = 0.5: chi phí bỏ sót bệnh cao gấp 2 lần mổ nhầm -> ngưỡng Bayes tau* = 0.333
    - k = 1.0: chi phí bằng nhau -> ngưỡng Bayes tau* = 0.500
    """
    thresholds = np.linspace(0.05, 0.95, 91)
    rows = []

    fig, axes = plt.subplots(1, 2, figsize=(13.0, 5.0), dpi=300)
    palette = ["#E45756", "#F58518", "#4C78A8", "#54A24B", "#B279A2"]

    bayes_fns, bayes_fps, labels_k = [], [], []

    for k, color in zip(cost_ratios, palette):
        tau_bayes = k / (1.0 + k)
        costs = []
        for tau in thresholds:
            pred = (y_prob >= tau).astype(int)
            tn, fp, fn, tp = confusion_matrix(y_true, pred).ravel()
            # Chi phí trung bình trên mỗi bệnh nhân: (k * FP + 1 * FN) / N
            costs.append((k * fp + 1.0 * fn) / len(y_true))

        # Đánh giá tại ngưỡng Bayes và ngưỡng mặc định 0.50
        pred_bayes = (y_prob >= tau_bayes).astype(int)
        tn_b, fp_b, fn_b, tp_b = confusion_matrix(y_true, pred_bayes).ravel()
        cost_bayes = (k * fp_b + 1.0 * fn_b) / len(y_true)

        pred_def = (y_prob >= 0.5).astype(int)
        _, fp_d, fn_d, _ = confusion_matrix(y_true, pred_def).ravel()
        cost_def = (k * fp_d + 1.0 * fn_d) / len(y_true)

        sens_b = tp_b / (tp_b + fn_b) if (tp_b + fn_b) > 0 else 0.0
        spec_b = tn_b / (tn_b + fp_b) if (tn_b + fp_b) > 0 else 0.0

        rows.append(
            {
                "CostRatio_k_FP_over_FN": k,
                "FN_to_FP_Severity": round(1.0 / k, 2),
                "Bayes_Threshold": round(tau_bayes, 4),
                "Cost_at_Default_0.50": round(cost_def, 4),
                "Cost_at_Bayes": round(cost_bayes, 4),
                "Cost_Reduction_Pct": round(100.0 * (cost_def - cost_bayes) / cost_def, 2) if cost_def > 0 else 0.0,
                "FP_Bayes": int(fp_b),
                "FN_Bayes": int(fn_b),
                "Sensitivity_Bayes_Pct": round(sens_b * 100.0, 2),
                "Specificity_Bayes_Pct": round(spec_b * 100.0, 2),
            }
        )

        bayes_fns.append(int(fn_b))
        bayes_fps.append(int(fp_b))
        labels_k.append(f"k={k}\n(τ*={tau_bayes:.2f})")

        axes[0].plot(thresholds, costs, color=color, linewidth=1.9, label=f"k = {k} (τ* = {tau_bayes:.2f})")
        axes[0].scatter([tau_bayes], [cost_bayes], color=color, s=45, zorder=5, edgecolor="black", linewidth=0.7)

    axes[0].axvline(0.5, color="gray", linestyle="--", linewidth=1.2, label="Ngưỡng mặc định 0.50")
    axes[0].set_title(f"Chi phí kỳ vọng theo ngưỡng ({model_name})", fontsize=11, fontweight="bold")
    axes[0].set_xlabel("Ngưỡng xác suất τ")
    axes[0].set_ylabel("Chi phí kỳ vọng / bệnh nhân")
    axes[0].grid(True, linestyle="--", alpha=0.4)
    axes[0].legend(fontsize=8.2)

    # Panel 2: Dịch chuyển số ca Bỏ sót (FN) vs Mổ nhầm (FP) tại ngưỡng tối ưu Bayes
    x_pos = np.arange(len(cost_ratios))
    width = 0.35
    b_fn = axes[1].bar(x_pos - width / 2, bayes_fns, width, label="FN — Bỏ sót bệnh", color="#E45756", edgecolor="black", linewidth=0.6)
    b_fp = axes[1].bar(x_pos + width / 2, bayes_fps, width, label="FP — Mổ nhầm", color="#4C78A8", edgecolor="black", linewidth=0.6)
    axes[1].set_title("Đánh đổi Bỏ sót bệnh (FN) vs Mổ nhầm (FP) theo tỷ lệ chi phí k", fontsize=11, fontweight="bold")
    axes[1].set_xticks(x_pos)
    axes[1].set_xticklabels(labels_k, fontsize=8.5)
    axes[1].set_ylabel("Số ca trên tập Test (n = 114)")
    axes[1].set_ylim(0, max(max(bayes_fns), max(bayes_fps)) + 8)
    axes[1].grid(axis="y", linestyle="--", alpha=0.4)
    axes[1].legend(fontsize=9)

    for bars_group in (b_fn, b_fp):
        for bar in bars_group:
            h = int(bar.get_height())
            axes[1].text(
                bar.get_x() + bar.get_width() / 2,
                h + 0.8,
                str(h),
                ha="center",
                va="bottom",
                fontsize=8.5,
                fontweight="bold",
            )

    fig.tight_layout()
    fig.savefig(save_fig_path, dpi=300, bbox_inches="tight")
    plt.close(fig)

    with open(save_csv_path, "w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=list(rows[0].keys()))
        writer.writeheader()
        writer.writerows(rows)
