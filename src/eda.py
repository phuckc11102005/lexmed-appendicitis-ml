"""Phân tích dữ liệu khám phá (EDA): thống kê mô tả, giá trị thiếu, phân bố lớp và ma trận tương quan.

Đầu ra (Giai đoạn 1):
- results/tables/descriptive_stats.csv & .md
- results/tables/correlation_matrix.csv
- results/tables/target_correlations.csv
- results/figures/class_distribution.png (300 DPI)
- results/figures/correlation_heatmap.png (300 DPI)
"""

import csv
from pathlib import Path
from typing import List, Tuple

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

from src.config import FEATURE_COLUMNS, FIGURES_DIR, TABLES_DIR
from src.data_loader import load_raw_dataset, load_train_test_raw

DISPLAY_COLUMNS = FEATURE_COLUMNS + ["Appendicitis"]


def compute_descriptive_stats(data: np.ndarray, col_names: List[str]) -> List[dict]:
    """Tính thống kê mô tả và tỷ lệ giá trị thiếu cho từng cột."""
    n_total = data.shape[0]
    rows = []
    for idx, name in enumerate(col_names):
        col = data[:, idx]
        valid = col[~np.isnan(col)]
        n_valid = int(len(valid))
        n_missing = int(n_total - n_valid)
        missing_pct = 100.0 * n_missing / n_total

        rows.append(
            {
                "Feature": name,
                "ValidCount": n_valid,
                "MissingCount": n_missing,
                "MissingPct": round(missing_pct, 2),
                "Mean": round(float(np.mean(valid)), 4),
                "Std": round(float(np.std(valid, ddof=1)), 4),
                "Min": round(float(np.min(valid)), 4),
                "Q25": round(float(np.percentile(valid, 25)), 4),
                "Median": round(float(np.median(valid)), 4),
                "Q75": round(float(np.percentile(valid, 75)), 4),
                "Max": round(float(np.max(valid)), 4),
            }
        )
    return rows


def compute_pairwise_pearson(data: np.ndarray) -> np.ndarray:
    """Tính ma trận tương quan Pearson 16x16 theo từng cặp quan sát hợp lệ (pairwise complete)."""
    n_cols = data.shape[1]
    corr = np.eye(n_cols, dtype=np.float64)
    for i in range(n_cols):
        for j in range(i + 1, n_cols):
            mask = ~np.isnan(data[:, i]) & ~np.isnan(data[:, j])
            x_i = data[mask, i]
            x_j = data[mask, j]
            if len(x_i) < 2 or np.std(x_i) == 0 or np.std(x_j) == 0:
                r = 0.0
            else:
                r = float(np.corrcoef(x_i, x_j)[0, 1])
            corr[i, j] = r
            corr[j, i] = r
    return corr


def save_descriptive_tables(stats_rows: List[dict], csv_path: Path, md_path: Path) -> None:
    """Lưu bảng thống kê mô tả ra CSV và Markdown."""
    fieldnames = list(stats_rows[0].keys())
    with open(csv_path, "w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=fieldnames)
        writer.writeheader()
        writer.writerows(stats_rows)

    with open(md_path, "w", encoding="utf-8") as f:
        f.write("| " + " | ".join(fieldnames) + " |\n")
        f.write("|" + "|".join(["---"] + ["---:"] * (len(fieldnames) - 1)) + "|\n")
        for row in stats_rows:
            vals = [str(row[k]) for k in fieldnames]
            f.write("| " + " | ".join(vals) + " |\n")


def save_correlation_tables(
    corr: np.ndarray,
    col_names: List[str],
    corr_csv_path: Path,
    target_csv_path: Path,
) -> Tuple[List[Tuple[str, float]], List[Tuple[str, str, float]]]:
    """Lưu ma trận tương quan 16x16 và bảng xếp hạng tương quan với Appendicitis."""
    with open(corr_csv_path, "w", newline="", encoding="utf-8") as f:
        writer = csv.writer(f)
        writer.writerow(["Feature"] + col_names)
        for i, name in enumerate(col_names):
            writer.writerow([name] + [f"{corr[i, j]:.4f}" for j in range(len(col_names))])

    target_idx = len(col_names) - 1
    target_corrs = [
        (col_names[i], float(corr[i, target_idx])) for i in range(target_idx)
    ]
    target_corrs.sort(key=lambda item: abs(item[1]), reverse=True)

    with open(target_csv_path, "w", newline="", encoding="utf-8") as f:
        writer = csv.writer(f)
        writer.writerow(["Rank", "Feature", "Pearson_r", "Abs_r"])
        for rank, (feat, r_val) in enumerate(target_corrs, start=1):
            writer.writerow([rank, feat, f"{r_val:.4f}", f"{abs(r_val):.4f}"])

    feature_pairs = []
    for i in range(target_idx):
        for j in range(i + 1, target_idx):
            feature_pairs.append((col_names[i], col_names[j], float(corr[i, j])))
    feature_pairs.sort(key=lambda item: abs(item[2]), reverse=True)

    return target_corrs, feature_pairs


def plot_class_distribution(
    y_all: np.ndarray,
    y_train: np.ndarray,
    y_test: np.ndarray,
    out_path: Path,
) -> None:
    """Vẽ phân bố nhãn Appendicitis trên toàn tập và trên tập Train/Test."""
    fig, axes = plt.subplots(1, 2, figsize=(11, 4.5), dpi=300)

    # Panel 1: Toàn bộ dữ liệu
    counts_all = [int(np.sum(y_all == 0)), int(np.sum(y_all == 1))]
    pcts_all = [100.0 * c / len(y_all) for c in counts_all]
    labels = ["Âm tính (0)", "Viêm ruột thừa (1)"]
    colors = ["#4C78A8", "#E45756"]

    bars = axes[0].bar(labels, counts_all, color=colors, width=0.55, edgecolor="black", linewidth=0.6)
    axes[0].set_title(f"Phân bố lớp toàn bộ dữ liệu (n = {len(y_all)})", fontsize=11, fontweight="bold")
    axes[0].set_ylabel("Số ca bệnh")
    axes[0].set_ylim(0, max(counts_all) * 1.18)
    axes[0].grid(axis="y", linestyle="--", alpha=0.4)
    for bar, cnt, pct in zip(bars, counts_all, pcts_all):
        axes[0].text(
            bar.get_x() + bar.get_width() / 2,
            cnt + 5,
            f"{cnt}\n({pct:.1f}%)",
            ha="center",
            va="bottom",
            fontsize=9.5,
            fontweight="bold",
        )

    # Panel 2: Chia Stratified 2/3 Train - 1/3 Test
    splits = ["Train (2/3)", "Test (1/3)"]
    neg_counts = [int(np.sum(y_train == 0)), int(np.sum(y_test == 0))]
    pos_counts = [int(np.sum(y_train == 1)), int(np.sum(y_test == 1))]
    x_pos = np.arange(len(splits))
    width = 0.34

    b0 = axes[1].bar(x_pos - width / 2, neg_counts, width, label="Âm tính (0)", color=colors[0], edgecolor="black", linewidth=0.6)
    b1 = axes[1].bar(x_pos + width / 2, pos_counts, width, label="Viêm ruột thừa (1)", color=colors[1], edgecolor="black", linewidth=0.6)
    axes[1].set_title("Phân bố lớp sau chia Stratified Train / Test", fontsize=11, fontweight="bold")
    axes[1].set_xticks(x_pos)
    axes[1].set_xticklabels(splits)
    axes[1].set_ylabel("Số ca bệnh")
    axes[1].set_ylim(0, max(pos_counts) * 1.22)
    axes[1].grid(axis="y", linestyle="--", alpha=0.4)
    axes[1].legend(frameon=True)

    totals = [len(y_train), len(y_test)]
    for bars_group in (b0, b1):
        for bar, tot in zip(bars_group, totals):
            h = bar.get_height()
            axes[1].text(
                bar.get_x() + bar.get_width() / 2,
                h + 3,
                f"{int(h)}\n({100.0 * h / tot:.1f}%)",
                ha="center",
                va="bottom",
                fontsize=8.5,
            )

    fig.tight_layout()
    fig.savefig(out_path, dpi=300, bbox_inches="tight")
    plt.close(fig)


def plot_correlation_heatmap(corr: np.ndarray, col_names: List[str], out_path: Path) -> None:
    """Vẽ heatmap ma trận tương quan 16x16 (giá trị thực r và giá trị tuyệt đối |r|, giống Hình 8.6)."""
    fig, axes = plt.subplots(1, 2, figsize=(18, 8.2), dpi=300)
    n = len(col_names)

    # Panel 1: Giá trị thực r trong [-1, 1]
    im1 = axes[0].imshow(corr, cmap="RdBu_r", vmin=-1.0, vmax=1.0, aspect="equal")
    axes[0].set_title("Ma trận tương quan Pearson (giá trị thực r)", fontsize=12, fontweight="bold", pad=12)
    axes[0].set_xticks(range(n))
    axes[0].set_yticks(range(n))
    axes[0].set_xticklabels(col_names, rotation=45, ha="right", fontsize=8.5)
    axes[0].set_yticklabels(col_names, fontsize=8.5)
    for i in range(n):
        for j in range(n):
            val = corr[i, j]
            txt_color = "white" if abs(val) > 0.55 else "black"
            axes[0].text(j, i, f"{val:.2f}", ha="center", va="center", fontsize=6.5, color=txt_color)
    fig.colorbar(im1, ax=axes[0], fraction=0.046, pad=0.04, label="Hệ số tương quan r")

    # Panel 2: Giá trị tuyệt đối |r| trong [0, 1] (đối chiếu Hình 8.6 Ertel)
    abs_corr = np.abs(corr)
    im2 = axes[1].imshow(abs_corr, cmap="YlOrRd", vmin=0.0, vmax=1.0, aspect="equal")
    axes[1].set_title("Cường độ tương quan tuyệt đối |r|", fontsize=12, fontweight="bold", pad=12)
    axes[1].set_xticks(range(n))
    axes[1].set_yticks(range(n))
    axes[1].set_xticklabels(col_names, rotation=45, ha="right", fontsize=8.5)
    axes[1].set_yticklabels(col_names, fontsize=8.5)
    for i in range(n):
        for j in range(n):
            val = abs_corr[i, j]
            txt_color = "white" if val > 0.6 else "black"
            axes[1].text(j, i, f"{val:.2f}", ha="center", va="center", fontsize=6.5, color=txt_color)
    fig.colorbar(im2, ax=axes[1], fraction=0.046, pad=0.04, label="Cường độ |r|")

    fig.tight_layout()
    fig.savefig(out_path, dpi=300, bbox_inches="tight")
    plt.close(fig)


def run_eda() -> None:
    """Chạy toàn bộ pipeline EDA cho Giai đoạn 1."""
    FIGURES_DIR.mkdir(parents=True, exist_ok=True)
    TABLES_DIR.mkdir(parents=True, exist_ok=True)

    X_all, y_all = load_raw_dataset()
    _, y_train, _, y_test = load_train_test_raw()
    data_all = np.column_stack([X_all, y_all.astype(np.float64)])

    rows_with_missing = int(np.sum(np.isnan(X_all).any(axis=1)))
    complete_rows = int(len(X_all) - rows_with_missing)

    print("=== TỔNG QUAN BỘ DỮ LIỆU ===")
    print(f"Tổng số ca: {len(X_all)} | Số đặc trưng: {X_all.shape[1]}")
    print(f"Viêm ruột thừa (1): {int(np.sum(y_all == 1))} ({100.0 * np.mean(y_all):.2f}%)")
    print(f"Âm tính        (0): {int(np.sum(y_all == 0))} ({100.0 * (1 - np.mean(y_all)):.2f}%)")
    print(
        f"Số ca đủ 15 đặc trưng: {complete_rows}/{len(X_all)} ({100.0 * complete_rows / len(X_all):.2f}%) | "
        f"Thiếu >=1 giá trị: {rows_with_missing} ({100.0 * rows_with_missing / len(X_all):.2f}%)"
    )

    # 1.1 Thống kê mô tả & giá trị thiếu
    stats_rows = compute_descriptive_stats(data_all, DISPLAY_COLUMNS)
    save_descriptive_tables(
        stats_rows,
        TABLES_DIR / "descriptive_stats.csv",
        TABLES_DIR / "descriptive_stats.md",
    )
    print("\n=== TOP CỘT CÓ GIÁ TRỊ THIẾU ===")
    missing_sorted = sorted(stats_rows, key=lambda r: r["MissingCount"], reverse=True)
    for row in missing_sorted:
        if row["MissingCount"] > 0:
            print(f"  - {row['Feature']:<24}: {row['MissingCount']:>2} ({row['MissingPct']:>5.2f}%)")

    # Biểu đồ phân bố lớp
    plot_class_distribution(y_all, y_train, y_test, FIGURES_DIR / "class_distribution.png")

    # 1.2 Ma trận tương quan 16x16
    corr = compute_pairwise_pearson(data_all)
    target_corrs, feature_pairs = save_correlation_tables(
        corr,
        DISPLAY_COLUMNS,
        TABLES_DIR / "correlation_matrix.csv",
        TABLES_DIR / "target_correlations.csv",
    )
    plot_correlation_heatmap(corr, DISPLAY_COLUMNS, FIGURES_DIR / "correlation_heatmap.png")

    print("\n=== TOP ĐẶC TRƯNG TƯƠNG QUAN MẠNH NHẤT VỚI APPENDICITIS ===")
    for feat, r_val in target_corrs[:8]:
        print(f"  - {feat:<24}: r = {r_val:+.4f} (|r| = {abs(r_val):.4f})")

    print("\n=== TOP CẶP ĐẶC TRƯNG TƯƠNG QUAN CHÉO CAO NHẤT ===")
    for f1, f2, r_val in feature_pairs[:6]:
        print(f"  - {f1} <-> {f2}: r = {r_val:+.4f}")

    print("\n[OK] Đã xuất đầy đủ bảng và biểu đồ EDA vào results/tables/ và results/figures/.")


if __name__ == "__main__":
    run_eda()
