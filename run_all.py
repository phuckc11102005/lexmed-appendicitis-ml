"""Điểm vào chính để chạy toàn bộ pipeline thực nghiệm phân loại viêm ruột thừa (Giai đoạn 1–4)."""

from src.config import COST_RATIOS, FIGURES_DIR, TABLES_DIR
from src.eda import run_eda
from src.evaluate import (
    analyze_cost_matrix,
    plot_confusion_matrices,
    plot_roc_comparison,
    save_comparison_table,
)
from src.models.decision_tree import run_decision_tree
from src.models.knn import run_knn
from src.models.least_squares import run_least_squares
from src.models.rprop_mlp import run_rprop_mlp


def main() -> None:
    FIGURES_DIR.mkdir(parents=True, exist_ok=True)
    TABLES_DIR.mkdir(parents=True, exist_ok=True)

    print("==========================================================")
    print("  BẮT ĐẦU PIPELINE THỰC NGHIỆM CHẨN ĐOÁN VIÊM RUỘT THỪA  ")
    print("==========================================================\n")

    # Giai đoạn 1: EDA
    run_eda()
    print()

    # Giai đoạn 2: Baseline (Least Squares & Decision Tree C4.5/J48)
    res_ls = run_least_squares(save_outputs=True)
    print()
    res_dt = run_decision_tree(save_outputs=True)
    print()

    # Giai đoạn 3: kNN & RProp MLP
    res_knn = run_knn(save_outputs=True)
    print()
    res_rprop = run_rprop_mlp(save_outputs=True)
    print()

    # Giai đoạn 4: Đánh giá tổng hợp, Ma trận nhầm lẫn, ROC & Ma trận chi phí
    results_list = [res_ls, res_dt, res_knn, res_rprop]

    save_comparison_table(
        results_list,
        csv_path=TABLES_DIR / "model_comparison.csv",
        md_path=TABLES_DIR / "model_comparison.md",
    )
    plot_confusion_matrices(results_list, save_path=FIGURES_DIR / "confusion_matrices.png")
    plot_roc_comparison(results_list, save_path=FIGURES_DIR / "roc_comparison.png")

    # Chọn mô hình có ROC-AUC cao nhất để phân tích Ma trận chi phí (Mục 7.3.5)
    best_auc_model = max(results_list, key=lambda r: r["metrics"]["ROC_AUC"])
    analyze_cost_matrix(
        y_true=best_auc_model["y_test"],
        y_prob=best_auc_model["y_score"],
        model_name=best_auc_model["name"],
        cost_ratios=COST_RATIOS,
        save_fig_path=FIGURES_DIR / "cost_matrix_analysis.png",
        save_csv_path=TABLES_DIR / "cost_matrix_analysis.csv",
    )

    print("=== TỔNG HỢP SO SÁNH 4 MÔ HÌNH (CÙNG TẬP TEST SẠCH n=114) ===")
    for r in results_list:
        m = r["metrics"]
        print(
            f"  - {r['name']:<26}: Acc={m['Accuracy']*100:5.2f}% | "
            f"Sens={m['Sensitivity']*100:5.2f}% | Spec={m['Specificity']*100:5.2f}% | "
            f"AUC={m['ROC_AUC']:.4f} | FP={m['FP']:>2} | FN={m['FN']:>2}"
        )
    print(f"\nMô hình có ROC-AUC cao nhất dùng cho phân tích Ma trận chi phí: {best_auc_model['name']}")
    print("==========================================================")
    print("  HOÀN TẤT TOÀN BỘ PIPELINE — KẾT QUẢ LƯU TẠI results/    ")
    print("==========================================================")


if __name__ == "__main__":
    main()
