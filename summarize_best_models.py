"""One-row-per-scenario summary of the best model (by Bootstrap .632+ G-Mean).

Additive only: reads existing ranking/metric tables and calibration-DCA outputs,
writes best_models_summary.csv at the repo root.

Run from repo root: python summarize_best_models.py
"""
import os

import pandas as pd

SCENARIOS = {
    "clinical_dataset": ("MBL2-Haplotypes-Clinical", "df_RUS_K6_PCA.csv"),
    "MBL2_ILs_dataset": ("MBL2-Haplotypes-ILs", "df_RUS_K6_PCA.csv"),
    "MBL2_ILs_significant_variants": ("MBL2_ILs_significant_variants", "df_RUS_K4_PCA.csv"),
    "MBL2_non_clinical_dataset": ("MBL2-Variants-Demographics", "df_RUS_K5_PCA.csv"),
}

METRIC_COLUMNS = {
    "g_mean": "Bootstrap .632+ (G-Mean)",
    "accuracy": "Bootstrap .632+ (Accuracy)",
    "precision": "Bootstrap .632+ (Precision)",
    "recall": "Bootstrap .632+ (Recall)",
    "f1": "Bootstrap .632+ (F1)",
    "auc_roc": "Bootstrap .632+ (AUC-ROC)",
}


def main():
    rows = []
    for scenario, (manuscript, dataset) in SCENARIOS.items():
        ranking = pd.read_csv(os.path.join(scenario, "models", "ranking_bootstrap_632_fullX.csv"))
        best = ranking.sort_values("Rank").iloc[0]
        model = str(best["classifier"])

        metrics = pd.read_csv(os.path.join(scenario, "models", "evaluation_bootstrap_632_fullX.csv"))
        row = metrics.loc[metrics["classifier"] == model].iloc[0]

        tag = os.path.splitext(dataset)[0]
        results = os.path.join(scenario, "results")
        row_out = {
            "scenario": scenario,
            "manuscript_name": manuscript,
            "dataset": dataset,
            "best_model": model,
            "rank": int(best["Rank"]),
            "g_mean": row[METRIC_COLUMNS["g_mean"]],
            "accuracy": row[METRIC_COLUMNS["accuracy"]],
            "precision": row[METRIC_COLUMNS["precision"]],
            "recall": row[METRIC_COLUMNS["recall"]],
            "f1": row[METRIC_COLUMNS["f1"]],
            "auc_roc": row[METRIC_COLUMNS["auc_roc"]],
            "calibration_png": os.path.join(results, f"calibration_{tag}_{model}.png"),
            "dca_png": os.path.join(results, f"dca_{tag}_{model}.png"),
            "dca_csv": os.path.join(results, f"dca_{tag}_{model}.csv"),
        }
        rows.append(row_out)

    out = pd.DataFrame(rows)
    out_path = "best_models_summary.csv"
    out.to_csv(out_path, index=False)
    print(out[["scenario", "best_model", "g_mean", "auc_roc"]].to_string(index=False))
    print(f"[done] {out_path}")


if __name__ == "__main__":
    main()
