"""One row per scenario: model selected in the submitted article.

Source of truth: 'Artigo MBL2 ML Einstein_submetido.md' (Results/Discussion):
  - MBL2-Haplotypes-Clinical      -> MLP
  - MBL2-Variants-Demographics    -> DT
  - MBL2_Significant_Cytokines    -> DT
  - MBL2_Cytokines                -> no model met selection criteria

Additive only: reads existing metric tables + calibration-DCA outputs,
writes calibration_best_models/results/best_models_summary.csv.

Run: python calibration_best_models/5_summarize_best_models.py
"""
from pathlib import Path

import pandas as pd

HERE = Path(__file__).resolve().parent
REPO_ROOT = HERE.parent
RESULTS = HERE / "results"

SCENARIOS = {
    "clinical_dataset": ("MBL2-Haplotypes-Clinical", "df_RUS_K6_PCA.csv", "MLP", "selected"),
    "MBL2_ILs_dataset": ("MBL2-Haplotypes-ILs", "df_RUS_K6_PCA.csv", "", "no model met selection criteria"),
    "MBL2_ILs_significant_variants": ("MBL2_Significant_Cytokines", "df_RUS_K4_PCA.csv", "DT", "selected"),
    "MBL2_non_clinical_dataset": ("MBL2-Variants-Demographics", "df_RUS_K5_PCA.csv", "DT", "selected"),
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
    for scenario, (manuscript, dataset, model, status) in SCENARIOS.items():
        ranking = pd.read_csv(REPO_ROOT / scenario / "models" / "ranking_bootstrap_632_fullX.csv")
        metrics = pd.read_csv(REPO_ROOT / scenario / "models" / "evaluation_bootstrap_632_fullX.csv")

        if model:
            rank_row = ranking.loc[ranking["classifier"] == model]
            rank = int(rank_row["Rank"].iloc[0]) if not rank_row.empty else ""
            m = metrics.loc[metrics["classifier"] == model].iloc[0]
            metric_values = {k: m[col] for k, col in METRIC_COLUMNS.items()}
        else:
            rank = ""
            metric_values = {k: "" for k in METRIC_COLUMNS}

        tag = Path(dataset).stem
        results = Path("calibration_best_models") / "results" / scenario
        row_out = {
            "scenario": scenario,
            "manuscript_name": manuscript,
            "dataset": dataset,
            "article_model": model,
            "article_status": status,
            "bootstrap_rank": rank,
            **metric_values,
            "calibration_png": str(results / f"calibration_{tag}_{model}.png") if model else "",
            "dca_png": str(results / f"dca_{tag}_{model}.png") if model else "",
            "dca_csv": str(results / f"dca_{tag}_{model}.csv") if model else "",
        }
        rows.append(row_out)

    out = pd.DataFrame(rows)
    out_path = RESULTS / "best_models_summary.csv"
    out.to_csv(out_path, index=False)
    print(out[["scenario", "article_model", "article_status", "g_mean", "auc_roc"]].to_string(index=False))
    print(f"[done] {out_path}")


if __name__ == "__main__":
    main()
