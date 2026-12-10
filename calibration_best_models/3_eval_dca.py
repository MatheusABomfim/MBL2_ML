"""DCA summary for all models in all scenarios, merged with calibration metrics.

Writes calibration_best_models/results/dca_summary.csv.
Run: python calibration_best_models/3_eval_dca.py
"""
from pathlib import Path

import numpy as np
import pandas as pd

HERE = Path(__file__).resolve().parent
RESULTS = HERE / "results"

SCENARIOS = {
    "clinical_dataset": ("df_RUS_K6_PCA", "MLP"),
    "MBL2_ILs_dataset": ("df_RUS_K6_PCA", ""),
    "MBL2_ILs_significant_variants": ("df_RUS_K4_PCA", "DT"),
    "MBL2_non_clinical_dataset": ("df_RUS_K5_PCA", "DT"),
}
MODELS = ["DT", "GB", "LR", "MLP", "NB", "RF", "SVM", "KNN", "AB"]


def dca_stats(path):
    d = pd.read_csv(path)
    t = d["threshold"].values
    nb = d["net_benefit_model"].values
    all_ = d["net_benefit_treat_all"].values
    band = (t >= 0.05) & (t <= 0.20)
    wins = t[band][nb[band] > all_[band]]
    return {
        "nb_max": float(nb.max()),
        "nb_at_010": float(nb[np.argmin(np.abs(t - 0.10))]),
        "nb_at_020": float(nb[np.argmin(np.abs(t - 0.20))]),
        "treat_all_at_020": float(all_[np.argmin(np.abs(t - 0.20))]),
        "win_from": float(wins.min()) if len(wins) else np.nan,
        "win_to": float(wins.max()) if len(wins) else np.nan,
        "win_frac": float(len(wins) / len(t)),
        "nb_mean_005_020": float(nb[band].mean()),
        "nb_mean_treat_all": float(all_[band].mean()),
    }


def main():
    cal_path = RESULTS / "calibration_metrics.csv"
    cal = pd.read_csv(cal_path) if cal_path.exists() else pd.DataFrame(
        columns=["scenario", "model", "brier", "auc_loo", "calibration_slope"]
    )

    rows = []
    for scenario, (tag, selected) in SCENARIOS.items():
        for model in MODELS:
            path = RESULTS / scenario / f"dca_{tag}_{model}.csv"
            if not path.exists():
                continue
            row = {"scenario": scenario, "model": model,
                   "article_selected": model == selected and selected != ""}
            row.update(dca_stats(path))
            match = cal[(cal["scenario"] == scenario) & (cal["model"] == model)]
            if not match.empty:
                m = match.iloc[0]
                row["brier"] = m["brier"]
                row["auc_loo"] = m["auc_loo"]
                row["calibration_slope"] = m["calibration_slope"]
            rows.append(row)

    out = pd.DataFrame(rows)
    out_path = RESULTS / "dca_summary.csv"
    out.to_csv(out_path, index=False)

    print("=== Article-selected models ===")
    sel = out[out["article_selected"]]
    cols = ["scenario", "model", "brier", "calibration_slope", "auc_loo",
            "nb_mean_005_020", "nb_mean_treat_all", "win_frac"]
    print(sel[cols].to_string(index=False))
    print(f"[done] {out_path}")


if __name__ == "__main__":
    main()
