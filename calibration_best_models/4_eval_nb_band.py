"""Net benefit in the clinically relevant 0.05-0.20 threshold band.

Reads DCA CSVs from calibration_best_models/results/<scenario>/.
Run: python calibration_best_models/4_eval_nb_band.py
"""
from pathlib import Path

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


def main():
    for scenario, (tag, selected) in SCENARIOS.items():
        rows = []
        for model in MODELS:
            path = RESULTS / scenario / f"dca_{tag}_{model}.csv"
            if not path.exists():
                continue
            d = pd.read_csv(path)
            band = (d["threshold"] >= 0.05) & (d["threshold"] <= 0.20)
            rows.append((
                model,
                float(d.loc[band, "net_benefit_model"].mean()),
                float(d.loc[band, "net_benefit_treat_all"].mean()),
            ))
        rows.sort(key=lambda r: -r[1])
        print(f"\n{scenario} (selected={selected or 'none'})")
        for model, nb, treat_all in rows:
            print(f"  {model:4s} meanNB={nb:.4f}  treat-all={treat_all:.4f}  delta={nb - treat_all:+.4f}")


if __name__ == "__main__":
    main()
