"""Standalone calibration + DCA for all MBL2_ML scenarios.

Additive only: does NOT modify existing notebooks, models or datasets.
Outputs figures/CSV into calibration_best_models/results/<scenario>/.

Run: python calibration_best_models/1_run_calibration_dca.py
"""
import os
from pathlib import Path

import joblib
import numpy as np
import pandas as pd
from sklearn.svm import SVC

from calibration_dca import (
    loo_proba,
    plot_calibration,
    decision_curve_analysis,
)

HERE = Path(__file__).resolve().parent
REPO_ROOT = HERE.parent
RESULTS = HERE / "results"

# One trained-model set per scenario. Pairing confirmed by
# permutation_analysis/datasets/ naming (scenario+dataset).
SCENARIO_DATA = {
    "clinical_dataset": "df_RUS_K6_PCA.csv",
    "MBL2_ILs_dataset": "df_RUS_K6_PCA.csv",
    "MBL2_ILs_significant_variants": "df_RUS_K4_PCA.csv",
    "MBL2_non_clinical_dataset": "df_RUS_K5_PCA.csv",
}
# LSVM (LinearSVC) excluded: no predict_proba.
MODELS = ["DT", "GB", "LR", "MLP", "NB", "RF", "SVM", "KNN", "AB"]


def main():
    for scen, csv_name in SCENARIO_DATA.items():
        models_dir = REPO_ROOT / scen / "models"
        out_dir = RESULTS / scen
        os.makedirs(out_dir, exist_ok=True)
        csv_path = REPO_ROOT / scen / "datasets" / csv_name
        csv_paths = [csv_path] if os.path.exists(csv_path) else []
        if not csv_paths:
            print(f"[skip] {scen}: {csv_path} not found")
            continue
        for csv in csv_paths:
            df = pd.read_csv(csv)
            if "Meta_NumVars_Balance" in df.columns:
                df.drop(columns=["Meta_NumVars_Balance"], inplace=True)
            if "HAM/TSP" not in df.columns:
                continue
            X = df.drop(columns=["HAM/TSP"])
            y = df["HAM/TSP"]
            tag = os.path.splitext(os.path.basename(csv))[0]
            for name in MODELS:
                mp = models_dir / f"best_{name}_model.joblib"
                if not mp.exists():
                    continue
                cal_png = out_dir / f"calibration_{tag}_{name}.png"
                dca_png = out_dir / f"dca_{tag}_{name}.png"
                dca_csv = out_dir / f"dca_{tag}_{name}.csv"
                if os.path.exists(cal_png) and os.path.exists(dca_png) and os.path.exists(dca_csv):
                    print(f"[skip] {scen}/{tag}/{name}: outputs exist")
                    continue
                try:
                    clf = joblib.load(mp)
                    if isinstance(clf, SVC):
                        clf.probability = True
                    p = loo_proba(clf, X, y)
                except Exception as e:
                    print(f"[skip] {scen}/{tag}/{name}: {e}")
                    continue
                plot_calibration(np.asarray(y), p, name, cal_png)
                decision_curve_analysis(
                    np.asarray(y), p, dca_png,
                    dca_csv,
                )
                print(f"[ok]   {scen}/{tag}/{name}")
        print(f"[done] {scen}")


if __name__ == "__main__":
    main()
