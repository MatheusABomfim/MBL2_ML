"""Standalone calibration + DCA for all MBL2_ML scenarios.

Additive only: does NOT modify existing notebooks, models or datasets.
Outputs figures/CSV into each scenario's results/ directory.

Run from repo root:  python calibration_dca.py
"""
import os
import sys
import glob
import joblib
import numpy as np
import pandas as pd

# Make the repo root importable so `common` resolves regardless of CWD.
ROOT = os.path.dirname(os.path.abspath(__file__))
if ROOT not in sys.path:
    sys.path.insert(0, ROOT)

from sklearn.svm import SVC
from common.calibration_dca import (
    loo_proba,
    plot_calibration,
    decision_curve_analysis,
)

SCENARIOS = [
    "clinical_dataset",
    "MBL2_ILs_dataset",
    "MBL2_ILs_significant_variants",
    "MBL2_non_clinical_dataset",
]
# LSVM (LinearSVC) excluded: no predict_proba.
MODELS = ["DT", "GB", "LR", "MLP", "NB", "RF", "SVM", "KNN", "AB"]


def main():
    for scen in SCENARIOS:
        models_dir = os.path.join(scen, "models")
        out_dir = os.path.join(scen, "results")
        os.makedirs(out_dir, exist_ok=True)
        csv_paths = sorted(glob.glob(os.path.join(scen, "datasets", "*.csv")))
        if not csv_paths:
            print(f"[skip] {scen}: no datasets/ CSV found")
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
                mp = os.path.join(models_dir, f"best_{name}_model.joblib")
                if not os.path.exists(mp):
                    continue
                try:
                    clf = joblib.load(mp)
                    if isinstance(clf, SVC):
                        clf.probability = True
                    p = loo_proba(clf, X, y)
                except Exception as e:
                    print(f"[skip] {scen}/{tag}/{name}: {e}")
                    continue
                plot_calibration(
                    np.asarray(y), p, name,
                    os.path.join(out_dir, f"calibration_{tag}_{name}.png"),
                )
                decision_curve_analysis(
                    np.asarray(y), p,
                    os.path.join(out_dir, f"dca_{tag}_{name}.png"),
                    os.path.join(out_dir, f"dca_{tag}_{name}.csv"),
                )
                print(f"[ok]   {scen}/{tag}/{name}")
        print(f"[done] {scen}")


if __name__ == "__main__":
    main()
