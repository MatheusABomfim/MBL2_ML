"""Calibration metrics (LOO probabilities) for all models in all scenarios.

Writes calibration_best_models/results/calibration_metrics.csv.
Run: python calibration_best_models/2_eval_calibration.py
"""
import warnings
from pathlib import Path

import joblib
import numpy as np
import pandas as pd
from sklearn.calibration import calibration_curve
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import brier_score_loss, roc_auc_score

from calibration_dca import loo_proba

warnings.filterwarnings("ignore")

HERE = Path(__file__).resolve().parent
REPO_ROOT = HERE.parent
RESULTS = HERE / "results"

SCENARIOS = {
    "clinical_dataset": "df_RUS_K6_PCA.csv",
    "MBL2_ILs_dataset": "df_RUS_K6_PCA.csv",
    "MBL2_ILs_significant_variants": "df_RUS_K4_PCA.csv",
    "MBL2_non_clinical_dataset": "df_RUS_K5_PCA.csv",
}
MODELS = ["DT", "GB", "LR", "MLP", "NB", "RF", "SVM", "KNN", "AB"]


def calibration_stats(y, p):
    brier = brier_score_loss(y, p)
    auc = roc_auc_score(y, p)
    eps = 1e-6
    p_clip = np.clip(p, eps, 1 - eps)
    logit = np.log(p_clip / (1 - p_clip)).reshape(-1, 1)
    lr = LogisticRegression(C=1e6, solver="lbfgs", max_iter=1000).fit(logit, y)
    slope = float(lr.coef_[0][0])
    intercept = float(lr.intercept_[0])
    frac_pos, mean_pred = calibration_curve(y, p, n_bins=10, strategy="uniform")
    ece = float(np.mean(np.abs(frac_pos - mean_pred)))
    return brier, auc, slope, intercept, ece


def main():
    rows = []
    for scenario, dataset in SCENARIOS.items():
        df = pd.read_csv(REPO_ROOT / scenario / "datasets" / dataset)
        if "Meta_NumVars_Balance" in df.columns:
            df = df.drop(columns=["Meta_NumVars_Balance"])
        X = df.drop(columns=["HAM/TSP"])
        y = df["HAM/TSP"].values
        baseline = brier_score_loss(y, np.full(len(y), y.mean()))

        for model in MODELS:
            model_path = REPO_ROOT / scenario / "models" / f"best_{model}_model.joblib"
            if not model_path.exists():
                continue
            clf = joblib.load(model_path)
            try:
                p = loo_proba(clf, X, y)
            except Exception as exc:
                print(f"[skip] {scenario}/{model}: {exc}")
                continue
            brier, auc, slope, intercept, ece = calibration_stats(y, p)
            rows.append({
                "scenario": scenario,
                "model": model,
                "n": len(y),
                "prevalence": y.mean(),
                "baseline_brier": baseline,
                "brier": brier,
                "auc_loo": auc,
                "calibration_slope": slope,
                "calibration_intercept": intercept,
                "ece": ece,
            })
            print(f"[ok] {scenario}/{model}: Brier={brier:.4f} slope={slope:.3f}")

    out = pd.DataFrame(rows)
    out_path = RESULTS / "calibration_metrics.csv"
    out.to_csv(out_path, index=False)
    print(f"[done] {out_path}")


if __name__ == "__main__":
    main()
