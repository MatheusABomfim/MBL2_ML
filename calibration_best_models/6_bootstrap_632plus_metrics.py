"""Bootstrap .632+ (1000 replicates) for the article-selected models.

No class resampling is added by this script: each replicate fits a clone of
the saved pipeline (normalization -> RUS -> classifier) on a bootstrap sample
and evaluates on the out-of-bag (original-population) sample.

Writes:
  results/bootstrap_632plus_metrics.csv
  results/bootstrap_632plus_nb.csv

Run: python calibration_best_models/6_bootstrap_632plus_metrics.py
"""
import warnings
from pathlib import Path

import joblib
import numpy as np
import pandas as pd
from imblearn.metrics import geometric_mean_score
from joblib import Parallel, delayed
from sklearn.base import clone
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import brier_score_loss, roc_auc_score

warnings.filterwarnings("ignore")

HERE = Path(__file__).resolve().parent
REPO_ROOT = HERE.parent
RESULTS = HERE / "results"

SCENARIOS = {
    "clinical_dataset": ("df_RUS_K6_PCA.csv", "MLP"),
    "MBL2_ILs_significant_variants": ("df_RUS_K4_PCA.csv", "DT"),
    "MBL2_non_clinical_dataset": ("df_RUS_K5_PCA.csv", "DT"),
}
N_BOOT = 1000
SEED = 42
THRESHOLDS = np.unique(np.concatenate([
    np.linspace(0.01, 0.99, 100),
    np.array([0.05, 0.10, 0.20]),
]))


def net_benefit(y, p, threshold):
    y = np.asarray(y)
    pred = (np.asarray(p) >= threshold).astype(int)
    n = len(y)
    tp = np.sum((y == 1) & (pred == 1))
    fp = np.sum((y == 0) & (pred == 1))
    return (tp - fp * (threshold / (1.0 - threshold))) / n


def treat_all_benefit(y, threshold):
    prev = np.asarray(y).mean()
    return prev - (1.0 - prev) * (threshold / (1.0 - threshold))


def oob_scores(estimator, X, y, boot_idx, thresholds):
    idx = np.asarray(boot_idx)
    oob_idx = np.setdiff1d(np.arange(len(y)), idx)
    if len(oob_idx) == 0:
        return None

    est = clone(estimator)
    est.fit(X[idx], y[idx])

    out = {}
    for label, sample_idx in (("resub", idx), ("oob", oob_idx)):
        ys = y[sample_idx]
        if len(np.unique(ys)) < 2:
            return None
        ps = est.predict_proba(X[sample_idx])[:, 1]
        pred = est.predict(X[sample_idx])
        out[f"auc_{label}"] = roc_auc_score(ys, ps)
        out[f"auc_hard_{label}"] = roc_auc_score(ys, pred)
        out[f"gmean_{label}"] = geometric_mean_score(ys, pred)
        out[f"brier_{label}"] = brier_score_loss(ys, ps)
        eps = 1e-6
        pc = np.clip(ps, eps, 1 - eps)
        logit = np.log(pc / (1 - pc)).reshape(-1, 1)
        lr = LogisticRegression(C=1e6, solver="lbfgs", max_iter=1000).fit(logit, ys)
        out[f"slope_{label}"] = float(lr.coef_[0][0])
        out[f"citl_{label}"] = float(lr.intercept_[0])
        for t in thresholds:
            out[("nb_" + label, float(t))] = net_benefit(ys, ps, t)
            out[("all_" + label, float(t))] = treat_all_benefit(ys, t)
    return out


def full_scores(estimator, X, y):
    est = clone(estimator)
    est.fit(X, y)
    ps = est.predict_proba(X)[:, 1]
    pred = est.predict(X)
    return {
        "auc": roc_auc_score(y, ps),
        "auc_hard": roc_auc_score(y, pred),
        "gmean": geometric_mean_score(y, pred),
        "brier": brier_score_loss(y, ps),
    }


def score_632plus(oob_err, resub_err, no_info_err):
    if oob_err >= no_info_err:
        R = 1.0
    else:
        denom = no_info_err - resub_err
        R = np.clip((oob_err - resub_err) / denom, 0.0, 1.0) if denom != 0 else 1.0
    w = 0.632 / (1.0 - 0.368 * R)
    w = float(np.clip(w, 0, 1))
    return (1.0 - w) * resub_err + w * oob_err


def summarize(scenario, model, X, y, estimator):
    rng = np.random.RandomState(SEED)
    n = len(y)
    indices = np.arange(n)
    boots = [rng.choice(indices, size=n, replace=True) for _ in range(N_BOOT)]

    results = Parallel(n_jobs=-1, verbose=0)(
        delayed(oob_scores)(estimator, X, y, idx, THRESHOLDS) for idx in boots
    )
    results = [r for r in results if r is not None]
    print(f"[ok] {scenario}/{model}: valid replicates={len(results)}/{N_BOOT}")

    rows = []
    base = y.mean()
    full = full_scores(estimator, X, y)

    def add(metric, values, estimate, note):
        v = np.asarray(values, dtype=float)
        rows.append({
            "scenario": scenario,
            "model": model,
            "metric": metric,
            "estimate": estimate,
            "oob_mean": float(v.mean()),
            "ci_low": float(np.percentile(v, 2.5)),
            "ci_high": float(np.percentile(v, 97.5)),
            "n_boot": len(results),
            "method": note,
        })

    for name, higher_better in (("auc", True), ("auc_hard", True),
                                ("gmean", True), ("brier", False),
                                ("slope", None), ("citl", None)):
        oob = np.array([r[f"{name}_oob"] for r in results])
        resub = np.array([r[f"{name}_resub"] for r in results])
        if higher_better:
            err_oob = 1 - oob
            estimate = 1 - score_632plus(err_oob.mean(), 1 - full[name], 0.5)
            note = "632+ point estimate (resubstitution on full-data fit); CI = OOB bootstrap percentile"
            if name == "auc_hard":
                note += "; hard labels reproduce published value (case-sensitive metric check in notebook)"
            add(name, oob, estimate, note)
        elif higher_better is False:
            no_info = base * (1 - base)
            estimate = score_632plus(oob.mean(), full[name], no_info)
            note = "632+ Brier point estimate (resubstitution on full-data fit); CI = OOB bootstrap percentile"
            add(name, oob, estimate, note)
        else:
            add(name, oob, float(oob.mean()),
                "OOB bootstrap percentile (no 632+ no-info error defined)")

    band = (THRESHOLDS >= 0.05) & (THRESHOLDS <= 0.20)
    for label, suffix in (("model", "nb_oob"), ("treat_all", "all_oob")):
        vals = np.array([[r[(suffix, float(t))] for t in THRESHOLDS]
                         for r in results])
        mean_band = vals[:, band].mean(axis=1)
        add(f"nb_mean_{label}", mean_band, float(mean_band.mean()),
            "OOB bootstrap percentile; NB has no bounded 632+ error scale")
        for t in (0.10, 0.20):
            k = int(np.argmin(np.abs(THRESHOLDS - t)))
            add(f"nb_{label}_at_{int(t * 100):02d}", vals[:, k], float(vals[:, k].mean()),
                "OOB bootstrap percentile; NB has no bounded 632+ error scale")

    add("nb_treat_none_at_20", np.zeros(len(results)), 0.0,
        "treat-none = 0 by definition")

    nb_rows = []
    for k, t in enumerate(THRESHOLDS):
        model_vals = np.array([r[("nb_oob", float(t))] for r in results])
        all_vals = np.array([r[("all_oob", float(t))] for r in results])
        nb_rows.append({
            "scenario": scenario,
            "model": model,
            "threshold": t,
            "nb_model": float(model_vals.mean()),
            "nb_model_lo": float(np.percentile(model_vals, 2.5)),
            "nb_model_hi": float(np.percentile(model_vals, 97.5)),
            "nb_treat_all": float(all_vals.mean()),
            "nb_treat_all_lo": float(np.percentile(all_vals, 2.5)),
            "nb_treat_all_hi": float(np.percentile(all_vals, 97.5)),
            "nb_treat_none": 0.0,
        })
    return rows, nb_rows


def main():
    metric_rows, nb_rows = [], []
    for scenario, (dataset, model) in SCENARIOS.items():
        df = pd.read_csv(REPO_ROOT / scenario / "datasets" / dataset)
        if "Meta_NumVars_Balance" in df.columns:
            df = df.drop(columns=["Meta_NumVars_Balance"])
        X = df.drop(columns=["HAM/TSP"]).to_numpy()
        y = df["HAM/TSP"].to_numpy()
        estimator = joblib.load(REPO_ROOT / scenario / "models" / f"best_{model}_model.joblib")
        rows, nrows = summarize(scenario, model, X, y, estimator)
        metric_rows.extend(rows)
        nb_rows.extend(nrows)

    pd.DataFrame(metric_rows).to_csv(RESULTS / "bootstrap_632plus_metrics.csv", index=False)
    pd.DataFrame(nb_rows).to_csv(RESULTS / "bootstrap_632plus_nb.csv", index=False)
    print(f"[done] {RESULTS / 'bootstrap_632plus_metrics.csv'}")
    print(f"[done] {RESULTS / 'bootstrap_632plus_nb.csv'}")


if __name__ == "__main__":
    main()
