"""Calibration plots and decision curve analysis (DCA) for MBL2_ML.

Pure functions, no side effects except explicit file writes in the helpers.
Deps: numpy / pandas / matplotlib / scikit-learn (all in MBL2_ML_environment.yml).
Uses sklearn.pipeline.Pipeline (no sampler) — imbalanced-learn not required here.
"""
from __future__ import annotations

import numpy as np
import pandas as pd
import matplotlib
matplotlib.use("Agg")  # headless-safe; avoids Tk in joblib workers
import matplotlib.pyplot as plt
from sklearn.calibration import calibration_curve
from sklearn.model_selection import LeaveOneOut, cross_val_predict
from sklearn.pipeline import Pipeline


def loo_proba(clf, X, y):
    """Out-of-sample probabilities via leave-one-out CV.

    Mirrors the repository's bootstrap .632+ protocol: raw X, y, no internal
    resampling, so probabilities are honest and comparable.
    """
    pipe = Pipeline([("clf", clf)])
    return cross_val_predict(pipe, X, y, cv=LeaveOneOut(), method="predict_proba", n_jobs=-1)[:, 1]


def plot_calibration(y, p, name, out_png, n_bins=10, strategy="uniform"):
    y = np.asarray(y)
    p = np.asarray(p)
    frac_pos, mean_pred = calibration_curve(y, p, n_bins=n_bins, strategy=strategy)
    fig, ax = plt.subplots(figsize=(6, 6))
    ax.plot([0, 1], [0, 1], "k--", label="Perfect")
    ax.plot(mean_pred, frac_pos, "s-", label=name)
    ax.set_xlabel("Mean predicted probability")
    ax.set_ylabel("Fraction of positives")
    ax.set_title(f"Calibration — {name}")
    ax.legend(loc="lower right")
    fig.tight_layout()
    fig.savefig(out_png, dpi=300, bbox_inches="tight")
    plt.close(fig)


def net_benefit(y, p, thresholds):
    y = np.asarray(y)
    p = np.asarray(p)
    n = len(y)
    out = []
    for t in thresholds:
        pred = (p >= t).astype(int)
        tp = np.sum((y == 1) & (pred == 1))
        fp = np.sum((y == 0) & (pred == 1))
        out.append((tp - fp * (t / (1.0 - t))) / n)
    return np.asarray(out)


def decision_curve_analysis(y, p, out_png, out_csv=None, n=100):
    y = np.asarray(y)
    p = np.asarray(p)
    thresholds = np.linspace(0.01, 0.99, n)
    nb_model = net_benefit(y, p, thresholds)
    prevalence = y.mean()
    nb_all = prevalence - (1.0 - prevalence) * thresholds / (1.0 - thresholds)
    nb_none = np.zeros_like(thresholds)

    fig, ax = plt.subplots(figsize=(7, 6))
    ax.plot(thresholds, nb_model, "b-", label="Model")
    ax.plot(thresholds, nb_all, "k--", label="Treat all")
    ax.plot(thresholds, nb_none, "k:", label="Treat none")
    ax.set_xlabel("Threshold probability")
    ax.set_ylabel("Net Benefit")
    ax.set_title("Decision Curve Analysis")
    ax.legend(loc="upper right")
    fig.tight_layout()
    fig.savefig(out_png, dpi=300, bbox_inches="tight")
    plt.close(fig)

    if out_csv:
        pd.DataFrame({
            "threshold": thresholds,
            "net_benefit_model": nb_model,
            "net_benefit_treat_all": nb_all,
            "net_benefit_treat_none": nb_none,
        }).to_csv(out_csv, index=False)
