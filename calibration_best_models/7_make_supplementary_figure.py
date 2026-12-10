"""Generate supplementary figures S7 and S8 for the article-selected models.

S7: calibration curves and DCA curves (with 95% CI ribbons and true-risk axis).
S8: side-by-side comparison of .632+ AUC from hard labels (published value)
    versus predicted probabilities. Supplementary Table S9 is built by
    8_make_supplementary_table_s9.R.

Run: python calibration_best_models/7_make_supplementary_figure.py
"""
import csv
import warnings
from pathlib import Path

import joblib
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from sklearn.calibration import calibration_curve

from calibration_dca import loo_proba

warnings.filterwarnings("ignore")

HERE = Path(__file__).resolve().parent
REPO_ROOT = HERE.parent
RESULTS = HERE / "results"
BLUE = "#68b6f7"

SCENARIOS = {
    "clinical_dataset": {
        "label": "MBL2-Haplotypes-Clinical",
        "short": "Clinical / MLP",
        "dataset": "df_RUS_K6_PCA.csv",
        "model": "MLP",
        "prevalence": 27 / 153,
    },
    "MBL2_ILs_significant_variants": {
        "label": "MBL2_Significant_Cytokines",
        "short": "Sig-Cyt / DT",
        "dataset": "df_RUS_K4_PCA.csv",
        "model": "DT",
        "prevalence": 20 / 116,
    },
    "MBL2_non_clinical_dataset": {
        "label": "MBL2-Variants-Demographics",
        "short": "Variants-Dem / DT",
        "dataset": "df_RUS_K5_PCA.csv",
        "model": "DT",
        "prevalence": 27 / 153,
    },
}

CI = pd.read_csv(RESULTS / "bootstrap_632plus_metrics.csv")
NB_CI = pd.read_csv(RESULTS / "bootstrap_632plus_nb.csv")

CSV_COLUMNS = [
    "figure", "panel", "scenario", "model", "label", "detail", "x_label",
    "x", "y", "y_low", "y_high", "metric", "estimate", "ci_low", "ci_high",
]
CSV_ROWS = []


def record(**kwargs):
    row = {column: "" for column in CSV_COLUMNS}
    row.update(kwargs)
    CSV_ROWS.append(row)


def metric(scenario, name):
    row = CI[(CI["scenario"] == scenario) & (CI["metric"] == name)]
    if row.empty:
        return np.nan, np.nan, np.nan
    r = row.iloc[0]
    return float(r["estimate"]), float(r["ci_low"]), float(r["ci_high"])


def true_risk(t, prevalence):
    logit_p = np.log(prevalence / (1 - prevalence))
    logit_t = np.log(t / (1 - t)) + logit_p
    return 1 / (1 + np.exp(-logit_t))


def load_data(scenario):
    cfg = SCENARIOS[scenario]
    df = pd.read_csv(REPO_ROOT / scenario / "datasets" / cfg["dataset"])
    if "Meta_NumVars_Balance" in df.columns:
        df = df.drop(columns=["Meta_NumVars_Balance"])
    X = df.drop(columns=["HAM/TSP"])
    y = df["HAM/TSP"].to_numpy()
    clf = joblib.load(REPO_ROOT / scenario / "models" / f"best_{cfg['model']}_model.joblib")
    return X, y, loo_proba(clf, X, y)


def make_s7():
    fig = plt.figure(figsize=(15, 9.5))
    gs = fig.add_gridspec(2, 3, hspace=0.45, wspace=0.32)

    for j, (scenario, cfg) in enumerate(SCENARIOS.items()):
        X, y, p = load_data(scenario)

        # --- A: calibration ---
        ax = fig.add_subplot(gs[0, j])
        frac_pos, mean_pred = calibration_curve(y, p, n_bins=5, strategy="uniform")
        for x_, y_ in zip(mean_pred, frac_pos):
            record(figure="S7", panel="A", scenario=scenario, model=cfg["model"],
                   label=cfg["short"], x_label="Predicted probability",
                   x=float(x_), y=float(y_), metric="calibration")
        ax.plot([0, 1], [0, 1], "k--", lw=1, label="Perfect")
        ax.plot(mean_pred, frac_pos, "o-", color=BLUE, label=cfg["model"])
        slope, sl, sh = metric(scenario, "slope")
        citl, cl, ch = metric(scenario, "citl")
        ax.text(0.05, 0.90, f"slope {slope:.2f} [{sl:.2f}, {sh:.2f}]\nCITL {citl:.2f} [{cl:.2f}, {ch:.2f}]",
                transform=ax.transAxes, fontsize=8, va="top",
                bbox=dict(facecolor="white", alpha=0.8, edgecolor="0.8"))
        ax.set_xlabel("Predicted probability")
        ax.set_ylabel("Observed fraction")
        ax.set_xlim(0, 1)
        ax.set_ylim(0, 1)
        ax.legend(loc="lower right", fontsize=7)
        ax.grid(alpha=0.2)

        # --- B: DCA with CIs and true-risk axis ---
        ax = fig.add_subplot(gs[1, j])
        band = NB_CI[(NB_CI["scenario"] == scenario) & (NB_CI["model"] == cfg["model"])].sort_values("threshold")
        band = band[band["threshold"] <= 0.25]
        t = band["threshold"].to_numpy()
        for series, ycol, lcol, hcol in (
            ("nb_model", "nb_model", "nb_model_lo", "nb_model_hi"),
            ("nb_treat_all", "nb_treat_all", "nb_treat_all_lo", "nb_treat_all_hi"),
            ("nb_treat_none", "nb_treat_none", "nb_treat_none", "nb_treat_none"),
        ):
            for x_, v, lo_, hi_ in zip(t, band[ycol], band[lcol], band[hcol]):
                record(figure="S7", panel="B", scenario=scenario, model=cfg["model"],
                       label=cfg["short"], x_label="Threshold probability (model scale)",
                       x=float(x_), y=float(v), y_low=float(lo_), y_high=float(hi_),
                       metric=series)
        ax.plot(t, band["nb_model"], color=BLUE, lw=2, label="Model")
        ax.fill_between(t, band["nb_model_lo"], band["nb_model_hi"],
                        color=BLUE, alpha=0.18)
        ax.plot(t, band["nb_treat_all"], "k--", lw=1.5, label="Treat all")
        ax.fill_between(t, band["nb_treat_all_lo"], band["nb_treat_all_hi"],
                        color="0.4", alpha=0.12)
        ax.plot(t, band["nb_treat_none"], "k:", lw=1.5, label="Treat none")
        ax.axvspan(0.05, 0.20, color="0.9", alpha=0.35)
        ax.set_xlim(0.01, 0.25)
        y_min = min(band["nb_model_lo"].min(), band["nb_treat_all_lo"].min(), 0.0)
        y_max = max(band["nb_model_hi"].max(), band["nb_treat_all_hi"].max(), 0.0)
        ax.set_ylim(max(-0.30, y_min - 0.02), min(0.30, y_max + 0.02))
        ax.set_xlabel("Threshold probability (model scale)")
        ax.set_ylabel("Net benefit")
        ax.legend(loc="upper right", fontsize=7)
        ax.grid(alpha=0.2)

        ax2 = ax.twiny()
        ax2.set_xlim(ax.get_xlim())
        ticks = np.array([0.05, 0.10, 0.15, 0.20, 0.25])
        ax2.set_xticks(ticks)
        ax2.set_xticklabels([f"{true_risk(t_, cfg['prevalence']):.3f}" for t_ in ticks], fontsize=7)
        ax2.set_xlabel("Approx. true risk (prevalence offset)", fontsize=8)

    fig.subplots_adjust(bottom=0.10, top=0.98)

    for suffix in ("png", "tiff"):
        out = RESULTS / f"figure_S7_best_models.{suffix}"
        fig.savefig(out, dpi=300, bbox_inches="tight")
        print(f"[done] {out}")
    plt.close(fig)


def make_s8():
    fig, ax = plt.subplots(figsize=(9, 4.6))
    labels = []
    for i, (scenario, cfg) in enumerate(SCENARIOS.items()):
        labels.append(f"{cfg['short']}")
        for offset, metric_name, color, name in (
            (0.18, "auc_hard", BLUE, "Hard labels (published)"),
            (-0.18, "auc", "tab:orange", "Predicted probabilities"),
        ):
            est, lo, hi = metric(scenario, metric_name)
            record(figure="S8", scenario=scenario, model=cfg["model"],
                   label=cfg["short"], detail=name, metric=metric_name,
                   estimate=float(est), ci_low=float(lo), ci_high=float(hi))
            ax.errorbar(est, i + offset, xerr=[[est - lo], [hi - est]],
                        fmt="o", color=color, capsize=4, ms=7)
            ax.text(hi + 0.008, i + offset, f"{est:.3f} [{lo:.3f}, {hi:.3f}]",
                    va="center", fontsize=8, color=color)
    ax.set_yticks(range(len(SCENARIOS)))
    ax.set_yticklabels(labels)
    ax.axvline(0.5, color="0.5", ls="--", lw=1)
    ax.set_xlim(0.35, 1.15)
    ax.set_xlabel("Bootstrap .632+ AUC (95% CI)")
    handles = [
        plt.Line2D([0], [0], marker="o", color=BLUE, ls="", label="Hard labels (published)"),
        plt.Line2D([0], [0], marker="o", color="tab:orange", ls="", label="Predicted probabilities"),
    ]
    ax.legend(handles=handles, loc="lower left", fontsize=8)
    ax.grid(axis="x", alpha=0.2)
    fig.subplots_adjust(bottom=0.12, left=0.20)
    for suffix in ("png", "tiff"):
        out = RESULTS / f"figure_S8_auc_comparison.{suffix}"
        fig.savefig(out, dpi=300, bbox_inches="tight")
        print(f"[done] {out}")
    plt.close(fig)


def export_combined_csv():
    cal = pd.read_csv(RESULTS / "calibration_metrics.csv")
    panel_a_metrics = {"auc", "auc_hard", "gmean", "brier", "slope", "citl"}
    for scenario, cfg in SCENARIOS.items():
        for _, r in CI[(CI["scenario"] == scenario) & (CI["model"] == cfg["model"])].iterrows():
            record(figure="S9", panel="A" if r["metric"] in panel_a_metrics else "B",
                   scenario=scenario, model=cfg["model"], label=cfg["short"],
                   metric=str(r["metric"]), estimate=float(r["estimate"]),
                   ci_low=float(r["ci_low"]), ci_high=float(r["ci_high"]))
        base_rows = cal[(cal["scenario"] == scenario) & (cal["model"] == cfg["model"])]
        if base_rows.empty:
            continue
        base = float(base_rows["baseline_brier"].iloc[0])
        est, lo, hi = metric(scenario, "brier")
        record(figure="S9", panel="A", scenario=scenario, model=cfg["model"],
               label=cfg["short"], metric="bss",
               estimate=1 - est / base, ci_low=1 - hi / base, ci_high=1 - lo / base)

    out = RESULTS / "figures_tables_S7_S8_S9_data.csv"
    with open(out, "w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=CSV_COLUMNS)
        writer.writeheader()
        writer.writerows(CSV_ROWS)
    print(f"[done] {out}")


def main():
    CSV_ROWS.clear()
    make_s7()
    make_s8()
    export_combined_csv()


if __name__ == "__main__":
    main()
