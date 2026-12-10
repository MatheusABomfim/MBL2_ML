# Supplementary figures and tables — captions and methods

## Figure S7

**Calibration, clinical utility and bootstrap .632+ metrics of the article-selected models.**

Top row: calibration curves for MLP (MBL2-Haplotypes-Clinical), DT (MBL2_Significant_Cytokines) and DT (MBL2-Variants-Demographics). Dashed diagonal = perfect calibration; text box = calibration slope and calibration-in-the-large (CITL) with 95% CI. Bottom row: decision curve analysis for the same models; solid blue = model, dashed black = treat-all, dotted black = treat-none (y = 0). Shaded bands are 95% CIs; grey vertical band marks thresholds 0.05–0.20. The upper axis maps model thresholds to approximate true risk using the cohort-specific prevalence offset. Point estimates and 95% CIs are in Supplementary Table S9.

## Figure S8

**Hard-label vs probability-based AUC estimates.**

Forest comparison of bootstrap .632+ AUC computed on hard 0/1 predictions (published value) versus predicted probabilities, with 95% CI, for the three article-selected models. The vertical line marks chance (0.5).

## Supplementary Table S9

**Bootstrap .632+ metrics of the article-selected models.**

Panel (a): discrimination and calibration — n (events), hard-label AUC .632+ (published value), probability-based AUC .632+, G-mean, Brier, Brier skill score (BSS), calibration slope and calibration-in-the-large (CITL), each with 95% CI. Panel (b): clinical utility — mean net benefit over thresholds 0.05–0.20 for the model and treat-all, net benefit at thresholds 0.10 and 0.20 for the model and treat-all, and treat-none fixed at zero.

Built as a `gt` HTML table by `8_make_supplementary_table_s9.R`: `table_S9_metrics_632plus.html` (both panels), `table_S9_metrics_632plus_panel_a.html`, `table_S9_metrics_632plus_panel_b.html`, with raw `table_S9_metrics_632plus_panel_a.csv` and `table_S9_metrics_632plus_panel_b.csv`. The external legend is `table_S9_legend.md`; legends are not embedded in the HTML tables.

## Methods

Calibration and DCA were assessed on the original unbalanced cohort (prevalence 17.6% [27/153] for MBL2-Haplotypes-Clinical and MBL2-Variants-Demographics; 17.2% [20/116] for MBL2_Significant_Cytokines) using leave-one-out out-of-sample predictions. Normalization and random undersampling were applied inside training folds only; no metric was computed on the resampled set.

Out-of-sample probabilities were obtained from the saved model pipelines with leave-one-out cross-validation. Calibration slope and CITL came from logistic recalibration, `logit(y) = CITL + slope × logit(p)`. Net benefit was calculated as `TP/N − FP/N × p_t/(1 − p_t)`, with treat-all `prevalence − (1 − prevalence) × p_t/(1 − p_t)` and treat-none = 0.

Confidence intervals used 1,000-replicate bootstrap .632+ resampling. Each replicate fitted a clone of the saved pipeline on a bootstrap sample and evaluated the out-of-bag sample from the original cohort; resubstitution was computed from a fit on the full data. For bounded scores (AUC, G-mean, Brier) the .632+ point estimate uses Efron's weighting with a no-information error of 0.5 for AUC/G-mean and `p(1−p)` for Brier. For slope, CITL and net benefit, no natural bounded no-information error exists; the reported value is the out-of-bag bootstrap mean with percentile 95% CI. All CIs are 2.5th–97.5th percentiles.

The upper DCA axis converts a model threshold `t_model` to approximate true risk via `logit(t_true) = logit(t_model) + logit(prevalence)` (−1.540 for prevalence 0.176; −1.569 for 0.172). Classification still uses the threshold on the model scale. Because the DT models are poorly calibrated, this mapping is only approximate for them.

Brier skill score (BSS) = `1 − Brier/baseline`, with baseline `p(1−p)`. Negative BSS indicates worse performance than the naïve prevalence predictor.

The published AUC .632+ value (e.g., 0.830 for the clinical MLP) was computed on hard 0/1 labels: the original scoring check compared `'auc-roc'` against `'AUC-ROC'` case-sensitively, so AUC was evaluated from predicted classes instead of probabilities. The probability-based .632+ estimate is the conventional AUROC (0.876 for the same model, 95% CI 0.713–0.971). Both versions are reported; the manuscript should state which is used and why.

CIs reflect sampling uncertainty of model evaluation, not uncertainty from model training or model selection. Sample sizes are small (n = 116–153; 20–27 events), so intervals are wide and results exploratory.

## Output format notes

Figure S7 and Figure S8 are saved without suptitles, panel titles or footer notes. Supplementary Table S9 is saved as a white-background, black-text `gt` table with no titles or footnotes embedded. All plotted and tabulated values are consolidated in `figures_tables_S7_S8_S9_data.csv` (long format: `figure`, `panel`, `scenario`, `model`, `label`, `detail`, `x_label`, `x`, `y`, `y_low`, `y_high`, `metric`, `estimate`, `ci_low`, `ci_high`).
