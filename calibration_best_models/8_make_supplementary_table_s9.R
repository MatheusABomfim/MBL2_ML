suppressPackageStartupMessages(library(gt))

args <- commandArgs(trailingOnly = FALSE)
file_arg <- grep("^--file=", args, value = TRUE)
here <- if (length(file_arg)) dirname(normalizePath(sub("^--file=", "", file_arg[1]))) else getwd()
res_dir <- file.path(here, "results")
out_dir <- res_dir
dir.create(out_dir, recursive = TRUE, showWarnings = FALSE)

metrics <- read.csv(file.path(res_dir, "bootstrap_632plus_metrics.csv"), stringsAsFactors = FALSE)
cal <- read.csv(file.path(res_dir, "calibration_metrics.csv"), stringsAsFactors = FALSE)

models <- data.frame(
  scenario = c("clinical_dataset", "MBL2_ILs_significant_variants", "MBL2_non_clinical_dataset"),
  model = c("MLP", "DT", "DT"),
  label = c("Clinical / MLP", "Sig-Cyt / DT", "Variants-Dem / DT"),
  stringsAsFactors = FALSE
)

keys <- paste(models$scenario, models$model)
missing_metrics <- keys[!keys %in% paste(metrics$scenario, metrics$model)]
missing_cal <- keys[!keys %in% paste(cal$scenario, cal$model)]
if (length(missing_metrics)) stop("Missing bootstrap metric rows for: ", paste(missing_metrics, collapse = ", "))
if (length(missing_cal)) stop("Missing calibration rows for: ", paste(missing_cal, collapse = ", "))

fmt_ci <- function(est, lo, hi, d = 3) {
  pattern <- paste0("%.", d, "f (%.", d, "f\u2013%.", d, "f)")
  ifelse(is.na(est) | is.na(lo) | is.na(hi), "-",
         sprintf(pattern, est, lo, hi))
}

fmt_n_event <- function(n, prev) {
  paste0(formatC(as.integer(round(n)), format = "d"), " (",
         formatC(as.integer(round(n * prev)), format = "d"), ")")
}

get_metric <- function(scenario, model, metric) {
  idx <- which(metrics$scenario == scenario & metrics$model == model & metrics$metric == metric)
  if (length(idx) == 0) return(list(est = NA_real_, lo = NA_real_, hi = NA_real_))
  list(est = metrics$estimate[idx[1]], lo = metrics$ci_low[idx[1]], hi = metrics$ci_high[idx[1]])
}

get_cal <- function(scenario, model) {
  idx <- which(cal$scenario == scenario & cal$model == model)
  if (length(idx) == 0) return(list(n = NA_real_, prevalence = NA_real_, baseline = NA_real_))
  list(n = cal$n[idx[1]], prevalence = cal$prevalence[idx[1]], baseline = cal$baseline_brier[idx[1]])
}

style_gt <- function(g, stub_label) {
  g %>%
    tab_stubhead(label = stub_label) %>%
    tab_style(style = cell_fill(color = "white"), locations = cells_column_labels()) %>%
    tab_style(style = cell_text(weight = "bold", color = "black"), locations = cells_column_labels()) %>%
    tab_style(style = cell_text(weight = "bold", color = "black"), locations = cells_column_spanners()) %>%
    tab_style(style = cell_fill(color = "white"), locations = cells_stub()) %>%
    tab_style(style = cell_text(weight = "bold", color = "black"), locations = cells_stub()) %>%
    tab_style(style = cell_text(color = "black"), locations = cells_body()) %>%
    tab_options(
      table.background.color = "white",
      table.font.size = px(13),
      table.width = pct(100),
      heading.align = "center",
      heading.title.font.size = px(16),
      heading.subtitle.font.size = px(12),
      column_labels.font.weight = "bold",
      column_labels.border.top.style = "solid",
      column_labels.border.bottom.style = "solid",
      table.border.top.style = "solid",
      table.border.bottom.style = "solid",
      table_body.border.bottom.style = "solid",
      row_group.padding = px(6),
      data_row.padding = px(5)
    )
}

panel_a <- data.frame(
  Model = models$label,
  n_events = vapply(seq_len(nrow(models)), function(i) {
    c <- get_cal(models$scenario[i], models$model[i])
    fmt_n_event(c$n, c$prevalence)
  }, character(1)),
  auc_hard_ci = vapply(seq_len(nrow(models)), function(i) {
    m <- get_metric(models$scenario[i], models$model[i], "auc_hard")
    fmt_ci(m$est, m$lo, m$hi)
  }, character(1)),
  auc_prob_ci = vapply(seq_len(nrow(models)), function(i) {
    m <- get_metric(models$scenario[i], models$model[i], "auc")
    fmt_ci(m$est, m$lo, m$hi)
  }, character(1)),
  gmean_ci = vapply(seq_len(nrow(models)), function(i) {
    m <- get_metric(models$scenario[i], models$model[i], "gmean")
    fmt_ci(m$est, m$lo, m$hi)
  }, character(1)),
  brier_ci = vapply(seq_len(nrow(models)), function(i) {
    m <- get_metric(models$scenario[i], models$model[i], "brier")
    fmt_ci(m$est, m$lo, m$hi)
  }, character(1)),
  bss_ci = vapply(seq_len(nrow(models)), function(i) {
    m <- get_metric(models$scenario[i], models$model[i], "brier")
    c <- get_cal(models$scenario[i], models$model[i])
    fmt_ci(1 - m$est / c$baseline, 1 - m$hi / c$baseline, 1 - m$lo / c$baseline)
  }, character(1)),
  slope_ci = vapply(seq_len(nrow(models)), function(i) {
    m <- get_metric(models$scenario[i], models$model[i], "slope")
    fmt_ci(m$est, m$lo, m$hi)
  }, character(1)),
  citl_ci = vapply(seq_len(nrow(models)), function(i) {
    m <- get_metric(models$scenario[i], models$model[i], "citl")
    fmt_ci(m$est, m$lo, m$hi)
  }, character(1)),
  stringsAsFactors = FALSE
)

panel_b <- data.frame(
  Model = models$label,
  nb_mean_model_ci = vapply(seq_len(nrow(models)), function(i) {
    m <- get_metric(models$scenario[i], models$model[i], "nb_mean_model")
    fmt_ci(m$est, m$lo, m$hi)
  }, character(1)),
  nb_mean_all_ci = vapply(seq_len(nrow(models)), function(i) {
    m <- get_metric(models$scenario[i], models$model[i], "nb_mean_treat_all")
    fmt_ci(m$est, m$lo, m$hi)
  }, character(1)),
  nb10_ci = vapply(seq_len(nrow(models)), function(i) {
    m <- get_metric(models$scenario[i], models$model[i], "nb_model_at_10")
    fmt_ci(m$est, m$lo, m$hi)
  }, character(1)),
  nb20_ci = vapply(seq_len(nrow(models)), function(i) {
    m <- get_metric(models$scenario[i], models$model[i], "nb_model_at_20")
    fmt_ci(m$est, m$lo, m$hi)
  }, character(1)),
  all20_ci = vapply(seq_len(nrow(models)), function(i) {
    m <- get_metric(models$scenario[i], models$model[i], "nb_treat_all_at_20")
    fmt_ci(m$est, m$lo, m$hi)
  }, character(1)),
  none20_ci = vapply(seq_len(nrow(models)), function(i) {
    m <- get_metric(models$scenario[i], models$model[i], "nb_treat_none_at_20")
    fmt_ci(m$est, m$lo, m$hi)
  }, character(1)),
  stringsAsFactors = FALSE
)

gt_a <- panel_a %>%
  gt(rowname_col = "Model") %>%
  tab_spanner(label = "Discrimination", columns = c("auc_hard_ci", "auc_prob_ci", "gmean_ci")) %>%
  tab_spanner(label = "Calibration", columns = c("brier_ci", "bss_ci", "slope_ci", "citl_ci")) %>%
  cols_label(
    n_events = "n (events)",
    auc_hard_ci = "AUC hard .632+",
    auc_prob_ci = "AUC prob .632+",
    gmean_ci = "G-mean .632+",
    brier_ci = "Brier .632+",
    bss_ci = "BSS .632+",
    slope_ci = "Slope",
    citl_ci = "CITL"
  ) %>%
  style_gt("a")

gt_b <- panel_b %>%
  gt(rowname_col = "Model") %>%
  tab_spanner(label = "Mean NB over 0.05\u20130.20", columns = c("nb_mean_model_ci", "nb_mean_all_ci")) %>%
  tab_spanner(label = "Threshold-specific NB", columns = c("nb10_ci", "nb20_ci", "all20_ci", "none20_ci")) %>%
  cols_label(
    nb_mean_model_ci = "Model",
    nb_mean_all_ci = "Treat-all",
    nb10_ci = "Model @0.10",
    nb20_ci = "Model @0.20",
    all20_ci = "Treat-all @0.20",
    none20_ci = "Treat-none @0.20"
  ) %>%
  style_gt("b")

file_a <- file.path(out_dir, "table_S9_metrics_632plus_panel_a.html")
file_b <- file.path(out_dir, "table_S9_metrics_632plus_panel_b.html")
gtsave(gt_a, file_a)
gtsave(gt_b, file_b)
write.csv(panel_a, file.path(out_dir, "table_S9_metrics_632plus_panel_a.csv"), row.names = FALSE)
write.csv(panel_b, file.path(out_dir, "table_S9_metrics_632plus_panel_b.csv"), row.names = FALSE)

combined <- paste0(
  "<!DOCTYPE html><html lang='en'><head><meta charset='utf-8'>",
  "<style>body{background-color:white;}</style></head><body>",
  paste(c(as_raw_html(gt_a), as_raw_html(gt_b)), collapse = "\n<hr>\n"),
  "</body></html>"
)
file_all <- file.path(out_dir, "table_S9_metrics_632plus.html")
writeLines(combined, file_all)

legend <- paste(
  "Supplementary Table S9. Bootstrap .632+ metrics of the article-selected models.",
  "Panel (a): n (events), hard-label AUC .632+ (published value), probability-based AUC .632+, G-mean, Brier, Brier skill score (BSS), calibration slope and calibration-in-the-large (CITL), each with 95% CI.",
  "Panel (b): mean net benefit (NB) over thresholds 0.05\u20130.20 for the model and treat-all, NB at thresholds 0.10 and 0.20 for the model, NB at 0.20 for treat-all, and treat-none fixed at zero.",
  "AUC hard reproduces the published value from hard 0/1 labels; AUC prob is the conventional AUROC. CI, confidence interval; DCA, decision curve analysis.",
  sep = "\n\n"
)
writeLines(legend, file.path(out_dir, "table_S9_legend.md"))

cat("Saved:", file_all, "\n")
cat("Saved:", file_a, "\n")
cat("Saved:", file_b, "\n")
