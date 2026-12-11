# MBL2 ML-HTLV: Machine Learning for HAM/TSP Prediction

Python codes implementing ten Machine Learning Models (MLMs) to predict progression to HAM/TSP in People Living with HTLV (PLwHTLV).

## 📁 Repository Structure

The repository organizes four scenarios by dataset, each in a separate folder:

- **clinical_dataset**: MBL2 as biomarker (haplotypes) with clinical and demographic data.
- **MBL2_ILs_dataset**: MBL2 (haplotypes) with interleukin levels (TNF, IL10, IL6, IL1, IL8) and demographics.
- **MBL2_ILs_significant_variants**: MBL2 (per-locus variants) with IL6 (HAM/TSP-associated) and demographics.
- **MBL2_non_clinical_dataset**: MBL2 (per-locus variants) with demographics only.

For reproducibility and consistency between the analysis scripts and the manuscript, different dataset names were used in the codebase and in the article text. The correspondence between script-level dataset names and manuscript dataset names is described below.

**clinical_dataset**
(Manuscript: MBL2-Haplotypes-Clinical)
Dataset containing MBL2 haplotypes evaluated as biomarkers, combined with clinical status (HAM/TSP) and demographic variables.

**MBL2_ILs_dataset**
(Manuscript: MBL2-Haplotypes-ILs)
Dataset including MBL2 haplotypes, plasma interleukin levels (TNF, IL-10, IL-6, IL-1β, IL-8), and demographic information.

**MBL2_ILs_significant_variants**
(Manuscript: MBL2_ILs_significant_variants)
Dataset comprising per-locus MBL2 genetic variants (MBL-550, MBL-221, MBL EXON), interleukin levels associated with HAM/TSP (IL-6), and demographic variables.

**MBL2_non_clinical_dataset**
(Manuscript: MBL2-Variants-Demographics)
Dataset containing per-locus MBL2 genetic variants and demographic variables only, without clinical status or cytokine measurements.

Each folder contains:
- `datasets/`: Datasets used in the pipeline.
- `exploratoryanalysis/`: Exploratory data analysis results.
- `models/`: Trained ML models.
- `results/`: Performance metrics and XAI outputs.
- `scripts/`: Jupyter notebooks and auxiliary scripts.

## 📋 Main Notebooks

Four main notebooks per scenario implement the complete pipeline:

- `1_MEST-HTLV_MBL2_CLINICAL_Exploratory_analysis.ipynb`: Exploratory data analysis.
- `2_MEST-HTLV_MBL2_CLINICAL_Define_models_and_optimization.ipynb`: Model definition and hyperparameter optimization.
- `3_MEST-HTLV_MBL2_CLINICAL_Evaluation_metrics.ipynb`: Predictive performance evaluation.
- `4_MEST-HTLV_MBL2_CLINICAL_XAI.ipynb`: Explainable AI (XAI) methods.

## 📊 Data Dictionary

### Demographic and Outcome Variables
| Column  | Encoding                     |
|---------|------------------------------|
| SEX    | M=0, F=1                    |
| HAMTSP | No myelopathy=0, HAM/TSP=1  |

- Time living with HTLV: In years (continuous variable)
  
### MBL2 SNPs dictonary and haplotype encoding (3 functional levels)
Applied independently per locus (-550, -221, Exon 1):
 - **SNPs of MBL2:**
    - **MBL-550:**
        - HH = 0
        - HL = 1
        - LL = 2
    - **MBL-221:**
        - YY = 0
        - YX = 1
        - XX = 2
    - **MBL EXON:**
        - AO = 0
        - AA = 1
        - OO = 2
          
**MBL2 Producer Categories (Individual Level)**

Genotypes were grouped into three functional categories based on predicted MBL serum levels, considering the combination of high-expression (HYA, LYA) and low-expression (LXA, HYO, LYO) haplotypes. The variant alleles (O) refer to the low-expression haplotypes (LXA, HYO, LYO).

    High Producer (Coded as 2):
    Individuals carrying two high-expression haplotypes.
    Examples: HYA/HYA, HYA/LYA, LYA/LYA.
    → Associated with high serum MBL levels.

    Intermediate Producer (Coded as 1):
    Individuals carrying one high-expression haplotype and one low-expression haplotype, or the LXA/LXA genotype.
    Examples: HYA/LXA, LYA/LXA, HYA/HYO, HYA/LYO, LYA/LYO, LXA/LXA.
    → Associated with intermediate serum MBL levels.

    Low/Deficient Producer (Coded as 0):
    Individuals carrying two low-expression haplotypes, excluding LXA/LXA.
    Examples: HYO/LXA, HYO/LYO, LYO/LYO, LXA/LYO.
    → Associated with low or deficient serum MBL levels.

**Haplotype categorization generated according to the literature** 
- [https://doi.org/10.1016/j.ijid.2011.04.008](https://doi.org/10.1016/j.ijid.2011.04.008)

### Clinical Symptoms
- **Urinary symptoms**: 0=Absence, Polyuria=1, Dysuria=2, Incontinence=3, Nocturia=4.
- **Pain**: 0=Absence, Nonspecific=1, Joint=2, Lower back=3 and limbs=3.
- **Neurological**: 0=Absence, Paresthesia=1, Hyperreflexia=2, Spasticity/Neurogenic bladder=3.

## 🧪 Calibration, DCA and Supplementary Outputs

Scripts in `calibration_best_models/` run after the main notebooks and consume the trained models in each scenario folder. `calibration_dca.py` is the shared helper imported by steps 1, 2 and 7; it is not run directly. Run the numbered scripts in order:

| Step | Script | Purpose | Main output |
|------|--------|---------|-------------|
| 1 | `1_run_calibration_dca.py` | calibration curves and DCA curves per scenario | `results/<scenario>/*.png`, `dca_*.csv` |
| 2 | `2_eval_calibration.py` | leave-one-out calibration metrics | `results/calibration_metrics.csv` |
| 3 | `3_eval_dca.py` | DCA summary merged with calibration metrics | `results/dca_summary.csv` |
| 4 | `4_eval_nb_band.py` | mean net benefit in the 0.05–0.20 band | console output |
| 5 | `5_summarize_best_models.py` | article-selected model per scenario | `results/best_models_summary.csv` |
| 6 | `6_bootstrap_632plus_metrics.py` | 1,000-replicate bootstrap .632+ CIs | `results/bootstrap_632plus_metrics.csv`, `results/bootstrap_632plus_nb.csv` |
| 7 | `7_make_supplementary_figure.py` | Figures S7/S8 and combined data CSV | `results/figure_S7_best_models.*`, `results/figure_S8_auc_comparison.*`, `results/figures_tables_S7_S8_S9_data.csv` |
| 8 | `8_make_supplementary_table_s9.R` | Supplementary Table S9 as `gt` HTML/CSV | `results/table_S9_metrics_632plus*.html`, `results/table_S9_metrics_632plus*.csv`, `results/table_S9_legend.md` |

```bash
python calibration_best_models/1_run_calibration_dca.py
python calibration_best_models/2_eval_calibration.py
python calibration_best_models/3_eval_dca.py
python calibration_best_models/4_eval_nb_band.py
python calibration_best_models/5_summarize_best_models.py
python calibration_best_models/6_bootstrap_632plus_metrics.py
python calibration_best_models/7_make_supplementary_figure.py
Rscript calibration_best_models/8_make_supplementary_table_s9.R
```

Steps 5 and 6 are independent; steps 7 and 8 need steps 2 and 6. Step 8 needs R 4.4.1 with `gt`; Python dependencies are in `MBL2_ML_environment.yml`.

## 🚀 Quick Start

1. Clone: `git clone <URL>`.
2. Install: `pip install -r requirements.txt` (create if needed).
3. Run notebooks sequentially per scenario.
4. For calibration, DCA and supplementary outputs, run the numbered scripts in `calibration_best_models/` in order (see "Calibration, DCA and Supplementary Outputs" above).

Start with `1_Exploratory_analysis.ipynb` in Jupyter.

## 🔬 Scientific Context

Evaluates MBL2 as biomarker for HAM/TSP progression in HTLV using ML with demographic, clinical, and interleukin data. Focuses on functional haplotypes and per-locus variants.
