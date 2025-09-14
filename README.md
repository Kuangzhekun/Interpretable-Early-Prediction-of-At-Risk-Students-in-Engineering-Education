# Interpretable Early Prediction of At-Risk Students in Engineering Education

This repository contains code and artifacts for the paper:

"Interpretable Early Prediction of At-Risk Students in Engineering Education through Dynamic Multimodal Learning Analytics" (submitted to CAEE).

## Contents
- `code/`: Data processing, training, evaluation, visualization, and table generation scripts
- `figures/`: Camera-ready figure PDFs (300 dpi)
- `artifacts/`: Manuscript (Wiley review PDF), Supplementary PDF, and cover letter
- `docs/`: Additional documentation (to be extended)

## Environment
Python 3.10+

Install dependencies:
```bash
pip install -r requirements.txt
```

### One-click Reproduction

**For Windows (double-click):**
1) Double-click `reproduce.cmd` (it internally calls the PowerShell script to run the full pipeline).
2) Alternatively, run in PowerShell:
```powershell
PowerShell -ExecutionPolicy Bypass -File .\reproduce.ps1
```

**Cross-platform CLI:**
```bash
python -m code.cli reproduce --fast
```

This will:
- Verify the environment and the `anonymisedData/` data folder (and auto-extract from `anonymisedData.zip` if present).
- Preprocess raw OULAD CSVs into `data/processed_oulad.pkl`.
- Run experiments (in fast mode by default), generating `results.csv`.
- Generate figures into `paper_figures/*.png`.
- Create the key timepoint table as `table1_keypoints.tex`.

**Fast mode (default)**: runs LogisticRegression + RandomForest at weeks 8/20/36 with 2 seeds, producing meaningful tables quickly.

**Full experiments** (all models × weeks × seeds):
```powershell
$env:FAST_RUN = '0'
PowerShell -ExecutionPolicy Bypass -File .\reproduce.ps1
```
or
```bash
python -m code.cli reproduce --full
```

## Data
We use the public Open University Learning Analytics Dataset (OULAD). Please download the raw CSVs and place them under `anonymisedData/`.
Alternatively, if `anonymisedData.zip` exists in the repository root, the script will auto-extract it to `anonymisedData/`.

## Reproduce Results (manual)
1. Train and evaluate:
```bash
python code/train.py
```
2. Summarize and plot:
```bash
python code/visualize_results.py
python code/generate_key_table.py
```

## Model Overview
- MultimodalAttentionNet: static (MLP) + sequential (bi-GRU) with cross-attention
- Ablations: SequenceOnly (bi-GRU), NoAttention (concat fusion)
- Baselines: Logistic Regression, Random Forest

## Metrics
- Classification: Accuracy, Precision, Recall, F1, AUC, AUPRC
- Calibration: ECE, Brier
- Reported as mean ± std over 5 runs; confidence intervals at key timepoints

## Docs
- See `docs/REPRODUCTION_REPORT.md` for the reproduction/deployment notes and improvement plan.

## Citation
Please cite using `CITATION.cff`.

## License
MIT (see `LICENSE`).


