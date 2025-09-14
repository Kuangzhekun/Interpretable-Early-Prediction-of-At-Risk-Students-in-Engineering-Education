# Deployment Memo  One-Click Reproduction

## What changed (high-level)
- Added eproduce.ps1 (Windows one-click): env check  venv  deps  data check  preprocess  train/eval  figures  LaTeX table  artifact summary.
- Default FAST_RUN pipeline for fast, meaningful artifacts; full pipeline via $env:FAST_RUN='0'.
- Unified Python interpreter usage (&  -m pip ..., &  script.py).
- Auto-extract nonymisedData.zip if present.
- Robust artifact checks and end-of-run summary.
- Key table generator writes an explanatory placeholder when data is insufficient.
- Cross-platform CLI: python -m code.cli reproduce --fast|--full.

## Fast vs Full
- Fast (default): LogisticRegression; weeks [8, 20, 36]; seeds [42, 43]; ~2 minutes.
- Full: all models  weeks  seeds; longer runtime; $env:FAST_RUN='0'.

## Artifacts
- esults.csv
- data/processed_oulad.pkl
- paper_figures/auc_over_time_q2.png, paper_figures/f1_score_over_time_q2.png
- 	able1_keypoints.tex
- Logs in logs/run_*.log

## How to run (from repo root)
- Windows PowerShell (recommended):
`powershell
PowerShell -ExecutionPolicy Bypass -File .\reproduce.ps1
`
- Cross-platform CLI:
`ash
python -m code.cli reproduce --fast
`
- Full experiments:
`powershell
='0'
PowerShell -ExecutionPolicy Bypass -File .\reproduce.ps1
`
Or
`ash
python -m code.cli reproduce --full
`

## Environment reset (local cleanup)
Run from repo root to reset state while keeping raw data:
- Delete virtual env: .venv/
- Delete outputs: esults.csv, data/processed_oulad.pkl, paper_figures/, logs/, 	able1_keypoints.tex, esults_summary.csv
- Keep nonymisedData/ (raw CSVs) or nonymisedData.zip

## Troubleshooting
- Python not found: install Python 3.10+ and ensure python or py is in PATH.
- PyTorch install: CPU-only is fine; CUDA builds optional.
- RandomForest failures on constrained envs: use FAST_RUN (LogisticRegression only) or reduce RF params.
- Key table empty: run more weeks/models/seeds (or set FAST_RUN=0).

## Verification checklist
- [ ] data/processed_oulad.pkl exists
- [ ] esults.csv exists and non-empty
- [ ] paper_figures/*.png generated
- [ ] 	able1_keypoints.tex generated (placeholder acceptable in fast mode)
- [ ] No errors in logs/run_*.log
