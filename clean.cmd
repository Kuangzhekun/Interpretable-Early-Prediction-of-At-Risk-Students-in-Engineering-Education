@echo off
setlocal

echo Cleaning virtual environment and artifacts (keeping anonymisedData/)...

if exist .\.venv rmdir /s /q .\.venv
if exist results.csv del /q results.csv
if exist results_summary.csv del /q results_summary.csv
if exist table1_keypoints.tex del /q table1_keypoints.tex
if exist paper_figures rmdir /s /q paper_figures
if exist logs rmdir /s /q logs
if exist data rmdir /s /q data

echo Done.
exit /b 0
