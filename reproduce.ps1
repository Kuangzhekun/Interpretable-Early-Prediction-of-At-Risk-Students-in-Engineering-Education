$ErrorActionPreference = "Stop"

try { [Console]::OutputEncoding = [System.Text.Encoding]::UTF8 } catch {}
if (-not $env:FAST_RUN) { $env:FAST_RUN = '1' }
Write-Host ("FAST_RUN=" + $env:FAST_RUN) -ForegroundColor DarkCyan

Write-Host "[1/7] Detecting Python..." -ForegroundColor Cyan
$pythonCandidates = @("python", "py -3.12", "py -3.11", "py -3.10", "py")
$python = $null
$ver = ""
foreach ($cand in $pythonCandidates) {
    try {
        $ver = & $cand -V 2>&1
        if ($LASTEXITCODE -eq 0 -or $ver) { $python = $cand; break }
    } catch {}
}
if (-not $python) { Write-Host "Python not found. Please install Python 3.10+ and add to PATH." -ForegroundColor Red; exit 1 }
Write-Host "Detected: $ver"

Write-Host "[2/7] Creating venv (.venv)..." -ForegroundColor Cyan
if (-not (Test-Path .venv)) { & $python -m venv .venv }

Write-Host "[3/7] Activating venv and installing dependencies..." -ForegroundColor Cyan
$venvPython = ".venv/Scripts/python.exe"
if (Test-Path $venvPython) { $python = $venvPython }
& $python -m pip install --upgrade pip
& $python -m pip install -r requirements.txt

Write-Host "[4/7] Verifying anonymisedData/..." -ForegroundColor Cyan
if (-not (Test-Path anonymisedData)) {
    if (Test-Path anonymisedData.zip) {
        Write-Host "Found anonymisedData.zip, extracting..." -ForegroundColor Yellow
        try { Expand-Archive -Path anonymisedData.zip -DestinationPath . -Force } catch { Write-Host "Extract failed: $($_.Exception.Message)" -ForegroundColor Red }
    }
}
if (-not (Test-Path anonymisedData)) {
    Write-Host "Missing anonymisedData/. Please place OULAD CSVs under anonymisedData/." -ForegroundColor Yellow
    Write-Host "Required: assessments.csv, courses.csv, studentAssessment.csv, studentInfo.csv, studentRegistration.csv, studentVle.csv, vle.csv"
    exit 2
}

Write-Host "[5/7] Preprocessing data..." -ForegroundColor Cyan
& $python .\code\preprocess_oulad.py

Write-Host "[6/7] Training & evaluating (this can take a while)..." -ForegroundColor Cyan
$logDir = "logs"
if (-not (Test-Path $logDir)) { New-Item -ItemType Directory -Path $logDir | Out-Null }
$timestamp = Get-Date -Format "yyyyMMdd_HHmmss"
$logFile = Join-Path $logDir ("run_" + $timestamp + ".log")
try { & $python .\code\train.py *>&1 | Tee-Object -FilePath $logFile } catch { Write-Host "Training failed. See: $logFile" -ForegroundColor Red; exit 4 }

if (-not (Test-Path .\results.csv)) { Write-Host "results.csv not found. See: $logFile" -ForegroundColor Red; exit 5 }

Write-Host "[7/7] Generating figures and key table..." -ForegroundColor Cyan
& $python .\code\visualize_results.py
& $python .\code\generate_key_table.py

Write-Host "Reproduction finished." -ForegroundColor Green
Write-Host "`nArtifacts:" -ForegroundColor DarkGreen
$mark = if (Test-Path .\results.csv) { "[OK]" } else { "[NO]" }; Write-Host ("  $mark results.csv")
$mark = if (Test-Path .\paper_figures) { "[OK]" } else { "[NO]" }; Write-Host ("  $mark paper_figures/")
$mark = if (Test-Path .\table1_keypoints.tex) { "[OK]" } else { "[NO]" }; Write-Host ("  $mark table1_keypoints.tex")
$mark = if (Test-Path .\data\processed_oulad.pkl) { "[OK]" } else { "[NO]" }; Write-Host ("  $mark data/processed_oulad.pkl")
