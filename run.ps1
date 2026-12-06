# One-command local setup + launch (Windows PowerShell)
$ErrorActionPreference = "Stop"
Set-Location $PSScriptRoot
if (-not (Test-Path .venv)) { python -m venv .venv }
.\.venv\Scripts\python.exe -m pip install -q -r requirements.txt
.\.venv\Scripts\python.exe data\generate_data.py | Out-Null
.\.venv\Scripts\python.exe -m sitesense.train
.\.venv\Scripts\python.exe -m sitesense.quality_gate
Write-Host "`nOpen http://127.0.0.1:8000  (API docs: http://127.0.0.1:8000/docs)`n"
.\.venv\Scripts\python.exe -m uvicorn app.main:app --port 8000
