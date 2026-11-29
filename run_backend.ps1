# Run the VisionQC FastAPI backend.
# Creates/activates backend/.venv, installs deps if needed, starts uvicorn on :8000.

$ErrorActionPreference = "Stop"
Set-Location "$PSScriptRoot\backend"

if (-not (Test-Path ".venv")) {
    python -m venv .venv
}

& ".\.venv\Scripts\Activate.ps1"
pip install -r requirements.txt --quiet

uvicorn app.main:app --reload --port 8000
