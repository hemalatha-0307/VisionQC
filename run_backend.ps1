# Run the VisionQC FastAPI backend.
# Creates/activates backend/.venv, installs deps if needed, starts uvicorn on :8000.

$ErrorActionPreference = "Stop"
Set-Location "$PSScriptRoot\backend"

if (-not (Test-Path ".venv")) {
    # Prefer Python 3.11 via the py launcher; newer versions lack wheels for some dependencies
    if (Get-Command py -ErrorAction SilentlyContinue) {
        py -3.11 -m venv .venv
    } else {
        python -m venv .venv
    }
}

& ".\.venv\Scripts\Activate.ps1"
pip install -r requirements.txt --quiet

uvicorn app.main:app --reload --port 8000
