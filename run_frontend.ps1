# Run the VisionQC frontend dev server.
# Installs node_modules if needed, starts Vite on :5173.

$ErrorActionPreference = "Stop"
Set-Location "$PSScriptRoot\frontend"

if (-not (Test-Path "node_modules")) {
    npm install
}

npm run dev
