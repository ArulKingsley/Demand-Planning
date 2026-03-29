$ErrorActionPreference = "Stop"

Write-Host "Starting Demand Forecasting Project Setup..." -ForegroundColor Cyan

# Ensure we are in the script's directory
Set-Location $PSScriptRoot

# 1. Handle .env
if (-not (Test-Path ".env")) {
    if (Test-Path ".env.example") {
        Write-Host "Creating .env from .env.example..." -ForegroundColor Yellow
        Copy-Item ".env.example" ".env"
    } else {
        Write-Host "Warning: .env.example not found." -ForegroundColor Red
    }
} else {
    Write-Host ".env file already exists." -ForegroundColor Green
}

# 2. Setup Python Virtual Environment
if (-not (Test-Path ".venv")) {
    Write-Host "Creating Python virtual environment (.venv)..." -ForegroundColor Yellow
    python -m venv .venv
}

Write-Host "Installing backend dependencies..." -ForegroundColor Yellow
$pipCmd = ".\.venv\Scripts\pip.exe"
& $pipCmd install --upgrade pip
& $pipCmd install -r requirements.txt

# 3. Setup Frontend
Write-Host "Installing frontend dependencies..." -ForegroundColor Yellow
Push-Location frontend
npm install
Pop-Location

# 4. Starting services (in separate terminal windows)
Write-Host "Starting Backend and Frontend in separate windows..." -ForegroundColor Green
Start-Process powershell -ArgumentList "-NoExit", "-Command", "cd '$PSScriptRoot'; & '.\.venv\Scripts\Activate.ps1'; uvicorn backend.main:app --reload --port 8000"
Start-Process powershell -ArgumentList "-NoExit", "-Command", "cd '$PSScriptRoot\frontend'; npm run dev"

Write-Host "All services are booting up! Setup complete." -ForegroundColor Green
