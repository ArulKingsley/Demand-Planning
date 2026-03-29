#!/usr/bin/env powershell
<#
Production Startup Script for Demand Forecasting System
All pre-trained models from Kaggle are loaded on boot. No local retraining.
Both M5 and Rossmann datasets supported.
#>

param(
    [string]$port = "8000",
    [string]$host = "127.0.0.1"
)

Write-Host "╔════════════════════════════════════════════════════════╗" -ForegroundColor Cyan
Write-Host "║     DEMAND FORECASTING SYSTEM - PRODUCTION STARTUP     ║" -ForegroundColor Cyan
Write-Host "╚════════════════════════════════════════════════════════╝" -ForegroundColor Cyan

# Get script directory
$scriptPath = Split-Path -Parent $MyInvocation.MyCommand.Path
Set-Location $scriptPath

Write-Host "`n📦 Environment Setup" -ForegroundColor Yellow

# Activate venv
$venvPath = "..\.venv\Scripts\Activate.ps1"
if (Test-Path $venvPath) {
    Write-Host "  ✓ Activating Python virtual environment"
    & $venvPath
} else {
    Write-Host "  ⚠ Virtual environment not found at $venvPath" -ForegroundColor Red
    exit 1
}

# Load .env
if (Test-Path ".env") {
    Write-Host "  ✓ Environment file loaded (.env)"
} else {
    Write-Host "  ⚠ .env file not found" -ForegroundColor Yellow
}

Write-Host "`n🔍 Pre-flight Checks" -ForegroundColor Yellow

# Check models directory
if (Test-Path "models" -PathType Container) {
    $modelCount = (Get-ChildItem models -Filter "*.pkl" | Measure-Object).Count
    Write-Host "  ✓ Models directory: $modelCount .pkl files found"
} else {
    Write-Host "  ✗ Models directory not found" -ForegroundColor Red
    exit 1
}

# Check feature store
if (Test-Path "data/feature_store" -PathType Container) {
    Write-Host "  ✓ Feature store directory found"
} else {
    Write-Host "  ⚠ Feature store directory not found (will load on first request)" -ForegroundColor Yellow
}

Write-Host "`n🚀 Starting Services" -ForegroundColor Yellow

# Build and start frontend in background
Write-Host "  → Starting frontend (Vite) on http://localhost:5173"
$npmProcess = Start-Process powershell -ArgumentList "-NoExit", "-Command", "cd frontend; npm run dev" -PassThru
Write-Host "    Vite PID: $($npmProcess.Id)"

# Start backend API
Write-Host "  → Starting backend API on http://$host:$port"
Write-Host "`n━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━"

uvicorn backend.main:app --host $host --port $port --reload

Write-Host "`n━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━" -ForegroundColor Yellow
Write-Host "`n🛑 Backend shutdown. Cleaning up..." -ForegroundColor Yellow

# Kill frontend process
if ($npmProcess -and -not $npmProcess.HasExited) {
    Write-Host "  → Stopping frontend (PID: $($npmProcess.Id))"
    Stop-Process -Id $npmProcess.Id -Force -ErrorAction SilentlyContinue
}

Write-Host "`n✓ Shutdown complete" -ForegroundColor Green
