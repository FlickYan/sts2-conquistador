param(
    [string]$RunTag = "v6_03",
    [int]$Iters = 48,
    [string]$InitCkpt = "runs/ckpts_v5_04_a0/v5_04_best.pt",
    [string]$Stage = "a0",
    [double]$A10Mix = 0.12,
    [switch]$SkipPull
)

$ErrorActionPreference = "Stop"
$RepoRoot = Split-Path -Parent $PSScriptRoot
Set-Location $RepoRoot

$Utf8NoBom = New-Object System.Text.UTF8Encoding($false)
[Console]::OutputEncoding = $Utf8NoBom
$OutputEncoding = $Utf8NoBom
$env:PYTHONUTF8 = "1"
$env:PYTHONUNBUFFERED = "1"
$env:HF_HUB_DISABLE_SYMLINKS_WARNING = "1"
$env:HF_HUB_DISABLE_PROGRESS_BARS = "1"
$env:DOTNET_ROLL_FORWARD = "Minor"

Write-Host "==========================================================" -ForegroundColor Cyan
Write-Host "  STS2 Conquistador - Windows RTX 3060 Trainer Launcher" -ForegroundColor Cyan
Write-Host "  RunTag=$RunTag | Stage=$Stage | Iters=$Iters | A10Mix=$A10Mix" -ForegroundColor Cyan
Write-Host "==========================================================" -ForegroundColor Cyan

# 1. Pull latest code (non-fatal)
if (-not $SkipPull -and (Get-Command git -ErrorAction SilentlyContinue)) {
    Write-Host "[1/5] Pulling latest code from git..." -ForegroundColor Yellow
    $ErrorActionPreference = "Continue"
    git pull --ff-only
    $ErrorActionPreference = "Stop"
}

# 2. Verify .NET 9 Runtime
Write-Host "[2/5] Checking .NET 9 Runtime..." -ForegroundColor Yellow
$DotnetExe = $null
if (Get-Command dotnet -ErrorAction SilentlyContinue) {
    $DotnetExe = (Get-Command dotnet).Source
} elseif (Test-Path "C:\Program Files\dotnet\dotnet.exe") {
    $DotnetExe = "C:\Program Files\dotnet\dotnet.exe"
    $env:PATH = "C:\Program Files\dotnet;$env:PATH"
}

$HasNet9 = $false
if ($DotnetExe) {
    $runtimes = & $DotnetExe --list-runtimes 2>$null | Out-String
    if ($runtimes -match "Microsoft\.NETCore\.App 9\.") {
        $HasNet9 = $true
    }
}

if (-not $HasNet9) {
    Write-Host "  .NET 9 Runtime not found." -ForegroundColor Red
    if (Get-Command winget -ErrorAction SilentlyContinue) {
        Write-Host "  Installing Microsoft.DotNet.Runtime.9 via winget..." -ForegroundColor Yellow
        $ErrorActionPreference = "Continue"
        winget install -e --id Microsoft.DotNet.Runtime.9 --accept-source-agreements --accept-package-agreements
        $ErrorActionPreference = "Stop"
        if (Test-Path "C:\Program Files\dotnet\dotnet.exe") {
            $DotnetExe = "C:\Program Files\dotnet\dotnet.exe"
            $env:PATH = "C:\Program Files\dotnet;$env:PATH"
            $env:DOTNET_BIN = $DotnetExe
        }
    } else {
        Write-Host "  Please install .NET 9 Runtime from: https://dotnet.microsoft.com/download/dotnet/9.0" -ForegroundColor Red
        exit 1
    }
}
$env:DOTNET_BIN = $DotnetExe
Write-Host "  OK: $DotnetExe (.NET 9 detected)" -ForegroundColor Green

# 3. Resolve Python + CUDA PyTorch
Write-Host "[3/5] Checking Python + CUDA PyTorch..." -ForegroundColor Yellow
$CheckScript = "import torch, numpy, huggingface_hub; assert torch.cuda.is_available(); print(torch.cuda.get_device_name(0), 'bf16=' + str(torch.cuda.is_bf16_supported()))"

function Test-PyEnv([string]$ExePath) {
    if (-not $ExePath) { return $null }
    $ErrorActionPreference = "Continue"
    $out = & $ExePath -c $CheckScript 2>$null
    $rc = $LASTEXITCODE
    $ErrorActionPreference = "Stop"
    if ($rc -eq 0) { return ($out | Out-String).Trim() }
    return $null
}

$PyExe = $null
$GpuInfo = $null
$VenvPy = Join-Path $RepoRoot ".venv\Scripts\python.exe"

foreach ($cand in @($VenvPy, (Get-Command python -ErrorAction SilentlyContinue | ForEach-Object { $_.Source }))) {
    if ($cand -and ($cand -notmatch "WindowsApps\\python") -and (Test-Path $cand)) {
        $info = Test-PyEnv $cand
        if ($info) {
            $PyExe = $cand
            $GpuInfo = $info
            break
        }
    }
}

if (-not $PyExe) {
    $BasePy = $null
    $PyCandidates = @()
    if (Get-Command py -ErrorAction SilentlyContinue) {
        $ErrorActionPreference = "Continue"
        $p311 = (& py -3.11 -c "import sys; print(sys.executable)" 2>$null | Out-String).Trim()
        if ($p311) { $PyCandidates += $p311 }
        $p312 = (& py -3.12 -c "import sys; print(sys.executable)" 2>$null | Out-String).Trim()
        if ($p312) { $PyCandidates += $p312 }
        $p3 = (& py -3 -c "import sys; print(sys.executable)" 2>$null | Out-String).Trim()
        if ($p3) { $PyCandidates += $p3 }
        $ErrorActionPreference = "Stop"
    }
    if (Get-Command python -ErrorAction SilentlyContinue) {
        $PyCandidates += (Get-Command python).Source
    }
    foreach ($c in $PyCandidates) {
        if ($c -and ($c -notmatch "WindowsApps\\python") -and (Test-Path $c)) {
            $ErrorActionPreference = "Continue"
            & $c -c "import sys; assert sys.version_info >= (3, 10)" 2>$null
            $ok = ($LASTEXITCODE -eq 0)
            $ErrorActionPreference = "Stop"
            if ($ok) { $BasePy = $c; break }
        }
    }

    if (-not $BasePy -or -not (Test-Path $BasePy)) {
        Write-Host "  Python 3.11+ not found. Installing Python 3.11 via winget..." -ForegroundColor Yellow
        if (Get-Command winget -ErrorAction SilentlyContinue) {
            winget install -e --id Python.Python.3.11 --accept-source-agreements --accept-package-agreements
            Write-Host "  Python installed! Please close & re-open terminal and run this script again." -ForegroundColor Cyan
            exit 0
        }
        Write-Host "  Please install Python 3.11 from https://www.python.org/downloads/windows/" -ForegroundColor Red
        exit 1
    }

    if (-not (Test-Path $VenvPy)) {
        Write-Host "  Creating isolated .venv with $BasePy ..." -ForegroundColor Yellow
        & $BasePy -m venv (Join-Path $RepoRoot ".venv")
    }
    $PyExe = $VenvPy
    & $PyExe -m pip install --upgrade pip
    & $PyExe -m pip install numpy huggingface_hub

    foreach ($cu in @("cu128", "cu126", "cu124")) {
        Write-Host "  Installing PyTorch ($cu) into .venv..." -ForegroundColor Yellow
        $ErrorActionPreference = "Continue"
        & $PyExe -m pip install --upgrade --force-reinstall torch --index-url ("https://download.pytorch.org/whl/" + $cu)
        $ErrorActionPreference = "Stop"
        $GpuInfo = Test-PyEnv $PyExe
        if ($GpuInfo) { break }
    }

    if (-not $GpuInfo) {
        Write-Host "  ERROR: torch.cuda.is_available() is False!" -ForegroundColor Red
        $ErrorActionPreference = "Continue"
        & $PyExe -c "import sys, torch; print('Python:', sys.version); print('Torch:', torch.__version__, 'CUDA:', torch.version.cuda, 'Avail:', torch.cuda.is_available())"
        $ErrorActionPreference = "Stop"
        exit 1
    }
}
Write-Host "  OK: $PyExe | GPU: $GpuInfo" -ForegroundColor Green

# 4. Load or prompt Hugging Face credentials (stored outside git repo in user profile)
Write-Host "[4/5] Checking Hugging Face Private Relay credentials..." -ForegroundColor Yellow
$TokenFile = Join-Path $env:USERPROFILE ".sts2_hf_token"
$RepoFile  = Join-Path $env:USERPROFILE ".sts2_hf_repo"

if (-not $env:HF_TOKEN) {
    if (Test-Path $TokenFile) {
        $env:HF_TOKEN = (Get-Content $TokenFile -Raw).Trim()
    } else {
        $tok = (Read-Host "  Paste your HF_TOKEN (hf_..., saved once to $TokenFile)").Trim()
        if (-not $tok) { Write-Host "  HF_TOKEN is required." -ForegroundColor Red; exit 1 }
        Set-Content -Path $TokenFile -Value $tok -NoNewline
        $env:HF_TOKEN = $tok
    }
}

if (-not $env:STS2_HF_REPO) {
    if (Test-Path $RepoFile) {
        $env:STS2_HF_REPO = (Get-Content $RepoFile -Raw).Trim()
    } else {
        $rep = (Read-Host "  Enter your private HF dataset repo (e.g. user/sts2-conquistador-private)").Trim()
        if (-not $rep) { Write-Host "  STS2_HF_REPO is required." -ForegroundColor Red; exit 1 }
        Set-Content -Path $RepoFile -Value $rep -NoNewline
        $env:STS2_HF_REPO = $rep
    }
}
Write-Host "  OK: HF Repo = $env:STS2_HF_REPO" -ForegroundColor Green

# 5. Pull private gamebin + prebuilt Sts2Headless.dll if missing
$HeadlessDll = Join-Path $RepoRoot "prebuilt\Sts2Headless.dll"
$PatchedDll  = Join-Path $RepoRoot "gamebin\patched\sts2.dll"
if (-not ((Test-Path $HeadlessDll) -and (Test-Path $PatchedDll))) {
    Write-Host "[5/5] Pulling private headless gamebin bundle from HF..." -ForegroundColor Yellow
    & $PyExe scripts\hf_relay.py pull-gamebin --hf-repo $env:STS2_HF_REPO
} else {
    Write-Host "[5/5] Headless gamebin already present." -ForegroundColor Green
}

$env:STS2_LIB = Join-Path $RepoRoot "gamebin\patched"

# 6. Pre-flight .NET 9 + Harmony verification (prevents CoreCLR 10 roll-forward breaking 0Harmony!)
Write-Host "[6/6] Verifying .NET 9 Harmony patches..." -ForegroundColor Yellow
$ErrorActionPreference = "Continue"
$probeOut = ('{"cmd":"start_run","character":"Ironclad","ascension":0,"seed":"preflight_01","lang":"en"}' | & $DotnetExe --roll-forward Minor $HeadlessDll 2>&1) | Out-String
$ErrorActionPreference = "Stop"
if ($probeOut -match "CoreCLR version 10" -or -not ($probeOut -match "Patched LocTable\.GetRawText")) {
    Write-Host "  ERROR: Harmony patches failed to load on .NET 9!" -ForegroundColor Red
    Write-Host $probeOut
    exit 1
}
Write-Host "  OK: .NET 9 Harmony patches active (0 errors)" -ForegroundColor Green

# Launch training!
New-Item -ItemType Directory -Force -Path (Join-Path $RepoRoot "logs") | Out-Null
$LogFile = Join-Path $RepoRoot ("logs\win3060_" + $RunTag + ".log")

Write-Host ""
Write-Host "Starting Brain $RunTag on win_3060 profile (6 workers x 3 envs, batch=512, bf16)..." -ForegroundColor Cyan
Write-Host "Log file: $LogFile" -ForegroundColor Cyan
Write-Host "Tip: Press Ctrl+C once to finish current iter, save & push to HF cleanly." -ForegroundColor DarkGray
Write-Host "Tip: Set Windows plugged-in Sleep to Never so training does not pause." -ForegroundColor DarkGray
Write-Host ""

$ErrorActionPreference = "Continue"
& $PyExe -u scripts\train_universal.py `
    --profile win_3060 `
    --run-tag $RunTag `
    --stage $Stage `
    --iters $Iters `
    --init-ckpt $InitCkpt `
    --a10-mix $A10Mix `
    --paired-seeds `
    --hf-repo $env:STS2_HF_REPO 2>&1 | Tee-Object -FilePath $LogFile -Append
