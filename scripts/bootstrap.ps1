$ErrorActionPreference = "Stop"

$projectRoot = Split-Path -Parent $PSScriptRoot
$vendorRoot = Join-Path $projectRoot "vendor"
$venvRoot = Join-Path $projectRoot ".venvs"

New-Item -ItemType Directory -Force $vendorRoot | Out-Null
New-Item -ItemType Directory -Force $venvRoot | Out-Null

$repositories = [ordered]@{
    "ClashRoyaleBuildABot" = "https://github.com/Pbatch/ClashRoyaleBuildABot.git"
    "py-clash-bot" = "https://github.com/pyclashbot/py-clash-bot.git"
    "RoyaleSim" = "https://github.com/RoyaleGym/RoyaleSim.git"
    "KataCR" = "https://github.com/wty-yy/KataCR.git"
    "CRBot-public" = "https://github.com/krazyness/CRBot-public.git"
}

foreach ($entry in $repositories.GetEnumerator()) {
    $target = Join-Path $vendorRoot $entry.Key
    if (-not (Test-Path $target)) {
        git clone --depth 1 $entry.Value $target
    }
}

$buildABotPython = Join-Path $venvRoot "buildabot\Scripts\python.exe"
$pyClashBotPython = Join-Path $venvRoot "pyclashbot\Scripts\python.exe"


uv venv (Join-Path $venvRoot "buildabot") --python 3.12
uv pip install --python $buildABotPython -e (Join-Path $vendorRoot "ClashRoyaleBuildABot[cpu]")

uv venv (Join-Path $venvRoot "pyclashbot") --python 3.12
uv pip install --python $pyClashBotPython -e (Join-Path $vendorRoot "py-clash-bot")
uv pip install --python $pyClashBotPython pytest

Write-Output "Bootstrap complete. Next: build rust/vision and rust/sim (see their README)."

