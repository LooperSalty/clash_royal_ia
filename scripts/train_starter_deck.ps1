# Train a policy for a deck in the Rust battles (sim.train_ppo), at low priority.
#
#   .\scripts\train_starter_deck.ps1 -Name hog_1 -Init tmp\rl\hog26bb_1_best.pt
#   .\scripts\train_starter_deck.ps1 -Name starter_1 -Steps 6000000 -OpponentLevels 8-10
#
# Checkpoints: tmp\rl\<Name>_best.pt and _last.pt. Play one live with
#   .\scripts\climb.ps1 -Strategy ia -Checkpoint tmp\rl\<Name>_best.pt

param(
    [int]$Steps = 2000000,
    [int]$Envs = 128,
    # Start from a trained policy, kept under its own name.
    [string]$Init = '',
    [string]$Name = 'starter_ppo',
    [int]$EvalEvery = 500000,
    # live: the decks met live (scripts\build_live_decks.py); meta: ladder decks.
    [ValidateSet('live', 'meta')][string]$Opponent = 'live',
    [string]$EvalOpponent = 'live,meta',
    # Lowest-highest level of the opponent's cards; empty is what we meet live.
    [string]$OpponentLevels = '',
    # Simulator card names, in the order that fixes each hand slot's meaning.
    [string]$Deck = 'knight,archer,minions,arrows,fireball,giant,musketeer,minipekka'
)

$ErrorActionPreference = 'Stop'
$root = Split-Path $PSScriptRoot -Parent
$python = Join-Path $root '.venvs\buildabot\Scripts\python.exe'
$env:PYTHONIOENCODING = 'utf-8'
(Get-Process -Id $PID).PriorityClass = 'BelowNormal'
Set-Location $root

$options = @()
if ($Init) { $options += @('--init', $Init, '--value-warmup', 200000) }
if ($OpponentLevels) { $options += @('--opponent-levels', $OpponentLevels) }
& $python -m sim.train_ppo --name $Name --deck $Deck --lr 1e-4 --target-kl 0.02 `
    --opponent $Opponent --eval-opponent $EvalOpponent `
    --envs $Envs --rollout 128 --steps $Steps --eval-every $EvalEvery --eval-episodes 128 `
    @options
if ($LASTEXITCODE -ne 0) { throw "training failed ($LASTEXITCODE)" }
