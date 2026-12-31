param(
    [int]$Port = 11437,
    [string]$BindHost = "127.0.0.1",
    [string]$ApiKey = "",
    [switch]$Cpu
)

$ErrorActionPreference = "Stop"
$Root = Split-Path -Parent $PSScriptRoot
$Py = Join-Path $Root ".venv-server\Scripts\python.exe"
$Model4B = Join-Path $Root "runtime\models\driveclick-hybrid-4b-standalone"
$Model3B = Join-Path $Root "runtime\models\driveclick-hybrid-3b-standalone"
$ModelDir = if (Test-Path (Join-Path $Model4B "decision_heads.pt")) { $Model4B } else { $Model3B }

if (-not (Test-Path $Py)) {
    throw "Ambiente nao encontrado: $Py"
}
if (-not (Test-Path (Join-Path $ModelDir "decision_heads.pt"))) {
    throw "Modelo standalone nao encontrado em: $ModelDir"
}

$env:HF_HUB_OFFLINE = "1"
$env:TRANSFORMERS_OFFLINE = "1"

$ArgsList = @(
    (Join-Path $Root "server\serve_hybrid.py"),
    "--model-dir", $ModelDir,
    "--host", $BindHost,
    "--port", "$Port"
)
if ($Cpu) {
    $env:CUDA_VISIBLE_DEVICES = ""
} else {
    $ArgsList += "--load-in-4bit"
}
if ($ApiKey -ne "") {
    $ArgsList += @("--api-key", $ApiKey)
}

& $Py @ArgsList
