$ErrorActionPreference = "Stop"
$root = Split-Path -Parent $MyInvocation.MyCommand.Path
$exe = Get-ChildItem "$root\llama" -Filter "llama-server.exe" -Recurse | Select-Object -First 1
if (-not $exe) {
  throw "llama-server.exe não encontrado em $root\llama"
}
$model = Join-Path $root "models\qwen2.5-3b-instruct-q4_k_m.gguf"
if (-not (Test-Path $model)) {
  throw "Modelo GGUF não encontrado em $model"
}

Write-Host "Subindo Qwen 2.5 3B (Vulkan GPU) em http://127.0.0.1:11435 ..."
& $exe.FullName -m $model --host 127.0.0.1 --port 11435 -ngl 99 -c 4096 --alias qwen2.5:3b
