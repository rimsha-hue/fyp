# Final (frozen) models of the Stage 7/8 comparison arms: all 328 A2 dev clips (291 dev + 37 YouTube; no
# Instagram), no validation fold, last epoch, seeds 0 and 1, same recipe as the Stage 7/8 fold runs.
# No test set access (every --all-dev path asserts no test clip in its training list).
#   original : scripts/train_original_sgkf.py train --all-dev   (config 3001, 70 epochs, whole clips)
#   stgcn    : scripts/train_research.py --model stgcn --all-dev (80 epochs, batch 16)
#   vjepa2   : scripts/train_vjepa2_probe.py --all-dev           (probe only, cached dev features, 20 epochs)
#   ctrgcn   : scripts/train_research.py --model ctrgcn --all-dev (65 epochs, batch 16)
# Usage: scripts/run_final_arms.ps1 original stgcn vjepa2 ctrgcn  -> workdir/research/final_<arm>_s{seed}/last.pt
# Log per arm: results/final_<arm>/final_runs.log
param([Parameter(ValueFromRemainingArguments = $true)][string[]]$Arms)
Set-Location (Split-Path $PSScriptRoot -Parent)
$py = ".\.venv\Scripts\python.exe"
$skel = @("--manifest", "results/stage_6_sgkf_split/manifest_dev_v3.csv",
          "--split", "results/stage_6_sgkf_split/split_dev_sgkf_v3_no_instagram.json",
          "--skeletons-root", "data/processed/skeletons_v2_dev_v3")
$recipe = @{ ctrgcn = @("--epochs", "65", "--batch", "16"); stgcn = @("--epochs", "80", "--batch", "16") }
foreach ($arm in $Arms) {
  $dir = "results/final_$arm"
  New-Item -ItemType Directory -Force $dir | Out-Null
  $log = "$dir/final_runs.log"
  foreach ($seed in 0, 1) {
    $tag = if ($arm -eq "original") { "orig" } else { $arm }
    $out = "workdir/research/final_${tag}_s${seed}"
    if (Test-Path "$out/last.pt") { "skip $out (done)" | Out-File -Append -Encoding utf8 $log; continue }
    "$(Get-Date -Format s) start final $arm seed $seed" | Out-File -Append -Encoding utf8 $log
    $pat = "^(all-dev|device|epoch=1 |epoch=(20|65|70|80) |ALL-DEV)|Error|Traceback"
    if ($arm -eq "original") {
      & $py scripts/train_original_sgkf.py train --all-dev --seed $seed --device cuda:0 --out $out 2>&1 |
        Select-String -Pattern $pat | ForEach-Object { $_.Line } | Out-File -Append -Encoding utf8 $log
    } elseif ($arm -eq "vjepa2") {
      & $py scripts/train_vjepa2_probe.py --all-dev --seed $seed --device cuda:0 --out $out 2>&1 |
        Select-String -Pattern $pat | ForEach-Object { $_.Line } | Out-File -Append -Encoding utf8 $log
    } else {
      & $py scripts/train_research.py --model $arm @($recipe[$arm]) @skel --all-dev --seed $seed `
        --out $out --device cuda:0 2>&1 |
        Select-String -Pattern $pat | ForEach-Object { $_.Line } | Out-File -Append -Encoding utf8 $log
    }
    "$(Get-Date -Format s) end final $arm seed $seed exit $LASTEXITCODE" | Out-File -Append -Encoding utf8 $log
  }
  "ALL DONE final $arm" | Out-File -Append -Encoding utf8 $log
}
