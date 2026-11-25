# Final (frozen) A2 models: all 328 A2 dev clips (291 dev + 37 YouTube; no Instagram), no validation fold,
# configs/3001.yaml, 35 epochs, last epoch, seeds 0 and 1. No test set access (--all-dev refuses --evaluate-test).
# Usage: run_final.ps1   -> workdir/research/final_a2_s{seed}/last.pt ; log results/final_a2/final_runs.log
Set-Location (Split-Path $PSScriptRoot -Parent | Split-Path -Parent)
$log = "results/final_a2/final_runs.log"
foreach ($seed in 0, 1) {
  $out = "workdir/research/final_a2_s${seed}"
  if (Test-Path "$out/last.pt") { "skip $out (done)" | Out-File -Append -Encoding utf8 $log; continue }
  "$(Get-Date -Format s) start final_a2 seed $seed" | Out-File -Append -Encoding utf8 $log
  & .\.venv\Scripts\python.exe scripts/train_research.py `
    --manifest results/stage_6_sgkf_split/manifest_dev_v3.csv `
    --split results/stage_6_sgkf_split/split_dev_sgkf_v3_no_instagram.json `
    --skeletons-root data/processed/skeletons_v2_dev_v3 `
    --config configs/3001.yaml --all-dev --seed $seed --out $out --epochs 35 --device cuda:0 2>&1 |
    Select-String -Pattern "^(all-dev|device|epoch=1 |epoch=35|ALL-DEV)" | ForEach-Object { $_.Line } |
    Out-File -Append -Encoding utf8 $log
  "$(Get-Date -Format s) end final_a2 seed $seed exit $LASTEXITCODE" | Out-File -Append -Encoding utf8 $log
}
"ALL DONE final_a2" | Out-File -Append -Encoding utf8 $log
