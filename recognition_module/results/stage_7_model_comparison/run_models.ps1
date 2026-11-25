# Stage 7 model comparison on the A2 clips and SGKF folds (validation only, test 9c5a1976 closed).
#   original : Ali's EfficientGCN setup (scripts/train_original_sgkf.py; config 3001, 70 epochs, whole clips)
#   ctrgcn   : CTR-GCN port, authors' NW-UCLA recipe (65 epochs, batch 16, lr 0.1, steps [50], warm-up 5)
#   stgcn    : ST-GCN port, authors' NTU recipe scaled to batch 16 (80 epochs, lr 0.025, steps [10, 50])
#   efficientgcn = the existing Stage 6 A2 runs (s6_sgkf_a2_*), not re-run.
# Usage: run_models.ps1 original ctrgcn stgcn   -> workdir/research/s7_<arm>_s{seed}_f{fold}
# Log: results/stage_7_model_comparison/model_runs.log
param([Parameter(ValueFromRemainingArguments = $true)][string[]]$Arms)
Set-Location (Split-Path $PSScriptRoot -Parent | Split-Path -Parent)
$log = "results/stage_7_model_comparison/model_runs.log"
$recipe = @{ ctrgcn = @("--epochs", "65", "--batch", "16"); stgcn = @("--epochs", "80", "--batch", "16") }
foreach ($arm in $Arms) {
  if ($arm -eq "original") {
    & .\.venv\Scripts\python.exe scripts/train_original_sgkf.py prepare 2>&1 | Out-File -Append -Encoding utf8 $log
  }
  foreach ($seed in 0, 1) {
    foreach ($fold in 0..4) {
      $tag = if ($arm -eq "original") { "orig" } else { $arm }
      $out = "workdir/research/s7_${tag}_s${seed}_f${fold}"
      $done = if ($arm -eq "original") { "$out/val_logits_last.npz" } else { "$out/metrics_val_last.json" }
      if (Test-Path $done) { "skip $out (done)" | Out-File -Append -Encoding utf8 $log; continue }
      "$(Get-Date -Format s) start $arm seed $seed fold $fold" | Out-File -Append -Encoding utf8 $log
      if ($arm -eq "original") {
        & .\.venv\Scripts\python.exe scripts/train_original_sgkf.py train --fold $fold --seed $seed `
          --device cuda:0 2>&1 | Select-String -Pattern "^(epoch=1 |epoch=70|DONE)" |
          ForEach-Object { $_.Line } | Out-File -Append -Encoding utf8 $log
      } else {
        $ep = $recipe[$arm][1]
        & .\.venv\Scripts\python.exe scripts/train_research.py --model $arm @($recipe[$arm]) `
          --manifest results/stage_6_sgkf_split/manifest_dev_v3.csv `
          --split results/stage_6_sgkf_split/split_dev_sgkf_v3_no_instagram.json `
          --skeletons-root data/processed/skeletons_v2_dev_v3 `
          --fold $fold --seed $seed --out $out --device cuda:0 2>&1 |
          Select-String -Pattern "^(VAL|epoch=$ep |device)" | ForEach-Object { $_.Line } |
          Out-File -Append -Encoding utf8 $log
      }
      "$(Get-Date -Format s) end $arm seed $seed fold $fold exit $LASTEXITCODE" | Out-File -Append -Encoding utf8 $log
    }
  }
}
"ALL DONE $($Arms -join ' ')" | Out-File -Append -Encoding utf8 $log
