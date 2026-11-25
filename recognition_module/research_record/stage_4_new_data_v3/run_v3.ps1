# A2 + new data v3 (82 extra-train clips: 37 YouTube v2 + 45 Instagram); validation only, test closed.
# Same as A2 (s4v2_new) except --extra-train / --extra-skeletons-root. 5 folds x 2 seeds, 35 epochs, GPU.
# Log: results/stage_4_new_data_v3/v3_runs.log
Set-Location (Split-Path $PSScriptRoot -Parent | Split-Path -Parent)
$log = "results/stage_4_new_data_v3/v3_runs.log"
foreach ($seed in 0, 1) {
  foreach ($fold in 0..4) {
    $out = "workdir/research/s4v3_new_s${seed}_f${fold}"
    if (Test-Path "$out/metrics_val_last.json") { "skip $out (done)" | Out-File -Append -Encoding utf8 $log; continue }
    "$(Get-Date -Format s) start seed $seed fold $fold" | Out-File -Append -Encoding utf8 $log
    & .\.venv\Scripts\python.exe scripts/train_research.py `
      --manifest results/stage_1b_class_subset/split/manifest.csv `
      --split results/stage_1b_class_subset/split/split.json `
      --fold $fold --seed $seed --out $out `
      --extra-train results/stage_4_new_data_v3/extra_train_manifest_v3.csv `
      --extra-skeletons-root data/processed/skeletons_v2_new_v3_train `
      --epochs 35 --device cuda:0 2>&1 |
      Select-String -Pattern "^(VAL|epoch=35|device|extra-train)" | ForEach-Object { $_.Line } |
      Out-File -Append -Encoding utf8 $log
    "$(Get-Date -Format s) end seed $seed fold $fold exit $LASTEXITCODE" | Out-File -Append -Encoding utf8 $log
  }
}
"ALL DONE" | Out-File -Append -Encoding utf8 $log
