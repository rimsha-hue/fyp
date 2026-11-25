# Stage 6: A2 vs A3 on the new subject-wise, class-stratified folds (validation only; test closed).
# A2 = split_dev_sgkf_v3_no_instagram.json (Instagram clips out of train and val), A3 = split_dev_sgkf_v3.json.
# Same config as before (35 epochs, no augmentation flags, no --extra-train). 5 folds x 2 seeds x 2 arms, GPU.
# Log: results/stage_6_sgkf_split/sgkf_runs.log
Set-Location (Split-Path $PSScriptRoot -Parent | Split-Path -Parent)
$log = "results/stage_6_sgkf_split/sgkf_runs.log"
$arms = [ordered]@{ a2 = "split_dev_sgkf_v3_no_instagram.json"; a3 = "split_dev_sgkf_v3.json" }
foreach ($arm in $arms.Keys) {
  foreach ($seed in 0, 1) {
    foreach ($fold in 0..4) {
      $out = "workdir/research/s6_sgkf_${arm}_s${seed}_f${fold}"
      if (Test-Path "$out/metrics_val_last.json") { "skip $out (done)" | Out-File -Append -Encoding utf8 $log; continue }
      "$(Get-Date -Format s) start $arm seed $seed fold $fold" | Out-File -Append -Encoding utf8 $log
      & .\.venv\Scripts\python.exe scripts/train_research.py `
        --manifest results/stage_6_sgkf_split/manifest_dev_v3.csv `
        --split "results/stage_6_sgkf_split/$($arms[$arm])" `
        --skeletons-root data/processed/skeletons_v2_dev_v3 `
        --fold $fold --seed $seed --out $out --epochs 35 --device cuda:0 2>&1 |
        Select-String -Pattern "^(VAL|epoch=35|device)" | ForEach-Object { $_.Line } |
        Out-File -Append -Encoding utf8 $log
      "$(Get-Date -Format s) end $arm seed $seed fold $fold exit $LASTEXITCODE" | Out-File -Append -Encoding utf8 $log
    }
  }
}
"ALL DONE" | Out-File -Append -Encoding utf8 $log
