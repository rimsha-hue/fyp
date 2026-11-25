# Stage 6 visibility-aware input on A2 and A3 (SGKF folds, original skeletons); validation only, test closed.
#   one change = (a) --vis-threshold 0.5 (train + val; lower-body joints only, DataConfig.vis_scope
#   default "lower": hips/knees/ankles/heels/feet + mid_hip; upper body never hidden) and
#   (b) --lower-drop-p 0.3 (training only,
#   upper-body classes: curl, pushdown, lateral raise, chest fly, dips, pull-up)
#   a2vis : A2 split (no Instagram)   a3vis : A3 split (all 373 dev clips)
# Usage: run_vis.ps1 a2vis a3vis   -> runs workdir/research/s6_<arm>_s{seed}_f{fold}
# Log: results/stage_6_sgkf_split/vis/vis_runs.log
param([Parameter(ValueFromRemainingArguments = $true)][string[]]$Arms)
Set-Location (Split-Path $PSScriptRoot -Parent | Split-Path -Parent | Split-Path -Parent)
$log = "results/stage_6_sgkf_split/vis/vis_runs.log"
$splits = @{ a2vis = "results/stage_6_sgkf_split/split_dev_sgkf_v3_no_instagram.json";
             a3vis = "results/stage_6_sgkf_split/split_dev_sgkf_v3.json" }
foreach ($arm in $Arms) {
  foreach ($seed in 0, 1) {
    foreach ($fold in 0..4) {
      $out = "workdir/research/s6_${arm}_s${seed}_f${fold}"
      if (Test-Path "$out/metrics_val_last.json") { "skip $out (done)" | Out-File -Append -Encoding utf8 $log; continue }
      "$(Get-Date -Format s) start $arm seed $seed fold $fold" | Out-File -Append -Encoding utf8 $log
      & .\.venv\Scripts\python.exe scripts/train_research.py `
        --manifest results/stage_6_sgkf_split/manifest_dev_v3.csv `
        --split $splits[$arm] `
        --skeletons-root data/processed/skeletons_v2_dev_v3 `
        --fold $fold --seed $seed --out $out --epochs 35 --device cuda:0 `
        --vis-threshold 0.5 --lower-drop-p 0.3 2>&1 |
        Select-String -Pattern "^(VAL|epoch=35|device)" | ForEach-Object { $_.Line } |
        Out-File -Append -Encoding utf8 $log
      "$(Get-Date -Format s) end $arm seed $seed fold $fold exit $LASTEXITCODE" | Out-File -Append -Encoding utf8 $log
    }
  }
}
"ALL DONE $($Arms -join ' ')" | Out-File -Append -Encoding utf8 $log
