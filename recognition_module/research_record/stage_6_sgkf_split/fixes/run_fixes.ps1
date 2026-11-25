# Stage 6 fixes on A3 (SGKF folds, all dev clips incl. v3), one change each; validation only, test closed.
#   qgate : --quality-gate                     (fix 1)
#   cap40 : --cap-person-windows 40            (fix 2)
#   wce   : --imbalance weighted_ce_inv        (fix 3)
# Usage: run_fixes.ps1 qgate wce   -> runs workdir/research/s6_fix_<arm>_s{seed}_f{fold}
# Log: results/stage_6_sgkf_split/fixes/fix_runs.log
param([Parameter(ValueFromRemainingArguments = $true)][string[]]$Arms)
Set-Location (Split-Path $PSScriptRoot -Parent | Split-Path -Parent | Split-Path -Parent)
$log = "results/stage_6_sgkf_split/fixes/fix_runs.log"
$flags = @{ qgate = @("--quality-gate"); cap40 = @("--cap-person-windows", "40");
            wce = @("--imbalance", "weighted_ce_inv") }
foreach ($arm in $Arms) {
  foreach ($seed in 0, 1) {
    foreach ($fold in 0..4) {
      $out = "workdir/research/s6_fix_${arm}_s${seed}_f${fold}"
      if (Test-Path "$out/metrics_val_last.json") { "skip $out (done)" | Out-File -Append -Encoding utf8 $log; continue }
      "$(Get-Date -Format s) start $arm seed $seed fold $fold" | Out-File -Append -Encoding utf8 $log
      $f = $flags[$arm]
      & .\.venv\Scripts\python.exe scripts/train_research.py `
        --manifest results/stage_6_sgkf_split/manifest_dev_v3.csv `
        --split results/stage_6_sgkf_split/split_dev_sgkf_v3.json `
        --skeletons-root data/processed/skeletons_v2_dev_v3 `
        --fold $fold --seed $seed --out $out --epochs 35 --device cuda:0 @f 2>&1 |
        Select-String -Pattern "^(VAL|epoch=35|device|cap|imbalance)" | ForEach-Object { $_.Line } |
        Out-File -Append -Encoding utf8 $log
      "$(Get-Date -Format s) end $arm seed $seed fold $fold exit $LASTEXITCODE" | Out-File -Append -Encoding utf8 $log
    }
  }
}
"ALL DONE $($Arms -join ' ')" | Out-File -Append -Encoding utf8 $log
