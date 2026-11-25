# Stage 8: V-JEPA 2 ViT-L (frozen) + attentive probe on the RGB videos of the 328 A2 clips, same SGKF folds
# and seeds as Stage 6/7 (validation only, test 9c5a1976 closed).
#   1. features: scripts/vjepa2_features.py -> workdir/research/s8_vjepa2_feats (once; resumes)
#   2. probes:   scripts/train_vjepa2_probe.py, 5 folds x 2 seeds -> workdir/research/s8_vjepa2_s{seed}_f{fold}
# Log: results/stage_8_video/vjepa2_runs.log
Set-Location (Split-Path $PSScriptRoot -Parent | Split-Path -Parent)
$log = "results/stage_8_video/vjepa2_runs.log"
"$(Get-Date -Format s) start features" | Out-File -Append -Encoding utf8 $log
& .\.venv\Scripts\python.exe scripts/vjepa2_features.py --device cuda:0 2>&1 |
  Select-String -Pattern "^(\d+ clips|\[\d+/\d+\].*(/328\]|\[1/|0/)|DONE)|Error|Traceback" | ForEach-Object { $_.Line } |
  Out-File -Append -Encoding utf8 $log
"$(Get-Date -Format s) end features exit $LASTEXITCODE" | Out-File -Append -Encoding utf8 $log
if ($LASTEXITCODE -ne 0) { "STOP: feature extraction failed" | Out-File -Append -Encoding utf8 $log; exit 1 }
foreach ($seed in 0, 1) {
  foreach ($fold in 0..4) {
    $out = "workdir/research/s8_vjepa2_s${seed}_f${fold}"
    if (Test-Path "$out/val_logits_last.npz") { "skip $out (done)" | Out-File -Append -Encoding utf8 $log; continue }
    "$(Get-Date -Format s) start vjepa2 seed $seed fold $fold" | Out-File -Append -Encoding utf8 $log
    & .\.venv\Scripts\python.exe scripts/train_vjepa2_probe.py --fold $fold --seed $seed --device cuda:0 2>&1 |
      Select-String -Pattern "^(epoch=1 |epoch=20 |DONE)|Error|Traceback" | ForEach-Object { $_.Line } |
      Out-File -Append -Encoding utf8 $log
    "$(Get-Date -Format s) end vjepa2 seed $seed fold $fold exit $LASTEXITCODE" | Out-File -Append -Encoding utf8 $log
  }
}
"ALL DONE vjepa2" | Out-File -Append -Encoding utf8 $log
