# StrokeSense: run the final-run pipeline in order.
#
#   (from the StrokeSense folder)
#   powershell -ExecutionPolicy Bypass -File .\run_all.ps1          # smoke: every step, 1 seed, 2 epochs (~10 min)
#   powershell -ExecutionPolicy Bypass -File .\run_all.ps1 -Full    # the real run (GPU, ~30 min)
#
# Smoke mode writes only under results\smoke*, models\smoke* and LOCK_smoke.json, so the shipped results stay as they are.
# -Full reproduces the submitted results from scratch. Its steps are single-pass by design and refuse to overwrite
# existing outputs, so run it in a copy with LOCK.json, models\ and every folder in results\ EXCEPT results\v1_v2 removed
# (results\v1_v2 is the earlier record that steps 3a and 3c compare against; data\contact_clean.csv also stays:
# it comes from hand marking on the court video, which is not shipped).
param([switch]$Full)
$ErrorActionPreference = "Stop"

Set-Location $PSScriptRoot   # always run from the StrokeSense folder, wherever the script is called from

function Step([string]$label, [string[]]$cmd) {
    Write-Host "`n=== $label ===" -ForegroundColor Cyan
    Write-Host ("python " + ($cmd -join " "))
    & python @cmd
    if ($LASTEXITCODE -ne 0) { throw "step failed: $label (exit $LASTEXITCODE)" }
}

$s = @()
if (-not $Full) { $s = @("--smoke") }

Step "tests" @("-m", "pytest", "-q", "tests")
Step "1a input ablations" (@("scripts\lab_runs.py", "ablation") + $s)
Step "1a decision" (@("scripts\lab_decide.py", "ablation") + $s)
Step "1b learning curve" (@("scripts\lab_runs.py", "learning_curve") + $s)
Step "1b decision" (@("scripts\lab_decide.py", "learning_curve") + $s)
Step "1d heatmap trust (IG)" (@("scripts\lab_ig_sanity.py") + $s)
Step "1e-f style variance + calibration" (@("scripts\lab_calib_style.py") + $s)
Step "2 lock" (@("scripts\lock_stage2.py") + $s)
Step "2 final models" (@("scripts\train_final.py") + $s)
Step "3a-b court test + stress test" (@("scripts\court_final.py") + $s)
if ($Full) {
    Step "3c coaching measures + expert comparison" @("scripts\coach_final.py")
}
Step "addendum: trusted heatmap (occlusion)" (@("scripts\a1_occlusion.py") + $s)
Step "addendum: cross-player fine-tune" (@("scripts\a2_finetune.py") + $s)
Step "addendum: few-shot curve" (@("scripts\a3_fewshot.py") + $s)
if ($Full) {
    Step "baseline comparison (random forest)" @("scripts\baseline_rf_court.py")
    Step "build notebook" @("scripts\build_notebook_final.py")
    Step "execute notebook" @("-m", "jupyter", "nbconvert", "--to", "notebook", "--execute", "--inplace", "notebook\StrokeSense_final_run.ipynb")
}
Write-Host "`nAll steps finished." -ForegroundColor Green
