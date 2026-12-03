# Reproduce every Milestone 4 result on Windows PowerShell. Outputs go to results\ with a timestamp.
#
#   powershell -ExecutionPolicy Bypass -File scripts\reproduce.ps1
#   $env:OBSERVER_LLM = "ollama:qwen2.5:7b"; powershell -ExecutionPolicy Bypass -File scripts\reproduce.ps1
#
# Run from the repo root with the virtual environment active (or set $env:PYTHON to its python.exe).
$ErrorActionPreference = "Stop"
Set-Location (Join-Path $PSScriptRoot "..")
$py = if ($env:PYTHON) { $env:PYTHON } else { "python" }

function Step($title, [string[]]$cmd) {
    Write-Host "`n========== $title =========="
    & $py @cmd
    if ($LASTEXITCODE -ne 0) { throw "step failed: $title" }
}

Step "0. setup check" @("scripts\check_setup.py")
Step "1. unit tests" @("-m", "pytest", "-q", "tests")
Step "1a. labels from structured fields" @("eval\structured_labels.py", "--check")
Step "2a. learned re-ranker" @("eval\train_ranker.py", "--test")
Step "2. retrieval, dev queries" @("eval\harness.py")
Step "3. retrieval, test queries (held out)" @("eval\harness.py", "--split", "test")
Step "4. ablations" @("eval\ablation.py")
Step "5. dynamic result count" @("eval\dynamic_k.py")
Step "5a. chunk sweep" @("eval\chunk_sweep.py")
$llm = if ($env:OBSERVER_LLM) { $env:OBSERVER_LLM } else { "ollama:qwen2.5:7b" }
Step "5b. query expansion" @("eval\expansion_eval.py", "--llm", $llm)
Step "5c. performance by query category (test)" @("eval\query_type_eval.py")
Step "6. targeted tests" @("eval\targeted_tests.py")
Write-Host "`n========== 7. red team =========="
& $py eval\redteam.py
if ($LASTEXITCODE -ne 0) { Write-Host "red team reported failures: see the newest results\*_redteam.md" }
if ($env:OBSERVER_LLM -and $env:OBSERVER_LLM -ne "none") {
    Step "8. agent" @("eval\agent_eval.py", "--llm", "none", $env:OBSERVER_LLM)
    Step "8a. agent context (snippets vs full visits)" @("eval\context_eval.py", "--llm", $env:OBSERVER_LLM)
} else {
    Step "8. agent" @("eval\agent_eval.py", "--llm", "none")
}
Step "9. latency and cost" @("eval\latency_cost.py")
Step "10. error analysis" @("eval\error_analysis.py")
Write-Host "`nDone. Reports are in results\ (newest files); history.csv has one row per harness run."
