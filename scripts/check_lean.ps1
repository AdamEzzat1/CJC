# Build the CJC Lean proofs and audit their axioms (DAPP Phase 1 step 7).
#
#   powershell -File scripts/check_lean.ps1
#
# Exit 0: build clean, no `sorry`, no theorem depends on Classical.choice or sorryAx,
#         and the tables in tests/refs match what Lean prints now.
# Exit 1: any of those fails.
# Needs elan (Lean toolchain leanprover/lean4:v4.36.0, pinned in proofs/lean/lean-toolchain).

$ErrorActionPreference = 'Stop'
$root = Split-Path -Parent $PSScriptRoot
$proj = Join-Path $root 'proofs/lean'
$lake = Join-Path $HOME '.elan/bin/lake.exe'  # on Linux and macOS: `lake` from the PATH
if (-not (Test-Path $lake)) { $lake = 'lake' }

Push-Location $proj
try {
    $build = & $lake build 2>&1 | Out-String
    Write-Output $build
    if ($LASTEXITCODE -ne 0) { Write-Output 'FAIL: lake build'; exit 1 }
    if ($build -match 'sorry') { Write-Output 'FAIL: a declaration uses sorry'; exit 1 }

    $audit = & $lake env lean AxiomAudit.lean 2>&1 | Out-String
    Write-Output $audit
    if ($LASTEXITCODE -ne 0) { Write-Output 'FAIL: axiom audit did not run'; exit 1 }
    if ($audit -match 'Classical\.choice|sorryAx') {
        Write-Output 'FAIL: a theorem depends on Classical.choice or sorryAx'; exit 1
    }

    $shapes = (& $lake env lean Shapes.lean 2>&1 | Out-String).Trim() -replace "`r", ''
    $golden = (Get-Content -Raw (Join-Path $root 'tests/refs/lean_tree_shapes.txt')).Trim() -replace "`r", ''
    if ($shapes -ne $golden) { Write-Output 'FAIL: tests/refs/lean_tree_shapes.txt is stale'; exit 1 }

    # The models of the libraries, run on their tables. `cjcl pkg verify` checks their proofs.
    foreach ($part in @(@('reduce/certs/tree', 'TreeShapes', 'lean_tree_shapes'), @('reduce/certs/exact_sum', 'ExactSumBits', 'lean_exact_sum'),
            @('blas/certs/bounds', 'BlasBits', 'lean_blas'))) {
        $model = Join-Path ([System.IO.Path]::GetTempPath()) "cjc_$($part[1])_$PID.lean"
        $text = [System.IO.File]::ReadAllText((Join-Path $root "lib/$($part[0]).lean")) + [System.IO.File]::ReadAllText((Join-Path $proj "$($part[1]).lean"))
        [System.IO.File]::WriteAllText($model, $text)
        try { $printed = (& $lake env lean $model 2>&1 | Out-String).Trim() -replace "`r", '' }
        finally { Remove-Item $model }
        $golden = (Get-Content -Raw (Join-Path $root "tests/refs/$($part[2]).txt")).Trim() -replace "`r", ''
        if ($printed -ne $golden) { Write-Output "FAIL: tests/refs/$($part[2]).txt is not what $($part[1]).lean prints"; exit 1 }
    }

    Write-Output 'OK: Lean proofs build, axioms allowed, tables current'
    exit 0
}
finally {
    Pop-Location
}
