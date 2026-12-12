param(
 [string]$From = '',
 [int]$Workers = 0
)

$Root = Split-Path -Parent $MyInvocation.MyCommand.Path
$order = @('hashes','tasks','main','hash_thresholds','support_baselines','ablation','calibration_size','capacity','edit_detection','statistics','residuals','phash_build','phash','sscd_download','sscd_embeddings','sscd_build','sscd','disc21_prepare','disc21','review_analysis','operating_points','collections','matched_growth','coverage')
if ($From) { $i = [Array]::IndexOf($order, $From); if ($i -lt 0) { throw "Unknown step: $From" }; $order = $order[$i..($order.Count-1)] }
foreach ($s in $order) {
  & (Join-Path $Root 'run_step.ps1') -Step $s -Workers $Workers
  if ($LASTEXITCODE -ne 0) { Write-Host "Step failed: $s" -ForegroundColor Red; exit $LASTEXITCODE }
}


& (Join-Path $Root "run_analysis.ps1")
if ($LASTEXITCODE -ne 0) { exit $LASTEXITCODE }
