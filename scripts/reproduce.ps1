param(
 [ValidatePattern('^[A-Za-z0-9_-]+$')][string]$RunName='reproduction',
 [ValidateRange(1,8)][int]$Workers=4,
 [switch]$Train,
 [switch]$Field
)
$ErrorActionPreference='Stop'
$keys=@('SPNODE_OUT','SPNODE_WORKERS','OMP_NUM_THREADS','MKL_NUM_THREADS','OPENBLAS_NUM_THREADS','NUMEXPR_NUM_THREADS')
$old=@{}
foreach ($key in $keys) {$old[$key]=[Environment]::GetEnvironmentVariable($key,'Process')}
Push-Location (Join-Path $PSScriptRoot '..')
try {
    $out=Join-Path 'runs' $RunName
    if (Test-Path -LiteralPath $out){throw "Choose an unused directory: $out"}
    New-Item -ItemType Directory -Path $out | Out-Null
    $env:SPNODE_OUT=Join-Path $out 'folds'
    foreach ($key in $keys[2..5]) {[Environment]::SetEnvironmentVariable($key,'1','Process')}
    function Invoke-ResearchModule([string]$Label,[string]$Module,[string[]]$Arguments=@()) {
        & .\.venv\Scripts\python.exe -B -X utf8 -u -m $Module @Arguments 2>&1 | Tee-Object -FilePath "$out/$Label.log"
        if ($LASTEXITCODE){throw "Failed $Module"}
    }
    $weights='th/TH.pt'
    if ($Train) {
        Invoke-ResearchModule 'dynamics' 'th.train' @("$out/dynamics")
        $weights="$out/dynamics/TH.pt"
        $env:SPNODE_WORKERS="$Workers"
        Invoke-ResearchModule 'LPTN' 'spnode.refit' @('LPTN')
        $env:SPNODE_WORKERS='2'
        Invoke-ResearchModule 'SINDy' 'spnode.refit' @('SINDy')
        Invoke-ResearchModule 'match' 'spnode.checktraining' @("$out/folds")
    }
    Invoke-ResearchModule 'calibration' 'spnode.calibrate' @("$out/model",'--weights',$weights)
    Invoke-ResearchModule 'engineering' 'spnode.verify'
    Invoke-ResearchModule 'comparison' 'spnode.compare' @("$out/comparison",'--workers',"$Workers")
    Invoke-ResearchModule 'tables' 'spnode.report' @("$out/comparison","$out/tables")
    if ($Field) {
        Invoke-ResearchModule 'field' 'spnode.field' @("$out/field")
        Invoke-ResearchModule 'bench' 'spnode.bench' @("$out/bench")
    }
} finally {
    foreach ($key in $keys){[Environment]::SetEnvironmentVariable($key,$old[$key],'Process')}
    Pop-Location
}
