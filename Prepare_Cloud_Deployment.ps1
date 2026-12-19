param(
    [string]$ProjectRoot = "D:\NLP final project\NLP_Final_Project_V2",
    [string]$RepoRoot = "D:\NLP final project\Dialect_AI_GitHub"
)
$ErrorActionPreference = "Stop"
Set-Location -LiteralPath $RepoRoot
if ((git branch --show-current) -ne "cloud-demo") {
    throw "Switch to the cloud-demo branch before running."
}
if (-not (Test-Path "$RepoRoot\cloud_app.py")) { throw "Extract the patch into the GitHub folder first." }
$required = @(
    "outputs/seq2seq/final/config.json",
    "outputs/seq2seq/final/multilingual_bpe.model",
    "outputs/seq2seq/final/final_seq2seq.pt",
    "outputs/transformer_scratch/final/config.json",
    "outputs/transformer_scratch/final/spm_dialogue.model",
    "outputs/transformer_scratch/final/final_transformer.pt"
)
foreach ($path in $required) {
    if (-not (Test-Path (Join-Path $ProjectRoot $path) -PathType Leaf)) {
        throw "Missing original artifact: $path"
    }
}
# Copy only non-weight configuration for the structured research assistant.
foreach ($path in ($required | Where-Object { $_ -like "*.json" })) {
    $destination = Join-Path $RepoRoot $path
    New-Item -ItemType Directory -Path (Split-Path $destination) -Force | Out-Null
    Copy-Item -LiteralPath (Join-Path $ProjectRoot $path) -Destination $destination -Force
}
# Copy only aggregate metrics that the cloud dashboards read.
$metrics = @(
    "unified_metrics_v2.csv",
    "unified_metrics_all_versions.csv",
    "models_vs_baselines.csv",
    "country_level_metrics.csv",
    "dialect_level_metrics.csv",
    "domain_level_metrics.csv",
    "qualitative_evaluation/contextual_quality_summary.csv",
    "statistics/paired_cluster_bootstrap_results.csv",
    "computational_cost/cpu_gpu_performance_comparison.csv",
    "computational_cost/batch_benchmark_summary.csv",
    "computational_cost/parameter_comparison.csv",
    "computational_cost/benchmark_manifest.json",
    "error_analysis/error_summary.csv"
)
foreach ($path in $metrics) {
    $source = Join-Path $ProjectRoot "outputs/unified_evaluation/$path"
    $destination = Join-Path $RepoRoot "outputs/unified_evaluation/$path"
    if (Test-Path -LiteralPath $source -PathType Leaf) {
        New-Item -ItemType Directory -Path (Split-Path $destination) -Force | Out-Null
        Copy-Item -LiteralPath $source -Destination $destination -Force
    } else {
        Write-Warning "Missing evaluation artifact: $path"
    }
}
$figureSource = Join-Path $ProjectRoot "outputs/unified_evaluation/final_figures"
$figureDest = Join-Path $RepoRoot "outputs/unified_evaluation/final_figures"
if (Test-Path -LiteralPath $figureSource) {
    New-Item -ItemType Directory -Path $figureDest -Force | Out-Null
    Get-ChildItem -LiteralPath $figureSource -File -Filter "*.png" | Copy-Item -Destination $figureDest -Force
}
# Prepare a separate release asset, never inside the repository.
$staging = Join-Path $env:TEMP ("dialect-cloud-" + [guid]::NewGuid().ToString())
$zip = Join-Path (Split-Path $RepoRoot) "dialect-ai-dialogue.zip"
if (Test-Path -LiteralPath $zip) { throw "Release archive already exists: $zip. Move it to a backup folder before regenerating." }
New-Item -ItemType Directory -Path $staging | Out-Null
try {
    foreach ($path in $required) {
        $destination = Join-Path $staging $path
        New-Item -ItemType Directory -Path (Split-Path $destination) -Force | Out-Null
        Copy-Item -LiteralPath (Join-Path $ProjectRoot $path) -Destination $destination
    }
    Compress-Archive -Path "$staging\outputs" -DestinationPath $zip -CompressionLevel Fastest
} finally {
    Remove-Item -LiteralPath $staging -Recurse -Force
}
$hash = (Get-FileHash -LiteralPath $zip -Algorithm SHA256).Hash.ToLower()
@{
    url = "https://github.com/jayda05/Dialect-AI/releases/download/cloud-dialogue-v1/dialect-ai-dialogue.zip"
    sha256 = $hash
} | ConvertTo-Json | Set-Content -LiteralPath "$RepoRoot\cloud_artifacts.json" -Encoding ASCII
Write-Host "CLOUD PREPARATION COMPLETE"
Write-Host "Release ZIP: $zip"
Write-Host "Size MiB: $([Math]::Round((Get-Item -LiteralPath $zip).Length / 1MB, 2))"
Write-Host "SHA256: $hash"
Write-Host "No commits or publication were made."
git status --short
