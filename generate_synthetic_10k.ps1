param(
    [ValidateRange(1,10)]
    [int]$EndBatch = 1
)

$ErrorActionPreference = "Stop"

# ==================================================
# COMAC V4 Synthetic Dataset Generator
# 10 batches x 1000 images = 10000 images
# ==================================================

$project = "D:\COMAC"

# Locate generation scripts
$genDir = Join-Path $project "scripts\generation"

if (-not (Test-Path (Join-Path $genDir "inject_dents_v4_irregular.py"))) {
    $genDir = $project
}

$injector = Join-Path $genDir "inject_dents_v4_irregular.py"
$template = Join-Path $genDir "generate_aircraft_templates_v4.py"
$base = Join-Path $genDir "inject_dents_v4.py"

foreach ($file in @($injector, $template, $base)) {
    if (-not (Test-Path $file)) {
        throw "Missing required file: $file"
    }
}

# Locate Blender
$blender = Get-Process blender -ErrorAction SilentlyContinue |
    Where-Object { $_.Path } |
    Select-Object -First 1 -ExpandProperty Path

if (-not $blender) {
    $cmd = Get-Command blender -ErrorAction SilentlyContinue
    if ($cmd) {
        $blender = $cmd.Source
    }
}

if (-not $blender) {
    $blender = "C:\Program Files\Blender Foundation\Blender 5.2\blender.exe"
}

if (-not (Test-Path $blender)) {
    throw "Blender not found. Set the Blender executable path in this script."
}

# Output directories
$root = Join-Path $project "synthetic_corpus_v1w"
$logs = Join-Path $root "logs"

New-Item -ItemType Directory -Force -Path $root | Out-Null
New-Item -ItemType Directory -Force -Path $logs | Out-Null

# Generation configuration
$perCombo = 14
$normalPerType = 16
$size = 640
$grid = 401
$samples = 32

$expectedPerBatch = 1000

Write-Host "========================================"
Write-Host " COMAC Synthetic Dataset V4"
Write-Host " Model: irregular"
Write-Host " Templates: Type1-Type10"
Write-Host " Images per batch: 1000"
Write-Host " Batches to check/generate: 1-$EndBatch"
Write-Host "========================================"

for ($batch = 1; $batch -le $EndBatch; $batch++) {

    $batchName = "batch_{0:D2}" -f $batch
    $outdir = Join-Path $root $batchName
    $logPath = Join-Path $logs "$batchName.log"

    # Different seed for each batch
    $seed = 20261201 + ($batch - 1) * 100003

    $imgDir = Join-Path $outdir "images\train"
    $labelDir = Join-Path $outdir "labels\train"
    $metaDir = Join-Path $outdir "metadata\train"
    $maskDir = Join-Path $outdir "masks\train"

    Write-Host ""
    Write-Host "========================================"
    Write-Host "Starting $batchName"
    Write-Host "Seed: $seed"
    Write-Host "Output: $outdir"
    Write-Host "========================================"

    $arguments = @(
        "--background",
        "--python", $injector,
        "--",
        "--template-script", $template,
        "--outdir", $outdir,
        "--split", "train",
        "--per-combo", "$perCombo",
        "--normal-per-type", "$normalPerType",
        "--size", "$size",
        "--grid", "$grid",
        "--samples", "$samples",
        "--device", "gpu",
        "--exposure", "-0.70",
        "--light-scale", "1.0",
        "--seed", "$seed",
        "--save-masks",
        "--resume"
    )

    # Run Blender and save log
    $oldPreference = $ErrorActionPreference
    $ErrorActionPreference = "Continue"

    try {
        & $blender @arguments 2>&1 |
            Tee-Object -FilePath $logPath

        $exitCode = $LASTEXITCODE
    }
    finally {
        $ErrorActionPreference = $oldPreference
    }

    if ($exitCode -ne 0) {
        throw "Blender failed in $batchName. Check $logPath"
    }

    # Check generated sample counts
    $images = @(
        Get-ChildItem $imgDir -Filter "*.png" -File
    )

    $labels = @(
        Get-ChildItem $labelDir -Filter "*.txt" -File
    )

    $metadata = @(
        Get-ChildItem $metaDir -Filter "*.json" -File
    )

    $masks = @(
        Get-ChildItem $maskDir -Filter "*.png" -File
    )

    $imgCount = $images.Count
    $labelCount = $labels.Count
    $metaCount = $metadata.Count
    $maskCount = $masks.Count

    Write-Host ""
    Write-Host "Batch QC: $batchName"
    Write-Host "Images:   $imgCount"
    Write-Host "Labels:   $labelCount"
    Write-Host "Metadata: $metaCount"
    Write-Host "Masks:    $maskCount"

    if (
        $imgCount -ne $expectedPerBatch -or
        $labelCount -ne $expectedPerBatch -or
        $metaCount -ne $expectedPerBatch -or
        $maskCount -lt $expectedPerBatch
    ) {
        throw "Incomplete batch: $batchName"
    }

    # Verify corresponding files by filename
    foreach ($image in $images) {
        $stem = $image.BaseName

        if (
            -not (Test-Path (Join-Path $labelDir "$stem.txt")) -or
            -not (Test-Path (Join-Path $metaDir "$stem.json")) -or
            -not (Test-Path (Join-Path $maskDir "$stem.png"))
        ) {
            throw "Missing corresponding annotation: $stem"
        }
    }

    Write-Host "[PASS] $batchName completed"
}

# Final statistics
$total = 0

for ($batch = 1; $batch -le 10; $batch++) {
    $batchName = "batch_{0:D2}" -f $batch
    $folder = Join-Path $root "$batchName\images\train"

    if (Test-Path $folder) {
        $count = @(
            Get-ChildItem $folder -Filter "*.png" -File
        ).Count

        $total += $count
        Write-Host "$batchName : $count images"
    }
}

Write-Host ""
Write-Host "========================================"
Write-Host "Total generated images: $total / 10000"
Write-Host "Output: $root"
Write-Host "========================================"
