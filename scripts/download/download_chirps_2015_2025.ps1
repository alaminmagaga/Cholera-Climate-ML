$ErrorActionPreference = "Stop"

$projectRoot = Split-Path -Parent (Split-Path -Parent $PSScriptRoot)
$targetDir = Join-Path $projectRoot "data\climate\chirps"
$baseUrl = "https://data.chc.ucsb.edu/products/CHIRPS-2.0/global_monthly/tifs"

New-Item -ItemType Directory -Force -Path $targetDir | Out-Null

for ($year = 2015; $year -le 2025; $year++) {
    for ($month = 1; $month -le 12; $month++) {
        $monthText = "{0:D2}" -f $month
        $fileName = "chirps-v2.0.$year.$monthText.tif.gz"
        $destination = Join-Path $targetDir $fileName
        $tempDestination = "$destination.download"

        if (Test-Path $destination) {
            Write-Host "Skipping existing $fileName"
            continue
        }

        if (Test-Path $tempDestination) {
            Remove-Item -Path $tempDestination -Force
        }

        $url = "$baseUrl/$fileName"
        $attempt = 1
        $downloaded = $false

        while (-not $downloaded -and $attempt -le 3) {
            try {
                Write-Host "Downloading $fileName (attempt $attempt/3)"
                Invoke-WebRequest -Uri $url -OutFile $tempDestination -TimeoutSec 900
                Move-Item -Path $tempDestination -Destination $destination -Force
                $downloaded = $true
            }
            catch {
                if (Test-Path $tempDestination) {
                    Remove-Item -Path $tempDestination -Force
                }
                if ($attempt -eq 3) {
                    throw
                }
                Start-Sleep -Seconds 3
                $attempt++
            }
        }
    }
}
