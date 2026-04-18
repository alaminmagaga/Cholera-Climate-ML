$ErrorActionPreference = "Stop"

$projectRoot = Split-Path -Parent (Split-Path -Parent $PSScriptRoot)
$targetDir = Join-Path $projectRoot "data\ncdc\cholera_sitreps"
$manifestPath = Join-Path $targetDir "manifest.csv"
$failurePath = Join-Path $targetDir "failed_downloads.csv"
$pageUrl = "https://ncdc.gov.ng/diseases/sitreps/?cat=7&name=An+update+of+Cholera+outbreak+in+Nigeria"
$baseUrl = "https://ncdc.gov.ng"

New-Item -ItemType Directory -Force -Path $targetDir | Out-Null

$html = curl.exe -L $pageUrl
$pattern = '<a class=''black-text'' href="(?<href>/themes/common/files/sitreps/[^"]+\.pdf)" download="(?<download>[^"]+)"'
$matches = [regex]::Matches($html, $pattern)

$successRows = New-Object System.Collections.Generic.List[object]
$failureRows = New-Object System.Collections.Generic.List[object]
$seen = New-Object System.Collections.Generic.HashSet[string]

foreach ($match in $matches) {
    $relativeHref = $match.Groups['href'].Value
    $downloadName = $match.Groups['download'].Value

    if (-not $relativeHref -or -not $downloadName) {
        continue
    }

    $fileName = ($downloadName -replace '[\\/:*?"<>|]', '_')
    $filePath = Join-Path $targetDir $fileName
    $url = "$baseUrl$relativeHref"

    if (-not $seen.Add($url)) {
        continue
    }

    $downloadSucceeded = $false
    $failureMessage = ""

    if (Test-Path $filePath) {
        if ((Get-Item $filePath).Length -gt 0) {
            Write-Host "Skipping existing $fileName"
            $downloadSucceeded = $true
        } else {
            Remove-Item -Path $filePath -Force -ErrorAction SilentlyContinue
        }
    }

    if (-not $downloadSucceeded) {
        for ($attempt = 1; $attempt -le 3 -and -not $downloadSucceeded; $attempt++) {
            Write-Host "Downloading $fileName (attempt $attempt/3)"
            $stderrPath = [System.IO.Path]::GetTempFileName()
            $process = Start-Process -FilePath 'curl.exe' -ArgumentList @('-L', '--fail', '--silent', '--show-error', $url, '--output', $filePath) -Wait -PassThru -NoNewWindow -RedirectStandardError $stderrPath
            $stderrText = Get-Content -Path $stderrPath -Raw -ErrorAction SilentlyContinue
            Remove-Item -Path $stderrPath -Force -ErrorAction SilentlyContinue

            if ($process.ExitCode -eq 0 -and (Test-Path $filePath) -and ((Get-Item $filePath).Length -gt 0)) {
                $downloadSucceeded = $true
            } else {
                $failureMessage = $stderrText.Trim()
                Remove-Item -Path $filePath -Force -ErrorAction SilentlyContinue
                if ($attempt -lt 3) {
                    Start-Sleep -Seconds 2
                }
            }
        }
    }

    if ($downloadSucceeded) {
        $successRows.Add([pscustomobject]@{
            file_name = $fileName
            source_url = $url
        }) | Out-Null
    } else {
        Write-Warning "Failed to download $fileName"
        $failureRows.Add([pscustomobject]@{
            file_name = $fileName
            source_url = $url
            error = $failureMessage
        }) | Out-Null
    }
}

$successRows | Sort-Object file_name | Export-Csv -Path $manifestPath -NoTypeInformation -Encoding UTF8
$failureRows | Sort-Object file_name | Export-Csv -Path $failurePath -NoTypeInformation -Encoding UTF8
Write-Host "Saved $($successRows.Count) cholera sitreps to $targetDir"
Write-Host "Logged $($failureRows.Count) failed downloads to $failurePath"
