param(
    [ValidateRange(1, 65535)]
    [int]$Port = 8010,
    [switch]$SkipImport,
    [switch]$Docker
)

$ErrorActionPreference = 'Stop'
$repoDirectory = Split-Path -Parent $PSScriptRoot

function Get-ScienceSetting([string]$Name, [string]$Default = '') {
    $processValue = [Environment]::GetEnvironmentVariable($Name, 'Process')
    if ($processValue) { return $processValue }
    foreach ($file in @('.env.science', '.env')) {
        $path = Join-Path $repoDirectory $file
        if (-not (Test-Path -LiteralPath $path)) { continue }
        $value = $null
        foreach ($line in [System.IO.File]::ReadAllLines($path, [System.Text.Encoding]::UTF8)) {
            if ($line -match ('^\s*(?:export\s+)?' + [regex]::Escape($Name) + '\s*=\s*(.*)$')) {
                $value = $Matches[1].Trim()
            }
        }
        if ($null -ne $value) {
            if ($value.Length -ge 2 -and (($value.StartsWith("'") -and $value.EndsWith("'")) -or ($value.StartsWith('"') -and $value.EndsWith('"')))) {
                $value = $value.Substring(1, $value.Length - 2)
            }
            else { $value = ($value -replace '\s+#.*$', '').Trim() }
            if ($value) { return $value }
        }
    }
    return $Default
}

if ($Docker) {
    if (-not $PSBoundParameters.ContainsKey('Port')) { $Port = 8011 }
    if (-not (Get-Command docker -ErrorAction SilentlyContinue)) {
        throw 'Docker was not found. Install and start Docker Desktop before using -Docker.'
    }
    & docker info --format '{{.ServerVersion}}' 2>&1 | Out-Null
    if ($LASTEXITCODE -ne 0) { throw 'Docker is not ready. Start Docker Desktop and try again.' }

    function New-ScienceDockerSecret {
        $bytes = New-Object byte[] 32
        $random = [System.Security.Cryptography.RandomNumberGenerator]::Create()
        try { $random.GetBytes($bytes) } finally { $random.Dispose() }
        return [Convert]::ToBase64String($bytes).TrimEnd('=').Replace('+', '-').Replace('/', '_')
    }

    $dockerEnvFile = Join-Path $repoDirectory '.env.science.docker'
    if (-not (Test-Path -LiteralPath $dockerEnvFile)) {
        $lines = @(
            'SCIENCE_DOCKER_MYSQL_ROOT_PASSWORD=' + (New-ScienceDockerSecret)
            'SCIENCE_DOCKER_MYSQL_PASSWORD=' + (New-ScienceDockerSecret)
        )
        [System.IO.File]::WriteAllLines($dockerEnvFile, [string[]]$lines, [System.Text.Encoding]::ASCII)
    }
    $composeFile = Join-Path $PSScriptRoot 'docker-compose.yml'
    $composeArgs = @('compose', '--env-file', $dockerEnvFile, '-f', $composeFile)
    $backend = Get-ScienceSetting 'SCIENCE_EMBEDDING_BACKEND' 'tfidf'
    $previousModelPath = [Environment]::GetEnvironmentVariable('SCIENCE_DOCKER_BGE_MODEL_PATH', 'Process')
    $modelDirectory = $null
    if ($backend -eq 'bge-m3') {
        $modelDirectory = Get-ScienceSetting 'SCIENCE_BGE_MODEL_PATH' (Get-ScienceSetting 'BGE_M3_PATH')
        if (-not $modelDirectory) { throw 'Set SCIENCE_BGE_MODEL_PATH to your local BGE-M3 model directory.' }
        if (-not [System.IO.Path]::IsPathRooted($modelDirectory)) { $modelDirectory = Join-Path $repoDirectory $modelDirectory }
        if (-not (Test-Path -LiteralPath (Join-Path $modelDirectory 'config.json'))) {
            throw 'BGE-M3 config.json was not found in SCIENCE_BGE_MODEL_PATH.'
        }
        $weights = @(Get-ChildItem -LiteralPath $modelDirectory -File | Where-Object { $_.Name -like '*.safetensors' -or $_.Name -like 'pytorch_model*.bin' })
        if ($weights.Count -eq 0) { throw 'BGE-M3 weights were not found in SCIENCE_BGE_MODEL_PATH.' }
        $modelDirectory = (Resolve-Path -LiteralPath $modelDirectory).Path.Replace('\', '/')
        $composeArgs += @('-f', (Join-Path $PSScriptRoot 'docker-compose.bge.yml'))
    }
    elseif ($backend -ne 'tfidf') { throw 'SCIENCE_EMBEDDING_BACKEND must be tfidf or bge-m3.' }
    $previousPort = [Environment]::GetEnvironmentVariable('SCIENCE_DOCKER_WEB_PORT', 'Process')
    $previousSkipImport = [Environment]::GetEnvironmentVariable('SCIENCE_DOCKER_SKIP_IMPORT', 'Process')
    $previousMarsMmDir = [Environment]::GetEnvironmentVariable('SCIENCE_DOCKER_MARS_MM_DIR', 'Process')
    $marsMmDir = Get-ScienceSetting 'SCIENCE_MARS_MM_DIR' ''
    if ($marsMmDir -and (Test-Path -LiteralPath $marsMmDir)) {
        $dockerMarsDir = (Resolve-Path -LiteralPath $marsMmDir).Path.Replace('\', '/')
    }
    else {
        $fallbackMarsDir = Join-Path $repoDirectory 'output\science_agent\docker\mars_mm'
        New-Item -ItemType Directory -Path $fallbackMarsDir -Force | Out-Null
        $dockerMarsDir = (Resolve-Path -LiteralPath $fallbackMarsDir).Path.Replace('\', '/')
    }
    try {
        $env:SCIENCE_DOCKER_WEB_PORT = [string]$Port
        $env:SCIENCE_DOCKER_SKIP_IMPORT = if ($SkipImport) { '1' } else { '0' }
        $env:SCIENCE_DOCKER_MARS_MM_DIR = $dockerMarsDir
        if ($modelDirectory) {
            $env:SCIENCE_DOCKER_BGE_MODEL_PATH = $modelDirectory
            Write-Host "Using local BGE-M3 weights: $modelDirectory (CPU)."
        }
        Write-Host "Mounting MARS-MM dataset: $dockerMarsDir -> /data/mars_mm (read-only)."
        Write-Host 'Building and starting the science workspace and its independent MySQL. This may take several minutes.'
        & docker @composeArgs up -d --build --wait --wait-timeout 600
        if ($LASTEXITCODE -ne 0) {
            throw 'Docker startup failed. Check the Compose output and the science-agent container logs.'
        }
        Write-Host "Evidence Lab: http://127.0.0.1:$Port"
        Write-Host 'Docker data is separate from the native science workspace.'
    }
    finally {
        [Environment]::SetEnvironmentVariable('SCIENCE_DOCKER_WEB_PORT', $previousPort, 'Process')
        [Environment]::SetEnvironmentVariable('SCIENCE_DOCKER_SKIP_IMPORT', $previousSkipImport, 'Process')
        [Environment]::SetEnvironmentVariable('SCIENCE_DOCKER_BGE_MODEL_PATH', $previousModelPath, 'Process')
        [Environment]::SetEnvironmentVariable('SCIENCE_DOCKER_MARS_MM_DIR', $previousMarsMmDir, 'Process')
    }
    return
}

$pythonExecutable = Join-Path $repoDirectory '.venv\Scripts\python.exe'
if (-not (Test-Path -LiteralPath $pythonExecutable)) {
    $pythonExecutable = Join-Path $PSScriptRoot '.venv\Scripts\python.exe'
    if (-not (Test-Path -LiteralPath $pythonExecutable)) { $pythonExecutable = 'python' }
}
if (Get-NetTCPConnection -State Listen -LocalPort $Port -ErrorAction SilentlyContinue) {
    throw "Port $Port is already in use. Stop the existing science server before starting or rebuilding its index."
}
$previousDirectory = Get-Location
try {
    Set-Location -LiteralPath $repoDirectory
    & $pythonExecutable -m app.science_agent mysql start
    if ($LASTEXITCODE -ne 0) { throw 'MySQL is not ready. Configure SCIENCE_MYSQL_* or start the dedicated instance.' }
    if (-not $SkipImport) {
        $marsMmDir = Get-ScienceSetting 'SCIENCE_MARS_MM_DIR' ''
        if ($marsMmDir -and (Test-Path -LiteralPath $marsMmDir)) {
            Write-Host "Checking MARS-MM multimodal corpus: $marsMmDir"
            & $pythonExecutable -m app.science_agent ingest-mars-mm --dataset-dir $marsMmDir
            if ($LASTEXITCODE -ne 0) {
                throw 'MARS-MM import failed. Use -SkipImport to start with the existing corpus.'
            }
        }
        else {
            Write-Host 'SCIENCE_MARS_MM_DIR is not configured or does not exist; skipping auto-import. Set SCIENCE_MARS_MM_DIR in .env.science or upload PDFs in the library.' -ForegroundColor Yellow
        }
    }
    & $pythonExecutable -m app.science_agent reindex --if-needed
    if ($LASTEXITCODE -ne 0) { throw 'The embedding index is not ready. Check SCIENCE_EMBEDDING_BACKEND and the local model path.' }
    Write-Host "Evidence Lab: http://127.0.0.1:$Port | Press Ctrl+C to stop."
    & $pythonExecutable -m app.science_agent serve --port $Port
    if ($LASTEXITCODE -ne 0) { throw 'Science service failed to start. Check the logs above and the selected port.' }
}
finally {
    Set-Location -LiteralPath $previousDirectory
}
