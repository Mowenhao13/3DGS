#requires -Version 5.1
param(
    [ValidateSet('preflight', 'verify', 'build-win', 'package', 'all')]
    [string]$Command = 'preflight'
)
$ErrorActionPreference = 'Stop'
[Console]::OutputEncoding = [Text.UTF8Encoding]::new($false)
$root = Split-Path -Parent $PSScriptRoot
$project = Join-Path $root 'unity_project'
$artifacts = Join-Path $root 'artifacts'
$logs = Join-Path $artifacts 'unity_logs'
$build = Join-Path $root 'release\Windows_DX12'
$player = Join-Path $build 'CG_3DGS_Unity.exe'

function Find-Editor {
    $paths = @()
    if ($env:UNITY_BIN) { $paths += $env:UNITY_BIN }
    foreach ($base in "$env:ProgramFiles\Unity\Hub\Editor", 'D:\Program Files\Unity\Hub\Editor') {
        $paths += @(Get-ChildItem -Path "$base\*\Editor\Unity.exe", "$base\*\Unity.exe" -File -ErrorAction SilentlyContinue |
            Sort-Object { $_.VersionInfo.FileBuildPart } -Descending | ForEach-Object FullName)
    }
    foreach ($path in $paths) {
        $file = Get-Item -LiteralPath $path -ErrorAction SilentlyContinue
        if ($file -and $file.Name -eq 'Unity.exe' -and $file.VersionInfo.ProductVersion -match '^2022\.3\.') {
            return $file.FullName
        }
    }
    Write-Host '1. Install Unity Hub from https://unity.com/download and sign in to activate an Editor license.'
    Write-Host '2. Open https://unity.com/releases/editor/archive and select Install in Hub for 2022.3.62f1. Include Windows Build Support (IL2CPP).'
    Write-Host "3. When installation finishes, close the project in Unity and run this in desktop PowerShell:"
    Write-Host "   powershell -ExecutionPolicy Bypass -File `"$PSCommandPath`" all"
    return $null
}

function Find-Python {
    $candidates = @(Get-Command -Name python.exe, py.exe -CommandType Application -ErrorAction SilentlyContinue | ForEach-Object Source)
    $candidates += @(Get-ChildItem "$env:LOCALAPPDATA\Programs\Python\Python3*\python.exe" -File -ErrorAction SilentlyContinue | ForEach-Object FullName)
    foreach ($path in $candidates) {
        if ($path -like '*\Microsoft\WindowsApps\*') { continue }
        $flags = @()
        if ((Split-Path -Leaf $path) -eq 'py.exe') { $flags += '-3' }
        $exe = & $path @flags -c 'import sys; print(sys.executable) if sys.version_info >= (3,7) else sys.exit(1)'
        if ($LASTEXITCODE -eq 0 -and (Test-Path -LiteralPath $exe -PathType Leaf)) { return $exe }
    }
    throw 'Python 3.7 or later is required for submission packaging.'
}

function Test-Scenes {
    $scenes = Join-Path $project 'Assets\StreamingAssets\Scenes'
    $index = Get-Content -Raw -Encoding UTF8 -LiteralPath "$scenes\scenes_index.json" | ConvertFrom-Json
    # Five other variants use the same camera setup as the first two scenes.
    $shared = Join-Path $root '..\release\Windows_DX12\CG_3DGS_Unity_Data\StreamingAssets\Scenes'
    $expected = [ordered]@{
        sysu_courtyard_bench = @(14720658, 192010, 1416)
        sysu_indoor_desk = @(11040658, 103800, 1385)
        hq_courtyard = @(95680659, 192010, 1402)
        hq_desk = @(47840658, 103800, 1367)
        original_courtyard = @(14720658, 192010, 1417)
        original_desk = @(11040658, 103800, 1383)
    }
    foreach ($id in $expected.Keys) {
        $target = Join-Path $scenes "$id\point_cloud.ply"
        if (!(Test-Path -LiteralPath $target)) {
            Copy-Item -LiteralPath "$shared\$id\point_cloud.ply" -Destination $target -ErrorAction Stop
        }
    }
    $names = 'point_cloud.ply', 'proxy_collider.obj', 'scene_manifest.json'
    foreach ($scene in $expected.Keys) {
        if ($scene -notin $index.scenes) { throw "Scene missing from index: $scene" }
        for ($i = 0; $i -lt $names.Count; $i++) {
            $file = Get-Item -LiteralPath "$scenes\$scene\$($names[$i])"
            if ($file.Length -ne $expected[$scene][$i]) {
                throw "$($file.FullName) has $($file.Length) bytes; expected $($expected[$scene][$i])."
            }
        }
        Write-Host "[OK] $scene  PLY/OBJ/JSON bytes: $($expected[$scene] -join ' / ')"
    }
}

function Test-Gpu {
    $xmlPath = Join-Path $root ("dxdiag-{0}.xml" -f [guid]::NewGuid())
    try {
        $dx = Start-Process dxdiag.exe -ArgumentList "/whql:off /x `"$xmlPath`"" -PassThru
        if (-not $dx.WaitForExit(90000)) { $dx.Kill(); throw 'dxdiag timed out.' }
        # Read only the UTF-8 adapter section. Other dxdiag sections can contain localized diagnostics.
        $reader = [System.Xml.XmlReader]::Create($xmlPath)
        try {
            if (-not $reader.ReadToFollowing('DisplayDevices')) { throw 'dxdiag did not list display devices.' }
            $devices = [xml]$reader.ReadOuterXml()
        } finally { $reader.Dispose() }
        $gpu = $devices.DisplayDevices.DisplayDevice | Where-Object {
            $_.DDIVersion -eq '12' -and $_.FeatureLevels -match '12_[012]'
        } | Select-Object -First 1
        if (-not $gpu) { throw 'A GPU with Direct3D 12 feature level 12_0 or higher is required.' }
        Write-Host "[OK] $($gpu.CardName), Direct3D 12, feature levels $($gpu.FeatureLevels)"
    } finally {
        if (Test-Path -LiteralPath $xmlPath) { Remove-Item -LiteralPath $xmlPath }
    }
}

function Invoke-Editor([string]$method) {
    [void][IO.Directory]::CreateDirectory($logs)
    $log = Join-Path $logs "$method.log"
    $argsLine = "-batchmode -quit -force-d3d12 -projectPath `"$project`" -executeMethod CG3DGS.EditorTools.BatchBuildAndVerify.$method -logFile `"$log`""
    Write-Host "[Unity] $method  Log: $log"
    $proc = Start-Process -FilePath $editor -ArgumentList $argsLine -Wait -PassThru
    if ($proc.ExitCode -ne 0) {
        if (Test-Path $log) { Get-Content -LiteralPath $log -Tail 30 | Out-Host }
        throw "$method failed with exit code $($proc.ExitCode)."
    }
}

function Invoke-Verify {
    $start = [datetime]::UtcNow
    Invoke-Editor 'CaptureVerificationFrames'
    $report = Get-Item -LiteralPath "$artifacts\verify_summary.json"
    $summary = Get-Content -Raw -Encoding UTF8 -LiteralPath $report.FullName | ConvertFrom-Json
    if ($report.LastWriteTimeUtc -lt $start -or !$summary.courtyard_loaded -or !$summary.lab_desk_loaded) {
        throw 'Unity verification did not produce a fresh summary with both scenes loaded.'
    }
    if ($Command -eq 'all' -and ($summary.api -ne 'Direct3D12')) {
        throw 'Verify must use Direct3D12. Run all in the interactive desktop session.'
    }
    $frames = @(Get-ChildItem "$artifacts\renders\*.png" -File | Where-Object { $_.LastWriteTimeUtc -ge $start -and $_.Length -gt 0 })
    if ($frames.Count -ne 8) { throw "Expected eight new PNGs; found $($frames.Count)." }
    Write-Host "[OK] Eight verification frames in $artifacts\renders"
}

function Invoke-Build {
    Invoke-Editor 'BuildWindows64'
    $source = Join-Path $root 'release\Windows_x86_64'
    foreach ($entry in 'CG_3DGS_Unity.exe', 'UnityPlayer.dll', 'CG_3DGS_Unity_Data') {
        if (!(Test-Path -LiteralPath "$source\$entry")) { throw "Build is missing $entry." }
    }
    $previous = "$build.previous-$([guid]::NewGuid())"
    if (Test-Path -LiteralPath $build) { [IO.Directory]::Move($build, $previous) }
    try { [IO.Directory]::Move($source, $build) }
    catch {
        if (Test-Path -LiteralPath $previous) { [IO.Directory]::Move($previous, $build) }
        throw
    }
    if (Test-Path -LiteralPath $previous) { Remove-Item -LiteralPath $previous -Recurse -Force }
    Write-Host "[OK] $player"
}

function Invoke-Benchmark {
    $csv = Join-Path $build 'benchmark_fps_report.csv'
    $started = [datetime]::UtcNow
    $log = Join-Path $logs 'PlayerBenchmark.log'
    $proc = Start-Process $player -ArgumentList "--run-benchmark -force-d3d12 -screen-fullscreen 0 -screen-width 1920 -screen-height 1080 -logFile `"$log`"" -PassThru
    try {
        if (!$proc.WaitForExit(300000)) { $proc.Kill(); throw "Player benchmark timed out. See $log" }
        if ($proc.ExitCode -ne 0) { throw "Benchmark exited with $($proc.ExitCode). See $log" }
    } finally { $proc.Dispose() }
    if (Select-String -Path $log -Pattern 'Exception:|Shader error|Compute shader .*not set' -Quiet) {
        throw "Player reported runtime errors. See $log"
    }
    if (!(Select-String -Path $log -Pattern '\[CG3DGS\] Benchmark .* Direct3D12' -Quiet)) {
        throw "Benchmark did not use Direct3D12. See $log"
    }
    $file = Get-Item -LiteralPath $csv
    $rows = @(Get-Content -LiteralPath $csv -TotalCount 4 | ConvertFrom-Csv)
    if ($file.LastWriteTimeUtc -lt $started -or $rows.Count -ne 3 -or $rows[2].stage -ne '3_FrustumCulling_DistanceLOD') {
        throw 'Missing fresh three-stage FPS report.'
    }
    foreach ($row in $rows) {
        if ([int]$row.frame -ne 180 -or [double]$row.avg_fps -le 0 -or [int]$row.visible_splats -le 0) {
            throw "Invalid benchmark sample for $($row.stage)"
        }
    }
    Copy-Item -LiteralPath $csv -Destination $artifacts -Force
    Write-Host "[OK] Three-stage FPS report in $artifacts"
}

function Invoke-Package {
    $python = Find-Python
    $dist = Join-Path $root 'dist'
    $name = '18-Topic8-3DGS_Unity_Improved'
    $stage = Join-Path $dist ([guid]::NewGuid().ToString())
    $folder = Join-Path $stage $name
    [void][IO.Directory]::CreateDirectory($stage)
    try {
        $extra = @()
        if (Test-Path -LiteralPath $player) { $extra += '--use-rebuilt' }
        & $python "$PSScriptRoot\package_submission.py" --out $folder @extra
        if ($LASTEXITCODE -ne 0) { throw 'package_submission.py failed.' }
        Add-Type -AssemblyName System.IO.Compression.FileSystem
        $zip = Join-Path $stage "$name.zip"
        # Windows PowerShell 5.1 may emit backslashes in CreateFromDirectory.
        # Specify portable entry names so Unix extractors see the same tree.
        $archive = [IO.Compression.ZipFile]::Open($zip, 'Create')
        try {
            foreach ($file in Get-ChildItem -LiteralPath $folder -Recurse -File -Force) {
                $entry = $file.FullName.Substring($stage.Length + 1).Replace('\', '/')
                [void][IO.Compression.ZipFileExtensions]::CreateEntryFromFile($archive, $file.FullName, $entry, 'Optimal')
            }
        } finally { $archive.Dispose() }
        Move-Item -LiteralPath $zip -Destination "$dist\$name.zip" -Force
        Write-Host "[OK] $dist\$name.zip"
    } finally { Remove-Item -LiteralPath $stage -Recurse -Force }
}

try {
    if ($Command -eq 'package') { Invoke-Package; exit 0 }
    if ($Command -eq 'preflight' -or $Command -eq 'all') {
        Test-Scenes
        Test-Gpu
        Write-Host "[OK] Python: $(Find-Python)"
    }
    $editor = Find-Editor
    if (!$editor) { Write-Host '[PENDING] 请安装 Unity Editor 2022.3 LTS / Editor installation required.'; exit 2 }
    Write-Host "[OK] Editor: $editor"
    switch ($Command) {
        'verify'    { Invoke-Verify }
        'build-win' { Invoke-Build }
        'all'       { Invoke-Verify; Invoke-Build; Invoke-Benchmark; Invoke-Package }
    }
} catch {
    [Console]::Error.WriteLine("[ERROR] $($_.Exception.Message)")
    exit 1
}
