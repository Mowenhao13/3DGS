#requires -Version 5.1
param(
    [ValidateRange(1,3600)][int]$Seconds = 180,
    [string]$FFmpegPath,
    [switch]$CheckOnly
)
$ErrorActionPreference = 'Stop'
$root = Split-Path -Parent $PSScriptRoot
$player = Join-Path $root 'release\Windows_DX12\CG_3DGS_Unity.exe'

function Find-FFmpeg {
    if ($FFmpegPath) { return (Get-Item -LiteralPath $FFmpegPath).FullName }
    $command = Get-Command ffmpeg.exe -CommandType Application -ErrorAction SilentlyContinue | Select-Object -First 1
    if ($command) { return $command.Source }
    foreach ($pattern in @(
        "$root\artifacts\tools\imageio_ffmpeg\binaries\ffmpeg*.exe",
        "$root\tools\ffmpeg.exe"
    )) {
        $file = Get-Item -Path $pattern -ErrorAction SilentlyContinue | Select-Object -First 1
        if ($file) { return $file.FullName }
    }
    throw 'Install FFmpeg with gdigrab and libx264, or provide -FFmpegPath.'
}

$ffmpeg = Find-FFmpeg
if (!(Test-Path -LiteralPath $player -PathType Leaf)) { throw 'Run scripts\unity_win.ps1 all first.' }
if (!(& $ffmpeg -hide_banner -devices | Select-String 'gdigrab' -Quiet)) { throw 'FFmpeg lacks gdigrab.' }
if (!(& $ffmpeg -hide_banner -encoders | Select-String 'libx264 ' -Quiet)) { throw 'FFmpeg lacks libx264.' }
Write-Host "[OK] $ffmpeg"
if ($CheckOnly) { return }

# Capture only the standalone player's client area. Never fall back to the desktop.
$demo = Join-Path $root 'demo'
[void][IO.Directory]::CreateDirectory($demo)
$tmp = Join-Path $demo ("recording-{0}.mp4" -f [guid]::NewGuid())
$proc = Start-Process $player -ArgumentList '-force-d3d12 -screen-fullscreen 0 -screen-width 1920 -screen-height 1080' -PassThru
if (!$proc.WaitForInputIdle(30000)) { throw 'Player did not become ready.' }
Start-Sleep -Seconds 5
$proc.Refresh()
$title = $proc.MainWindowTitle
if ($proc.HasExited -or !$title) { throw 'Player window unavailable. Run on the interactive Windows desktop.' }
$matchesByTitle = @(Get-Process | Where-Object { $_.MainWindowTitle -eq $title })
if ($matchesByTitle.Count -ne 1 -or $matchesByTitle[0].Id -ne $proc.Id) {
    throw 'Ambiguous window title. Close duplicate game windows before recording.'
}
Write-Host "Recording $title for $Seconds seconds. Keep the player visible."
& $ffmpeg -hide_banner -loglevel warning -nostdin -f gdigrab -framerate 60 -i "title=$title" -t $Seconds -an -vf 'scale=1920:1080:force_original_aspect_ratio=decrease,pad=1920:1080:(ow-iw)/2:(oh-ih)/2,setsar=1,fps=60' -c:v libx264 -preset veryfast -crf 18 -pix_fmt yuv420p -movflags +faststart $tmp
if ($LASTEXITCODE -ne 0 -or (Get-Item -LiteralPath $tmp).Length -le 0) {
    throw 'Recording failed. The existing demo and ZIP are unchanged.'
}
Move-Item -LiteralPath $tmp -Destination "$demo\demo_1080p60.mp4" -Force
& powershell.exe -NoProfile -NonInteractive -WindowStyle Hidden -ExecutionPolicy Bypass -File "$PSScriptRoot\unity_win.ps1" package
if ($LASTEXITCODE -ne 0) { throw 'Recording saved, but packaging failed.' }
