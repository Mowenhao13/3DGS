#!/usr/bin/env bash
# CG3DGS Unity Editor CLI wrapper (SYSU Computer Graphics Topic 8).
#
# Auto-discovers the Unity Editor binary, then runs batchmode entrypoints:
#   verify    -> CG3DGS.EditorTools.BatchBuildAndVerify.CaptureVerificationFrames
#                (renders 8 verification PNGs to ../artifacts/renders + verify_summary.json)
#   build-mac -> CG3DGS.EditorTools.BatchBuildAndVerify.BuildMacOS      (Metal, macOS arm64)
#   build-win -> CG3DGS.EditorTools.BatchBuildAndVerify.BuildWindows64  (Direct3D12 only)
#   all       -> verify, then build-mac, then build-win
#
# Binary discovery order:
#   1. $UNITY_BIN if set
#   2. macOS  /Applications/Unity/Hub/Editor/*/Unity.app/Contents/MacOS/Unity (highest version)
#   3. Linux  /opt/unity/Editor/Unity, /usr/bin/unity-editor, $HOME/Unity/Hub/Editor/*/Editor/Unity
#   4. Windows C:/Program Files/Unity/Hub/Editor/*/Editor/Unity.exe and C:/Program Files/Unity/Editor/Unity.exe
#
# Usage:
#   scripts/unity_cli.sh verify
#   scripts/unity_cli.sh build-mac
#   UNITY_BIN=/path/to/Unity scripts/unity_cli.sh build-win
#
# No emojis. Never runs destructive commands.
set -euo pipefail

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
REPO_ROOT="$(cd "$SCRIPT_DIR/.." && pwd)"
PROJECT_DIR="$REPO_ROOT/unity_project"
LOG_DIR="$REPO_ROOT/artifacts/unity_logs"

COMMAND="${1:-help}"
extra_args=("${@:2}")

log() { printf '[unity-cli] %s\n' "$*"; }
die() { printf '[unity-cli] ERROR: %s\n' "$*" >&2; exit 1; }

usage() {
    cat <<'USAGE'
Usage: scripts/unity_cli.sh <verify|build-mac|build-win|all> [extra Unity CLI args]

Subcommands:
  verify     Batchmode CaptureVerificationFrames (8 PNGs + verify_summary.json)
  build-mac  Batchmode BuildMacOS     -> ../release/macOS_arm64/CG_3DGS_Unity.app (Metal)
  build-win  Batchmode BuildWindows64 -> ../release/Windows_x86_64/CG_3DGS_Unity.exe (DX12)
  all        verify + build-mac + build-win

Environment:
  UNITY_BIN   Explicit Unity Editor executable path (skips auto-discovery)
  UNITY_VER   Prefer this version when several Hub installations exist (e.g. 2022.3.62f1)

Unity auto-discovery: macOS /Applications/Unity/Hub/Editor/*/Unity.app/Contents/MacOS/Unity
                       Linux  /opt/unity/Editor/Unity, /usr/bin/unity-editor,
                              $HOME/Unity/Hub/Editor/*/Editor/Unity
                       Windows C:/Program Files/Unity/Hub/Editor/*/Editor/Unity.exe
USAGE
}

find_unity() {
    if [ -n "${UNITY_BIN:-}" ]; then
        [ -x "$UNITY_BIN" ] || die "UNITY_BIN is set but not executable: $UNITY_BIN"
        printf '%s\n' "$UNITY_BIN"
        return 0
    fi

    local candidates=()
    local glob

    # macOS Unity Hub installations.
    for glob in "/Applications/Unity/Hub/Editor/"*/Unity.app/Contents/MacOS/Unity; do
        [ -x "$glob" ] && candidates+=("$glob")
    done
    for glob in "$HOME"/Unity/Hub/Editor/*/Unity.app/Contents/MacOS/Unity; do
        [ -x "$glob" ] && candidates+=("$glob")
    done
    # Linux.
    for glob in /opt/unity/Editor/Unity /usr/bin/unity-editor "$HOME"/Unity/Hub/Editor/*/Editor/Unity; do
        [ -x "$glob" ] && candidates+=("$glob")
    done
    # Windows (Git Bash / MSYS / WSL mounting C:).
    for glob in "/c/Program Files/Unity/Hub/Editor/"*/Editor/Unity.exe \
                "/c/Program Files/Unity/Editor/Unity.exe" \
                "/mnt/c/Program Files/Unity/Hub/Editor/"*/Editor/Unity.exe; do
        [ -f "$glob" ] && candidates+=("$glob")
    done

    if [ "${#candidates[@]}" -eq 0 ]; then
        return 1
    fi

    if [ -n "${UNITY_VER:-}" ]; then
        local c
        for c in "${candidates[@]}"; do
            case "$c" in
                *"$UNITY_VER"*) printf '%s\n' "$c"; return 0 ;;
            esac
        done
        log "no Unity installation matched UNITY_VER=$UNITY_VER; falling back to the newest one"
    fi

    # Sort so the highest version path wins (Hub paths embed the version string).
    local sorted
    sorted="$(printf '%s\n' "${candidates[@]}" | sort -r)"
    printf '%s\n' "$sorted" | head -n 1
}

print_no_unity_help() {
    cat <<'HELP'
[unity-cli] ERROR: Unity Editor was not found on this machine.

Actionable fix (pick one):
  1. Install Unity Hub, then add editor 2022.3.62f1 (the version pinned in
     unity_project/ProjectSettings/ProjectVersion.txt):
       https://unity.com/download
     macOS default install path:
       /Applications/Unity/Hub/Editor/2022.3.62f1/Unity.app/Contents/MacOS/Unity
  2. Or point this script at an existing editor explicitly:
       export UNITY_BIN=/path/to/Unity.app/Contents/MacOS/Unity
       scripts/unity_cli.sh verify
  3. On Linux/Windows set UNITY_BIN to the editor executable (Unity.exe on Windows).

Until Unity is installed you can still run everything that does not need the editor:
  python3 -m unittest discover -s tests -p "test_*.py"
  scripts/isee49_reconstruct.sh --video demo.mp4 --scene-id courtyard_demo --dry-run
  python3 scripts/package_submission.py --dry-run
HELP
}

# run_unity_method <fully-qualified-method> <unity-binary> <needs-graphics 0|1>
# Graphics is required for CaptureVerificationFrames (RenderTexture + EncodeToPNG), while
# player builds run fine with -nographics.
run_unity_method() {
    local method="$1"
    local unity_bin="$2"
    local needs_graphics="$3"
    mkdir -p "$LOG_DIR"
    local log_file="$LOG_DIR/${method##*.}.log"
    local graphics_flag="-nographics"
    if [ "$needs_graphics" = "1" ]; then
        graphics_flag=""
    fi
    log "project : $PROJECT_DIR"
    log "editor  : $unity_bin"
    log "method  : $method"
    log "log     : $log_file"
    if [ -n "$graphics_flag" ]; then
        "$unity_bin" -batchmode "$graphics_flag" -projectPath "$PROJECT_DIR" \
            -executeMethod "$method" -logFile "$log_file" "${extra_args[@]+"${extra_args[@]}"}"
    else
        "$unity_bin" -batchmode -projectPath "$PROJECT_DIR" \
            -executeMethod "$method" -logFile "$log_file" "${extra_args[@]+"${extra_args[@]}"}"
    fi
    local rc=$?
    if [ $rc -ne 0 ]; then
        log "Unity exited with code $rc. Last log lines:"
        tail -n 40 "$log_file" || true
        die "Unity batchmode $method failed (see $log_file)"
    fi
    log "OK: $method"
}

case "$COMMAND" in
    verify)
        UNITY_BIN_RESOLVED="$(find_unity)" || { print_no_unity_help; exit 2; }
        run_unity_method "CG3DGS.EditorTools.BatchBuildAndVerify.CaptureVerificationFrames" "$UNITY_BIN_RESOLVED" 1
        ;;
    build-mac)
        UNITY_BIN_RESOLVED="$(find_unity)" || { print_no_unity_help; exit 2; }
        run_unity_method "CG3DGS.EditorTools.BatchBuildAndVerify.BuildMacOS" "$UNITY_BIN_RESOLVED" 0
        ;;
    build-win)
        UNITY_BIN_RESOLVED="$(find_unity)" || { print_no_unity_help; exit 2; }
        run_unity_method "CG3DGS.EditorTools.BatchBuildAndVerify.BuildWindows64" "$UNITY_BIN_RESOLVED" 0
        ;;
    all)
        UNITY_BIN_RESOLVED="$(find_unity)" || { print_no_unity_help; exit 2; }
        run_unity_method "CG3DGS.EditorTools.BatchBuildAndVerify.CaptureVerificationFrames" "$UNITY_BIN_RESOLVED" 1
        run_unity_method "CG3DGS.EditorTools.BatchBuildAndVerify.BuildMacOS" "$UNITY_BIN_RESOLVED" 0
        run_unity_method "CG3DGS.EditorTools.BatchBuildAndVerify.BuildWindows64" "$UNITY_BIN_RESOLVED" 0
        ;;
    -h|--help|help|"")
        usage
        [ -z "$COMMAND" ] && exit 1 || exit 0
        ;;
    *)
        usage
        die "unknown subcommand: $COMMAND"
        ;;
esac
