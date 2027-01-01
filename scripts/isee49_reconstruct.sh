#!/usr/bin/env bash
# CG3DGS one-command SSH reconstruction pipeline (SYSU Computer Graphics Topic 8).
#
# Uploads a local video plus pipeline/ to the GPU server, then runs:
#   ffmpeg sharp-frame extraction -> COLMAP/GLOMAP SfM -> 3DGS training + proxy mesh
#   -> prune_and_align.py (Unity Y-up leveling + pruning) -> pulls the finished
#   <scene_id>/ bundle straight into unity_project/Assets/StreamingAssets/Scenes/<scene_id>/
#   and updates scenes_index.json.
#
# GPU SAFETY (SPEC.md section 2): only GPUs in {1, 2, 3, 4, 6} are ever allowed.
# GPU 0 and GPU 5 are HARD-REJECTED before any SSH command is issued.
#
# Usage:
#   scripts/isee49_reconstruct.sh --video demo.mp4 --scene-id courtyard_demo
#   scripts/isee49_reconstruct.sh --video demo.mp4 --scene-id my_scene --gpu 3
#   scripts/isee49_reconstruct.sh --video demo.mp4 --scene-id my_scene --dry-run
#
# No emojis. Never runs destructive commands.
set -euo pipefail

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
REPO_ROOT="$(cd "$SCRIPT_DIR/.." && pwd)"

VIDEO=""
SCENE_ID=""
HOST="${CG3DGS_HOST:-}"
REMOTE_ROOT="${CG3DGS_REMOTE_ROOT:-}"
GPU="auto"
DRY_RUN=0
DISPLAY_NAME=""
FPS=4
MAX_ITERS=30000
MAX_SPLATS=600000
SKIP_UPLOAD=0

ALLOWED_GPUS="1 2 3 4 6"

usage() {
    cat <<'USAGE'
Usage: scripts/isee49_reconstruct.sh --video <local_video_mp4> --scene-id <name>
       [--host <ssh-host>] [--remote-root <absolute-work-directory>]
       [--gpu auto|1|2|3|4|6] [--display-name "..."] [--fps 4]
       [--max-iters 30000] [--max-splats 600000] [--skip-upload] [--dry-run]

One-command SSH 3DGS reconstruction pipeline. The finished <scene_id>/ bundle is
pulled into unity_project/Assets/StreamingAssets/Scenes/<scene_id>/ and registered
in scenes_index.json.

GPU whitelist: {1, 2, 3, 4, 6}. GPU 0 and GPU 5 are strictly forbidden.
USAGE
}

log() { printf '[reconstruct] %s\n' "$*"; }
die() { printf '[reconstruct] ERROR: %s\n' "$*" >&2; exit 1; }

while [ $# -gt 0 ]; do
    case "$1" in
        --video) VIDEO="$2"; shift 2 ;;
        --scene-id) SCENE_ID="$2"; shift 2 ;;
        --host) HOST="$2"; shift 2 ;;
        --remote-root) REMOTE_ROOT="$2"; shift 2 ;;
        --gpu) GPU="$2"; shift 2 ;;
        --display-name) DISPLAY_NAME="$2"; shift 2 ;;
        --fps) FPS="$2"; shift 2 ;;
        --max-iters) MAX_ITERS="$2"; shift 2 ;;
        --max-splats) MAX_SPLATS="$2"; shift 2 ;;
        --skip-upload) SKIP_UPLOAD=1; shift ;;
        --dry-run) DRY_RUN=1; shift ;;
        -h|--help) usage; exit 0 ;;
        *) die "unknown argument: $1 (see --help)" ;;
    esac
done

[ -n "$VIDEO" ] || { usage; die "--video is required"; }
[ -n "$SCENE_ID" ] || { usage; die "--scene-id is required"; }
[ -f "$VIDEO" ] || die "video not found: $VIDEO"
case "$SCENE_ID" in
    *[!A-Za-z0-9_-]*) die "--scene-id may only contain A-Z a-z 0-9 _ - (got: $SCENE_ID)" ;;
esac
[ -n "$DISPLAY_NAME" ] || DISPLAY_NAME="$SCENE_ID"

# ---------------------------------------------------------------- GPU whitelist
validate_gpu() {
    local g="$1"
    if [ "$g" = "auto" ]; then
        log "GPU selection: auto (remote pipeline picks the freest whitelisted GPU)"
        return 0
    fi
    case "$g" in
        0|5)
            die "GPU $g is STRICTLY FORBIDDEN on the GPU server (whitelist: {$ALLOWED_GPUS}). Refusing to run."
            ;;
        1|2|3|4|6)
            log "GPU whitelist check passed: GPU $g"
            ;;
        *)
            die "GPU '$g' is not in the whitelist {$ALLOWED_GPUS}. Allowed: auto, 1, 2, 3, 4, 6."
            ;;
    esac
}
validate_gpu "$GPU"

if [ "$DRY_RUN" -eq 1 ]; then
    [ -n "$HOST" ] || HOST="gpu.example"
    [ -n "$REMOTE_ROOT" ] || REMOTE_ROOT="/work/reconstruction"
fi
[ -n "$HOST" ] || die "set --host or CG3DGS_HOST"
[[ "$REMOTE_ROOT" = /* ]] || die "set --remote-root or CG3DGS_REMOTE_ROOT to an absolute path"

LOCAL_SCENE_DIR="$REPO_ROOT/unity_project/Assets/StreamingAssets/Scenes/$SCENE_ID"
LOCAL_SCENES_ROOT="$REPO_ROOT/unity_project/Assets/StreamingAssets/Scenes"
REMOTE_WORK="$REMOTE_ROOT/$SCENE_ID"
REMOTE_VIDEO="$REMOTE_WORK/input.mp4"
REMOTE_FRAMES="$REMOTE_WORK/frames"
REMOTE_SFM="$REMOTE_WORK/sfm"
REMOTE_TRAIN="$REMOTE_WORK/train"
REMOTE_BUNDLE="$REMOTE_WORK/bundle/$SCENE_ID"

if [ "$DRY_RUN" -eq 1 ]; then
    cat <<DRY
============================ DRY RUN (no SSH, no GPU) ============================
host            : $HOST
remote root     : $REMOTE_ROOT
gpu             : $GPU (whitelist {$ALLOWED_GPUS}; 0 and 5 hard-rejected)
video (local)   : $VIDEO
scene id        : $SCENE_ID
display name    : $DISPLAY_NAME

Planned remote steps (all under $REMOTE_WORK):
  1. ssh $HOST "mkdir -p $REMOTE_WORK"
  2. scp "$VIDEO" -> $HOST:$REMOTE_VIDEO
  3. scp -r pipeline/ -> $HOST:$REMOTE_ROOT/pipeline/
  4. python3 pipeline/extract_frames.py  $REMOTE_VIDEO $REMOTE_FRAMES --fps $FPS
  5. python3 pipeline/run_sfm_colmap.py  --images $REMOTE_FRAMES --workspace $REMOTE_SFM --gpu $GPU
  6. python3 pipeline/train_3dgs_and_mesh.py --data $REMOTE_SFM --output $REMOTE_TRAIN --gpu $GPU --max-iters $MAX_ITERS
  7. python3 pipeline/prune_and_align.py --input-splat $REMOTE_TRAIN/point_cloud.ply --input-mesh $REMOTE_TRAIN/proxy_collider.obj --out-dir $REMOTE_BUNDLE --scene-id $SCENE_ID --display-name "$DISPLAY_NAME" --max-splats $MAX_SPLATS
  8. rsync $HOST:$REMOTE_BUNDLE/ -> $LOCAL_SCENE_DIR/
  9. register "$SCENE_ID" in scenes_index.json ($LOCAL_SCENES_ROOT/scenes_index.json)
===================================================================================
DRY
    exit 0
fi

command -v ssh >/dev/null 2>&1 || die "ssh is not installed"
command -v scp >/dev/null 2>&1 || die "scp is not installed"
command -v rsync >/dev/null 2>&1 || die "rsync is not installed"

log "checking SSH connectivity to $HOST"
ssh -o BatchMode=yes -o ConnectTimeout=15 "$HOST" "echo ssh-ok" >/dev/null 2>&1 \
    || die "cannot SSH to $HOST (check ~/.ssh/config and key auth). Use --dry-run to test locally."

if [ "$SKIP_UPLOAD" -eq 0 ]; then
    log "creating remote workspace $REMOTE_WORK"
    ssh "$HOST" "mkdir -p '$REMOTE_WORK' '$REMOTE_ROOT/pipeline'"
    log "uploading video ($(du -h "$VIDEO" | cut -f1))"
    scp "$VIDEO" "$HOST:$REMOTE_VIDEO"
    log "uploading pipeline/"
    scp -r "$REPO_ROOT/pipeline/." "$HOST:$REMOTE_ROOT/pipeline/"
else
    log "skipping upload (--skip-upload); assuming $REMOTE_WORK already exists"
fi

log "remote step 1/4: sharp frame extraction (fps=$FPS)"
ssh "$HOST" "cd '$REMOTE_ROOT' && python3 pipeline/extract_frames.py '$REMOTE_VIDEO' '$REMOTE_FRAMES' --fps $FPS"

log "remote step 2/4: COLMAP/GLOMAP SfM (gpu=$GPU)"
ssh "$HOST" "cd '$REMOTE_ROOT' && python3 pipeline/run_sfm_colmap.py --images '$REMOTE_FRAMES' --workspace '$REMOTE_SFM' --gpu $GPU"

log "remote step 3/4: 3DGS training + proxy collider mesh (gpu=$GPU, iters=$MAX_ITERS)"
ssh "$HOST" "cd '$REMOTE_ROOT' && python3 pipeline/train_3dgs_and_mesh.py --data '$REMOTE_SFM' --output '$REMOTE_TRAIN' --gpu $GPU --max-iters $MAX_ITERS"

log "remote step 4/4: prune + align to Unity Y-up and write scene bundle"
ssh "$HOST" "cd '$REMOTE_ROOT' && python3 pipeline/prune_and_align.py --input-splat '$REMOTE_TRAIN/point_cloud.ply' --input-mesh '$REMOTE_TRAIN/proxy_collider.obj' --out-dir '$REMOTE_BUNDLE' --scene-id '$SCENE_ID' --display-name '$DISPLAY_NAME' --max-splats $MAX_SPLATS"

log "pulling scene bundle into $LOCAL_SCENE_DIR"
mkdir -p "$LOCAL_SCENE_DIR"
rsync -av "$HOST:$REMOTE_BUNDLE/" "$LOCAL_SCENE_DIR/"

for f in point_cloud.ply proxy_collider.obj scene_manifest.json; do
    [ -f "$LOCAL_SCENE_DIR/$f" ] || die "pulled bundle is incomplete: missing $LOCAL_SCENE_DIR/$f"
done

log "registering '$SCENE_ID' in scenes_index.json"
python3 "$SCRIPT_DIR/register_scene.py" --scenes-root "$LOCAL_SCENES_ROOT" --scene-id "$SCENE_ID"

log "DONE. Scene '$SCENE_ID' is ready at unity_project/Assets/StreamingAssets/Scenes/$SCENE_ID/"
log "Next: scripts/unity_cli.sh verify   (render verification frames)"
