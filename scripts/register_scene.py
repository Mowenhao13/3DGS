#!/usr/bin/env python3
"""Register a scene id in unity_project/Assets/StreamingAssets/Scenes/scenes_index.json.

Helper for scripts/isee49_reconstruct.sh. Idempotent: keeps the existing order,
appends new ids, never removes entries pointing at folders that still exist.
No emojis.
"""

from __future__ import annotations

import argparse
import json
import os
import sys


def register_scene(scenes_root: str, scene_id: str, prune_missing: bool = False) -> dict:
    index_path = os.path.join(scenes_root, "scenes_index.json")
    data = {"scenes": []}
    if os.path.isfile(index_path):
        try:
            with open(index_path, "r", encoding="utf-8") as handle:
                loaded = json.load(handle)
            if isinstance(loaded, dict) and isinstance(loaded.get("scenes"), list):
                data = loaded
        except (OSError, ValueError):
            data = {"scenes": []}

    ids = [str(s) for s in data.get("scenes", [])]
    if prune_missing:
        ids = [s for s in ids if os.path.isdir(os.path.join(scenes_root, s))]
    if scene_id not in ids:
        ids.append(scene_id)
    data["scenes"] = ids

    os.makedirs(scenes_root, exist_ok=True)
    with open(index_path, "w", encoding="utf-8") as handle:
        json.dump(data, handle, indent=2)
        handle.write("\n")
    return data


def main(argv=None) -> int:
    parser = argparse.ArgumentParser(description="Register a scene id in scenes_index.json")
    parser.add_argument("--scenes-root", required=True,
                        help="unity_project/Assets/StreamingAssets/Scenes")
    parser.add_argument("--scene-id", required=True)
    parser.add_argument("--prune-missing", action="store_true",
                        help="drop ids whose scene folder no longer exists")
    args = parser.parse_args(argv)
    data = register_scene(args.scenes_root, args.scene_id, args.prune_missing)
    print(json.dumps(data, indent=2))
    return 0


if __name__ == "__main__":
    sys.exit(main())
