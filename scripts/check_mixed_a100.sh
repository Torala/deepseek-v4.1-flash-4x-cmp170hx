#!/usr/bin/env bash
# SPDX-License-Identifier: AGPL-3.0-only
# Read-only host and local-image checks. No downloads or GPU allocations.
set -euo pipefail
cd -- "$(dirname -- "$0")/.."
if [[ $# -lt 1 || $# -gt 2 || ! -d $1 ]]; then
    echo "Usage: $0 MODEL_STORAGE_DIRECTORY [IMAGE]" >&2
    exit 2
fi
nvidia-smi --query-gpu=index,name,memory.total,memory.free,pci.bus_id --format=csv
nvidia-smi topo -m
nvidia-smi topo -p2p r || true
nvidia-smi topo -p2p w || true
nvidia-smi --query-compute-apps=pid,used_memory --format=csv || true
df -h -- "$1"
image=${2:-$(python3 -c 'import json; print(json.load(open("config/served.json"))["image"])')}
if ! docker image inspect "$image" --format '{{.Id}}'; then
    echo "Requested image is not available locally or Docker is inaccessible." >&2
    exit 1
fi
docker run --rm --pull never --network none --entrypoint python3 "$image" -c '
import ast
from pathlib import Path
import sys

root = Path("/opt/a4nx-tp4")
hook = ast.parse((root / "a4nx_tp4_hook.py").read_text())
widths = next((ast.literal_eval(node.value) for node in hook.body
               if isinstance(node, ast.Assign) and any(
                   isinstance(target, ast.Name) and target.id == "SUPPORTED_WIDTHS"
                   for target in node.targets)), ())
print("FITQ2 hook supported widths:", widths)
missing = [w for w in (384, 768) if w not in widths or not
           (root / "lib" / f"_a4nx_tp4_i{w}_C.so").is_file()]
print("FITQ2 widths missing from the hook or library directory:", missing)
sys.exit(bool(missing))
'
