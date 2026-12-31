# SPDX-License-Identifier: AGPL-3.0-only
"""Prepare the pinned F4 FITQ2 build input and extend its hook for I=768."""
import ast
import hashlib
import io
import json
from pathlib import Path, PurePosixPath
import sys
import tarfile
from urllib.parse import urlencode
from urllib.request import Request, urlopen

REPO = "adrienbrault/deepseek-v4.1-flash-4x-cmp170hx"
SOURCE_SHA = "3a4925fbdce3427236991f31e389cd1b4da5c7b83a1928fd631c831fee1d917c"
SOURCE_SIZE = 13_112_049
SOURCE_ROOT = "tmp/f3-build/csrc/"
STAGE = "staged_fitq2_f3_csrc/"
BUILDER = "build_fitq2_f3.sh"


def extract_source(data, dest):
    if len(data) != SOURCE_SIZE or hashlib.sha256(data).hexdigest() != SOURCE_SHA:
        raise ValueError("Unexpected F4 source blob size or SHA-256")
    files = {}
    with tarfile.open(fileobj=io.BytesIO(data), mode="r:*") as tar:
        for member in tar:
            name = member.name.removeprefix("./")
            if not name.startswith(SOURCE_ROOT) or member.isdir():
                continue
            rel = name.removeprefix(SOURCE_ROOT)
            path = PurePosixPath(rel)
            if rel != BUILDER and not (
                rel.startswith(STAGE) and len(path.parts) == 2
                and path.name not in (".", "..") and path.suffix in {".cu", ".cuh", ".cpp", ".h"}
            ):
                continue
            if not member.isfile() or rel in files or path.as_posix() != rel or chr(92) in rel:
                raise ValueError(f"Unexpected entry in pinned FITQ2 source: {member.name}")
            files[rel] = tar.extractfile(member).read()
    required = {BUILDER, *(STAGE + n for n in (
        "moe_prefill.cu", "module_a4nx.cpp", "fitq2_kernels_f3.cuh"))}
    if not required <= files.keys():
        raise ValueError("Incomplete pinned FITQ2 source")
    dest.mkdir(parents=True, exist_ok=False)
    for rel, content in files.items():
        path = dest / rel
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_bytes(content)
    print(f"Verified F4 source SHA-256 and extracted {len(files)} files")


def fetch_source(dest):
    query = urlencode({"service": "ghcr.io", "scope": f"repository:{REPO}:pull"})
    with urlopen(f"https://ghcr.io/token?{query}", timeout=60) as response:
        token = json.load(response)["token"]
    url = f"https://ghcr.io/v2/{REPO}/blobs/sha256:{SOURCE_SHA}"
    with urlopen(Request(url, headers={"Authorization": f"Bearer {token}"}), timeout=120) as response:
        extract_source(response.read(SOURCE_SIZE + 1), dest)


def patch_hook(source):
    replacements = (
        ("SUPPORTED_WIDTHS = (640, 512, 384)", "SUPPORTED_WIDTHS = (768, 640, 512, 384)"),
        ('    640: ("t1c4",', '    768: ("t1c4", "base"),\n    640: ("t1c4",'),
        ('    640: "t1c4",', '    768: "t1c4",\n    640: "t1c4",'),
    )
    for old, new in replacements:
        if source.count(old) != 1 or new in source:
            raise ValueError(f"Unrecognized pinned F4 hook around {old!r}")
        source = source.replace(old, new)
    ast.parse(source)
    return source


if __name__ == "__main__":
    if len(sys.argv) == 3 and sys.argv[1] == "fetch":
        fetch_source(Path(sys.argv[2]))
    elif len(sys.argv) == 3 and sys.argv[1] == "hook":
        hook = Path(sys.argv[2])
        hook.write_text(patch_hook(hook.read_text(encoding="utf-8")), encoding="utf-8")
    else:
        sys.exit("Usage: prepare.py fetch NEW_SOURCE_DIR | hook F4_HOOK_PATH")
