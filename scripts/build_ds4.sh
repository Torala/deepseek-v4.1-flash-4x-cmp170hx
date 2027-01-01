#!/usr/bin/env bash
# SPDX-License-Identifier: AGPL-3.0-only
set -euo pipefail
: "${CONDA_PREFIX:?Activate a dedicated Linux Conda environment}"
root=$(cd "$(dirname "$0")" && pwd)
work="$CONDA_PREFIX/ds4-a100"
sha=9e78f44c56314bc8044d53132a04d41ba8355944
mkdir -p "$work"
cd "$work"
if [[ ! -d maya ]]; then
    stage=$(mktemp -d "$work/src.XXXXXX")
    curl -fsSL --retry 2 "https://codeload.github.com/mw00/project-maya/tar.gz/$sha" |
        tar -xz -C "$stage" --strip-components=1
    patch --batch --fuzz=0 -p1 -d "$stage" < "$root/maya-a100.patch"
    echo "$sha" > "$stage/.revision"
    mv -T "$stage" maya
fi
[[ $(cat maya/.revision) == "$sha" ]]
patch --batch --dry-run --fuzz=0 -R -p1 -d maya < "$root/maya-a100.patch"
export CUDAToolkit_ROOT=$(python -c 'import sysconfig; print(sysconfig.get_path("purelib") + "/nvidia/cu13")')
export PATH="$CUDAToolkit_ROOT/bin:$PATH"
cmake -S maya -B build -G Ninja -DMAYA_ENABLE_CUDA=ON -DCMAKE_CUDA_ARCHITECTURES=80 \
    -DQ4_CUDA_ARCHITECTURES=80 -DCUDA_CUDART="$CUDAToolkit_ROOT/lib/libcudart.so.13"
cmake --build build -j "${JOBS:-4}"
