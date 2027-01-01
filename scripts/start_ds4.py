# SPDX-License-Identifier: AGPL-3.0-only
"""Run the patched native Maya-Core with an original DS4 GGUF shard set."""
import argparse
import csv
import json
import os
from pathlib import Path
import subprocess
import sys

from inspect_ds4 import inspect


def order(inventory):
    big, small = [], []
    for uid, name, mib in csv.reader(inventory.splitlines(), skipinitialspace=True):
        if 'A100' not in name or not uid.startswith('GPU-'):
            raise ValueError('Only full A100 devices are supported')
        if 78 * 1024 <= int(mib) <= 81 * 1024:
            big.append(uid)
        elif 38 * 1024 <= int(mib) <= 41 * 1024:
            small.append(uid)
        else:
            raise ValueError('Unsupported memory size')
    if len(big) != 2 or len(small) != 2 or len(set(big + small)) != 4:
        raise ValueError('Expected two 80G and two 40G A100s')
    return ','.join(big + small)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('first', type=Path)
    parser.add_argument('--mmproj', type=Path, help='Matching vision projector GGUF')
    parser.add_argument('--ram', action='store_true', help='Prefault the Engram table in host memory')
    parser.add_argument('--parallel', type=int, choices=range(1, 33), default=1)
    parser.add_argument('--context', type=int, default=8192)
    args = parser.parse_args()
    if not 1 <= args.context <= 1048576:
        parser.error('Context must be in 1..1048576')
    vision = ['--mmproj', str(args.mmproj.resolve(strict=True))] if args.mmproj else []
    root = Path(os.environ['CONDA_PREFIX']) / 'ds4-a100'
    core = (root / 'build/maya-core').resolve(strict=True)
    first = args.first.resolve(strict=True)
    report = inspect(first)
    print(json.dumps(report, indent=2), flush=True)
    if args.ram:
        available = next(int(s.split()[1]) * 1024 for s in Path('/proc/meminfo').read_text().splitlines()
                         if s.startswith('MemAvailable:'))
        if available < report['bytes']['host_table'] + (16 << 30):
            sys.exit('Insufficient available host memory for Engram plus 16 GiB reserve')
    inventory = subprocess.check_output(['nvidia-smi', '--query-gpu=uuid,name,memory.total',
                                         '--format=csv,noheader,nounits'], text=True)
    devices = order(inventory)
    if subprocess.check_output(['nvidia-smi', '--query-compute-apps=pid', '--format=csv,noheader'],
                               text=True).strip():
        sys.exit('GPUs in use. No processes stopped.')
    os.environ.update(CUDA_VISIBLE_DEVICES=devices, DS4_A100_GGUF='1', MAYA_MULTI_GPU_MODE='tp',
                      MAYA_ENGRAM_RAM=str(int(args.ram)))
    os.environ.pop('MAYA_DS4_GGUF_TP_FORCE_EP', None)
    os.execv(sys.executable, [sys.executable, str(root / 'maya/maya.py'), '--data-dir', str(root / 'data'),
             'serve', '--allow-dev-binary', '--core-bin', str(core), '--model', 'ds4', '--model-path', str(first),
             '--backend', 'cuda', '--gpus', '0,1,2,3', '--max-context', str(args.context),
             '--drafting', 'off', '--parallel', str(args.parallel), '--host', '127.0.0.1', '--port', '18000', '--no-auto-restart', *vision])


if __name__ == '__main__':
    main()
