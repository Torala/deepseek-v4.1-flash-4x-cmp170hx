# SPDX-License-Identifier: AGPL-3.0-only
"""Serve a validated, assembled FITQ2 hybrid using only local inputs."""
import argparse
import csv
import json
import os
from pathlib import Path
import subprocess

from fitq2_preflight import GIB, kv_budget, preflight

IMAGE = 'dsv41-f4-mixed:a100'


def plan(view, official, inventory, context, parallel, host_gib, publish=False):
    small, large = [], []
    for uid, name, mib in csv.reader(inventory.splitlines(), skipinitialspace=True):
        if 'A100' not in name or not uid.startswith('GPU-'):
            raise ValueError('Expected full A100 GPUs')
        if 38 * 1024 <= int(mib) <= 41 * 1024:
            small.append(uid)
        elif 78 * 1024 <= int(mib) <= 81 * 1024:
            large.append(uid)
        else:
            raise ValueError('Unexpected memory capacity')
    if len(small) != 2 or len(large) != 2 or len(set(small + large)) != 4:
        raise ValueError('Expected two 40 GiB and two 80 GiB A100s')
    root = Path(__file__).resolve().parents[1]
    exported = json.loads((root / 'config/served.json').read_text(encoding='utf8'))['environment']
    keys = '''A4NX_HOOK A4NX_LIB_DIR A4NX_ACT A4NX_SHARED_ROT1024 A4NX_PREFILL_ROWS
              VLLM_MXFP4_MOE_CAPMAP EXL3_FUSED_MOE VLLM_EXL3_TRELLIS_ARENA
              VLLM_EXL3_ARENA_PRESCAN VLLM_EXL3_REQUIRE_ARENA_PRESCAN
              VLLM_EXL3_MODEL_DIR VLLM_EXL3_MOE_KERNEL DSV41_ENGRAM_STORAGE DSV41_ENGRAM_MODEL_DIR'''
    env = {key: exported[key] for key in keys.split()}
    env.update(HF_HUB_OFFLINE=1, TRANSFORMERS_OFFLINE=1, VLLM_NO_USAGE_STATS=1, NCCL_DEBUG='INFO',
               DSV41_API_MAX_TOKENS=context,
               VLLM_EXL3_MOE_TP_SMALL_CARDS=','.join(small), VLLM_EXL3_MOE_TP_SMALL_CARD='',
               VLLM_EXL3_MOE_TP_SMALL_384_LAYER_IDS='', VLLM_EXL3_MOE_TP_SMALL_384_LAYERS=0,
               VLLM_EXL3_MOE_TP_ALIGN=128, VLLM_EXL3_MOE_TP_ROTATE=1, DSV41_TRUE_RING=0,
               VLLM_ALLREDUCE_USE_FLASHINFER_PCIE_IPC=0, VLLM_DSV41_CE_DMA_ALLGATHER=0,
               VLLM_DSV41_TRUE_RING_INT8=0)
    args = ['docker', 'run', '--rm', '--pull', 'never', '--name', 'dsv41-fitq2', '--gpus', 'all',
            '--shm-size', f'{host_gib+12}g', '--ulimit', 'memlock=-1:-1']
    args += ['-p', '127.0.0.1:18000:8000'] if publish else ['--network', 'none']
    args += ['-v', f'{view}:/model-view:ro', '-v', f'{official}:/official:ro']
    for key, value in env.items():
        args.extend(['-e', f'{key}={value}'])
    args += [IMAGE] + '''/model-view --served-model-name deepseek-v4.1-flash-1214
        --host 0.0.0.0 --port 8000 --tensor-parallel-size 4 --disable-custom-all-reduce
        --quantization exl3 --load-format safetensors --safetensors-load-strategy lazy
        --tokenizer-mode deepseek_v41 --attention-backend TRITON_MLA_SPARSE_DSV41
        --kv-cache-dtype fp8_ds_mla --block-size 128 --limit-mm-per-prompt {"image":1}
        --enforce-eager --enable-chunked-prefill --max-num-batched-tokens 2048
        --gpu-memory-utilization 0.97'''.split()
    args += ['--max-model-len', str(context), '--max-num-seqs', str(parallel)]
    if host_gib:
        args += ['--kv-offloading-size', str(host_gib), '--kv-offloading-backend', 'native']
    return args


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('view', type=Path)
    p.add_argument('official', type=Path)
    p.add_argument('--context', type=int, default=8192)
    p.add_argument('--parallel', type=int, default=16)
    p.add_argument('--host-kv-gib', type=int, default=32)
    p.add_argument('--preflight-only', action='store_true')
    p.add_argument('--publish-local', action='store_true', help='Use a bridge with API bound to host loopback')
    a = p.parse_args()
    if not 1 <= a.parallel <= 16 or not 2048 <= a.context <= 1048576 or a.host_kv_gib < 0:
        p.error('Use parallel 1..16, context 2048..1048576 and non-negative host KV GiB')
    try:
        view, official = (path.resolve(strict=True) for path in (a.view, a.official))
        print(json.dumps(preflight(view, official) | kv_budget(a.context, a.parallel, a.host_kv_gib), indent=2), flush=True)
    except (ValueError, OSError, KeyError) as e:
        p.exit(2, f'Preflight failed: {e}\n')
    if a.preflight_only:
        return 0
    available = next(int(s.split()[1]) * 1024 for s in Path('/proc/meminfo').read_text().splitlines()
                     if s.startswith('MemAvailable:'))
    if available < (a.host_kv_gib + 16)*GIB:
        p.exit(2, 'Insufficient available host memory for the KV pool plus 16 GiB reserve\n')
    inventory = subprocess.check_output(['nvidia-smi', '--query-gpu=uuid,name,memory.total',
                                         '--format=csv,noheader,nounits'], text=True)
    cmd = plan(view, official, inventory, a.context, a.parallel, a.host_kv_gib, a.publish_local)
    if subprocess.check_output(['nvidia-smi', '--query-compute-apps=pid', '--format=csv,noheader'],
                               text=True).strip():
        p.exit(2, 'GPUs in use. No processes stopped.\n')
    return subprocess.call(cmd, env=os.environ.copy())


if __name__ == '__main__':
    raise SystemExit(main())
