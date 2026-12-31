# SPDX-License-Identifier: AGPL-3.0-only
"""Short-context diagnostic for an idle four-A100 Linux host."""
import csv
import json
from pathlib import Path
import subprocess
import sys


def plan(view, official, inventory):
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
    env.update(HF_HUB_OFFLINE=1, VLLM_NO_USAGE_STATS=1, NCCL_DEBUG='INFO',
               VLLM_EXL3_MOE_TP_SMALL_CARDS=','.join(small), VLLM_EXL3_MOE_TP_SMALL_CARD='',
               VLLM_EXL3_MOE_TP_SMALL_384_LAYER_IDS='', VLLM_EXL3_MOE_TP_SMALL_384_LAYERS=0,
               VLLM_EXL3_MOE_TP_ALIGN=128, VLLM_EXL3_MOE_TP_ROTATE=1, DSV41_TRUE_RING=0,
               VLLM_ALLREDUCE_USE_FLASHINFER_PCIE_IPC=0, VLLM_DSV41_CE_DMA_ALLGATHER=0,
               VLLM_DSV41_TRUE_RING_INT8=0)
    args = 'docker run --rm --pull never --name dsv41-mixed-check --gpus all --shm-size 12g'.split()
    args += ['-p', '127.0.0.1:18000:8000', '-v', f'{view}:/model-view:ro', '-v', f'{official}:/official:ro']
    for key, value in env.items():
        args.extend(['-e', f'{key}={value}'])
    return args + '''dsv41-f4-mixed:a100 /model-view --served-model-name deepseek-v4.1-flash-1214
        --host 0.0.0.0 --port 8000 --tensor-parallel-size 4 --disable-custom-all-reduce
        --quantization exl3 --load-format safetensors --safetensors-load-strategy lazy
        --tokenizer-mode deepseek_v41 --attention-backend TRITON_MLA_SPARSE_DSV41
        --kv-cache-dtype fp8_ds_mla --block-size 128 --limit-mm-per-prompt {"image":1}
        --enforce-eager --max-model-len 8192 --max-num-seqs 1 --max-num-batched-tokens 2048
        --gpu-memory-utilization 0.95'''.split()


if __name__ == '__main__':
    if len(sys.argv) != 3:
        sys.exit('Usage: python3 scripts/start_mixed_a100.py ASSEMBLED_1214_VIEW OFFICIAL_1214_DIR')
    view, official = (Path(arg).resolve(strict=True) for arg in sys.argv[1:])
    for folder in (view, official):
        for filename in ('model.safetensors.index.json', 'config.json'):
            if not (folder / filename).is_file():
                sys.exit(f'Missing {folder / filename}')
    inventory = subprocess.check_output(['nvidia-smi', '--query-gpu=uuid,name,memory.total',
                                         '--format=csv,noheader,nounits'], text=True)
    cmd = plan(view, official, inventory)
    if subprocess.check_output(['nvidia-smi', '--query-compute-apps=pid', '--format=csv,noheader'],
                               text=True).strip():
        sys.exit('GPUs in use. No processes stopped.')
    sys.exit(subprocess.call(cmd))
