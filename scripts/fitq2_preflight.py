# SPDX-License-Identifier: AGPL-3.0-only
"""Offline metadata checks for the pinned F4 hybrid FITQ2 loader."""
import argparse
from collections import Counter
import json
from pathlib import Path
import re
import struct

BLOCK_TOKENS = 128
BLOCK_BYTES = 233472  # config/served.json, measured source profile
GIB = 1 << 30
WORDS = {24, 28, 32, 40, 48, 56, 64}
EXPERT = re.compile(r'(?:backbone[.])?layers[.]([0-9]+)[.]ffn[.]experts[.]([0-9]+)[.](w[123])[.]([a-z0-9_]+)')


def kv_budget(context, parallel, host_gib):
    active = parallel * ((context + BLOCK_TOKENS - 1) // BLOCK_TOKENS)
    needed = active * BLOCK_BYTES
    return dict(requested_tokens=context * parallel, reference_active_kv_gib=needed/GIB,
                reference_host_cache_tokens=host_gib*GIB//BLOCK_BYTES*BLOCK_TOKENS,
                note='Reference estimate. Host-cache tokens do not add to active GPU tokens.')


def headers(root):
    index = json.loads((root / 'model.safetensors.index.json').read_text())['weight_map']
    if not index:
        raise ValueError('Empty weight index')
    all_headers = {}
    for name in set(index.values()):
        file = (root / name).resolve(strict=True)
        if not file.is_relative_to(root.resolve()) or file.suffix != '.safetensors':
            raise ValueError(f'Shard must be inside its offline bundle: {name}')
        file_size = file.stat().st_size
        with file.open('rb') as f:
            size, = struct.unpack('<Q', f.read(8))
            if not 2 <= size <= min(100_000_000, file_size - 8):
                raise ValueError(f'Invalid header length: {name}')
            all_headers[name] = json.loads(f.read(size))
        for key, desc in all_headers[name].items():
            if key == '__metadata__':
                continue
            a, b = desc['data_offsets']
            if not 0 <= a <= b <= file_size - 8 - size:
                raise ValueError(f'Invalid tensor offsets: {name}:{key}')
    return {k: all_headers[name][k] for k, name in index.items()}


def experts(tensors, layers=40, count=384):
    seen = {}
    hist = Counter()
    for name, desc in tensors.items():
        match = EXPERT.fullmatch(name)
        if not match:
            continue
        layer, expert, proj, part = match.groups()
        layer, expert = int(layer), int(expert)
        if layer >= layers or part != 'trellis':
            continue
        shape = desc['shape']
        k, n = (2304, 5120) if proj == 'w2' else (5120, 2304)
        if desc['dtype'] != 'I16' or len(shape) != 3 or shape[:2] != [k//16,n//16] or shape[2] not in WORDS:
            raise ValueError(f'Unsupported F4 expert layout: {name} {desc["dtype"]} {shape}')
        for part, size in [('suh', k), ('svh', n)]:
            scale = tensors.get(name.removesuffix('trellis') + part)
            if not scale or scale['dtype'] != 'F16' or scale['shape'] != [size]:
                raise ValueError(f'Missing or incompatible {part}: {name}')
        ident = (layer, expert, proj)
        if ident in seen:
            raise ValueError(f'Duplicate expert projection: {ident}')
        seen[ident] = shape[2]
        hist[shape[2]] += 1
    for layer in range(layers):
        for expert in range(count):
            gate, down, up = (seen.get((layer, expert, p)) for p in ('w1', 'w2', 'w3'))
            if not gate or not down or gate != up:
                raise ValueError(f'Missing or unmatched gate/up codes: layer {layer}, expert {expert}')
    if len(seen) != layers*count*3:
        raise ValueError('Unexpected expert count')
    return hist


def preflight(view, official):
    cfg = json.loads((view / 'config.json').read_text())
    if (cfg.get('num_hidden_layers'), cfg.get('n_routed_experts'), cfg.get('hidden_size'),
        cfg.get('moe_intermediate_size')) != (40,384,5120,2304):
        raise ValueError('Expected the 1214 40-layer backbone')
    if cfg.get('quantization_config', {}).get('quant_method') != 'exl3':
        raise ValueError('Expected an assembled F4 hybrid view with exl3 loader metadata')
    data = headers(view)
    hist = experts(data)
    source = headers(official)
    for layer in (1, 14):
        for suffix in ('weight', 'scale'):
            k = f'layers.{layer}.engram.embed.{suffix}'
            if k not in source:
                raise ValueError(f'Missing official Engram tensor {k}')
    size = sum(v['data_offsets'][1]-v['data_offsets'][0] for v in data.values())
    trellis = sum(v['data_offsets'][1]-v['data_offsets'][0] for k,v in data.items()
                  if (match := EXPERT.fullmatch(k)) and int(match[1]) < 40 and match[4] == 'trellis')
    return dict(trellis_words=hist, view_tensor_gib=size/GIB,
                trellis_only_gib_by_rank_class={'80G': trellis/GIB/3, '40G': trellis/GIB/6},
                note='Metadata only. Rotation, weights and runtime numerics require separate validation.')


if __name__ == '__main__':
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('view', type=Path)
    p.add_argument('official', type=Path)
    args = p.parse_args()
    print(json.dumps(preflight(args.view, args.official), indent=2))
