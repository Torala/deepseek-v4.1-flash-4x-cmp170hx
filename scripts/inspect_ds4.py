# SPDX-License-Identifier: AGPL-3.0-only
"""Inspect DS4 GGUF metadata without copying or dequantizing weights."""
import collections
import json
from math import prod
from pathlib import Path
import re
import sys

from gguf import GGUFReader, GGML_QUANT_SIZES, GGMLQuantizationType


class Metadata(GGUFReader):
    # gguf 0.19 lacks types 42 and 43 supported by the pinned Maya-Core.
    def _build_tensors(self, start_offs, fields):
        self.entries = []
        for field in fields:
            _, raw_name, _, shape, dtype, offset = field.parts
            name = bytes(raw_name).decode()
            code = int(dtype[0])
            if code == 42:
                label, block, width = 'Q2_0', 64, 18
            elif code == 43:
                label, block, width = 'F8_E4M3', 1, 1
            else:
                quant = GGMLQuantizationType(code)
                label = quant.name
                block, width = GGML_QUANT_SIZES[quant]
            dims = tuple(map(int, shape))
            if not dims or min(dims) <= 0 or dims[0] % block:
                raise ValueError(f'Invalid tensor geometry for {name}')
            size = prod(dims) // block * width
            if int(start_offs) + int(offset[0]) + size > len(self.data):
                raise ValueError(f'Truncated tensor {name}')
            self.entries.append((name, label, size))


def parts(first):
    match = re.fullmatch(r'(.+)-([0-9]{5})-of-([0-9]{5})\.gguf', first.name)
    if not match:
        return [first]
    stem, number, total = match.groups()
    if number != '00001' or int(total) < 1:
        raise ValueError('Pass the first GGUF shard')
    return [first.with_name(f'{stem}-{i:05d}-of-{total}.gguf') for i in range(1, int(total)+1)]


def inspect(first):
    sizes = collections.Counter()
    types = collections.Counter()
    seen = set()
    shards = parts(first)
    for i, file in enumerate(shards):
        reader = Metadata(file)
        field = reader.get_field('general.architecture')
        if not i and (not field or field.contents() not in ('deepseek4', 'deepseek41')):
            raise ValueError('Expected DeepSeek GGUF, not a converted v1 pack or other family')
        for key, expected in [('split.count', len(shards)), ('split.no', i)]:
            field = reader.get_field(key)
            if field and field.contents() != expected:
                raise ValueError(f'{file}: invalid {key}')
        for name, label, size in reader.entries:
            if name in seen:
                raise ValueError(f'Duplicate tensor {name}')
            seen.add(name)
            if name.endswith('.engram_embd.weight'):
                kind = 'host_table'
            elif re.fullmatch(r'blk\.\d+\.ffn_(gate|up|down|gate_up)_exps\.weight', name):
                kind = 'routed'
            elif '.engram_' in name:
                kind = 'engram_projections'
            else:
                kind = 'other'
            sizes[kind] += size
            types[kind + '/' + label] += 1
    if not sizes['host_table'] or not sizes['routed']:
        raise ValueError('Missing embedded Engram table or routed experts. Check the original GGUF shard set.')
    needed = {f'blk.{i}.ffn_{proj}_exps.weight' for i in range(40) for proj in ('gate', 'up', 'down')}
    if needed - seen:
        raise ValueError('This TP4 path requires 40 layers with separate gate/up/down tensors')
    return dict(bytes=sizes, tensor_counts=types, non_table_bytes=sum(sizes.values())-sizes['host_table'],
                routed_bytes_estimate=[sizes['routed'] * n // 9 for n in (3, 4, 1, 1)])


if __name__ == '__main__':
    print(json.dumps(inspect(Path(sys.argv[1])), indent=2))
