# SPDX-License-Identifier: AGPL-3.0-only
import importlib.util
import itertools
import os
from pathlib import Path
import sys
from types import ModuleType, SimpleNamespace
import unittest
from unittest.mock import patch


source = Path(__file__).resolve().parents[1] / 'docker/r18g/03-moe-capmap-1b/src/moe_capmap.py'
if os.environ.get('MIXED_TEST_INSTALLED') == '1':
    source = Path(importlib.util.find_spec('vllm_exl3').origin).with_name('moe_capmap.py')
spec = importlib.util.spec_from_file_location('moe_capmap', source)
capmap = importlib.util.module_from_spec(spec)
spec.loader.exec_module(capmap)
UUIDS = [f'00000000-0000-0000-0000-{rank:012d}' for rank in range(4)]


def identities(small):
    return [dict(rank=rank, size=4, uuid=uid, total_memory=(40 if rank in small else 80) << 30)
            for rank, uid in enumerate(UUIDS)]


class MixedA100(unittest.TestCase):
    def test_all_card_orders_cover_checkpoint(self):
        for small in itertools.combinations(range(4), 2):
            with self.subTest(small=small):
                shards = capmap.pair_shards(identities(small), tuple(UUIDS[i] for i in reversed(small)))
                tiles = []
                for rank, shard in enumerate(shards):
                    self.assertEqual(shard[1], 384 if rank in small else 768)
                    offset, width = capmap.shard_indices(18, 128, shard)
                    tiles.extend(range(offset, offset + width))
                self.assertEqual(tiles, list(range(18)))

    def test_wrong_memory_and_unknown_or_duplicate_identity(self):
        rows = identities((0, 1))
        with self.assertRaisesRegex(RuntimeError, 'rank 0 has 40'):
            capmap.pair_shards(rows, (UUIDS[1], UUIDS[2]))
        with self.assertRaisesRegex(RuntimeError, 'matches 0'):
            capmap.pair_shards(rows, (UUIDS[0], UUIDS[3].replace('0003', '0005')))
        rows[2]['uuid'] = UUIDS[1]
        with self.assertRaisesRegex(RuntimeError, 'matches 2'):
            capmap.pair_shards(rows, (UUIDS[0], UUIDS[1]))

    def test_opt_in_and_legacy_configuration(self):
        with patch.dict(os.environ, {}, clear=True):
            self.assertIsNone(capmap.requested())
            os.environ[capmap.ENV] = 'board-serial'
            self.assertEqual(capmap.requested(), 'board-serial')
            os.environ[capmap.ENV_PAIR] = f'GPU-{UUIDS[1]}, {UUIDS[0]}'
            with self.assertRaisesRegex(ValueError, 'mutually exclusive'):
                capmap.requested()
            del os.environ[capmap.ENV]
            self.assertEqual(capmap.requested(), tuple(UUIDS[:2]))
            os.environ[capmap.ENV_PAIR] = f'GPU-{UUIDS[1]},{UUIDS[1]}'
            with self.assertRaisesRegex(ValueError, 'distinct'):
                capmap.requested()

    def test_collective_and_legacy_splits(self):
        group = SimpleNamespace(rank_in_group=0, world_size=4, cpu_group=object())
        dist = ModuleType('torch.distributed')
        torch = ModuleType('torch')
        torch.distributed = dist
        distributed = ModuleType('vllm.distributed')
        distributed.get_tp_group = lambda: group
        wanted = (UUIDS[1], UUIDS[3])
        rows = identities((1, 3))
        change = {}

        def gather(output, mine, *, group):
            self.assertIsNotNone(group)
            for rank, ident in enumerate(rows):
                output[rank] = dict(mine, **ident, geometry=dict(mine['geometry'], tp_rank=rank))
            output[-1].update(change)

        dist.all_gather_object = gather
        geometry = dict(tp_rank=0, tp_size=4, full=2304, align=128, layer_index=0, rotate='1', use_ep=False)
        modules = {'torch': torch, 'torch.distributed': dist, 'vllm.distributed': distributed}
        with patch.dict(sys.modules, modules), patch.dict(os.environ, {}, clear=True), \
             patch.object(capmap, 'local_identity', return_value=rows[0]), \
             patch.object(capmap, '_num_layers', return_value=40):
            self.assertEqual(capmap.resolve_layer(wanted, geometry, None), (0, 4, 2304, 128, 0, (0, 768)))
            self.assertEqual(capmap.resolve_layer(UUIDS[1], geometry, None), (0, 4, 2304, 128, 0, None))
            with patch.dict(os.environ, {capmap.ENV_384: '2'}):
                self.assertEqual(capmap.resolve_layer(UUIDS[1], geometry, None)[-1], (0, 640))
                with self.assertRaisesRegex(RuntimeError, 'requires'):
                    capmap.resolve_layer(wanted, geometry, None)
            with self.assertRaisesRegex(RuntimeError, 'draft disabled'):
                capmap.resolve_layer(wanted, dict(geometry, layer_index=40), None)
            change['wanted'] = UUIDS[1]
            with self.assertRaisesRegex(RuntimeError, 'disagree'):
                capmap.resolve_layer(wanted, geometry, None)
