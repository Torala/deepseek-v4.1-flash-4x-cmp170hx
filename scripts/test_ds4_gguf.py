# SPDX-License-Identifier: AGPL-3.0-only
from pathlib import Path
import tempfile
import unittest

import gguf
import numpy as np

from inspect_ds4 import inspect, parts
from start_ds4 import order, parse_args, kv_options
from itertools import combinations


class TestGGUF(unittest.TestCase):
    def test_host_table_is_separate(self):
        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory) / 'ds4.gguf'
            writer = gguf.GGUFWriter(path, 'deepseek41')
            for i in range(40):
                for proj in ('up', 'down', 'gate'):
                    writer.add_tensor(f'blk.{i}.ffn_{proj}_exps.weight', np.zeros((2, 3, 4), np.float16))
            writer.add_tensor('blk.1.engram_embd.weight', np.zeros((10, 256), np.float16))
            writer.add_tensor('blk.1.engram_gate.weight', np.ones((2, 2), np.float32))
            writer.write_header_to_file()
            writer.write_kv_data_to_file()
            writer.write_tensors_to_file()
            writer.close()
            report = inspect(path)
            self.assertEqual(report['bytes']['host_table'], 5120)
            self.assertEqual(report['bytes']['engram_projections'], 16)
            self.assertEqual(report['non_table_bytes'], 5776)
            self.assertEqual(report['routed_bytes_estimate'], [1920, 2560, 640, 640])

    def test_service_target(self):
        args = parse_args(['model.gguf'])
        self.assertEqual(args.parallel, 16)
        self.assertEqual(kv_options(args.kv_resident), ['--kv-streaming', 'off', '--kv-resident', '0'])
        args = parse_args(['model.gguf', '--context', '32768', '--kv-resident', '8192'])
        self.assertFalse(args.ram)
        self.assertEqual(kv_options(args.kv_resident), ['--kv-streaming', 'on', '--kv-resident', '8192'])

    def test_bounds(self):
        from contextlib import redirect_stderr
        from io import StringIO
        for flag, value in [('--parallel', 17), ('--kv-resident', -1), ('--kv-resident', 8192),
                            ('--kv-resident', 4095)]:
            with redirect_stderr(StringIO()), self.assertRaises(SystemExit):
                parse_args(['model.gguf', flag, str(value)])

    def test_inventory(self):
        for small in combinations(range(4), 2):
            rows = [f'GPU-{i}, NVIDIA A100, {40536 if i in small else 81251}' for i in range(4)]
            ranks = order('\n'.join(rows)).split(',')
            self.assertEqual(ranks[2:], [f'GPU-{i}' for i in small])
        with self.assertRaises(ValueError):
            order('\n'.join(rows[:3]))

    def test_shard_sequence(self):
        first = Path('a-00001-of-00002.gguf')
        second = Path('a-00002-of-00002.gguf')
        self.assertEqual(parts(first), [first, second])
        with self.assertRaises(ValueError):
            parts(second)


if __name__ == '__main__':
    unittest.main()
