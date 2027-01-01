# SPDX-License-Identifier: AGPL-3.0-only
import unittest
from pathlib import Path
from fitq2_preflight import experts, kv_budget
from start_mixed_a100 import plan


class OfflineFitq2(unittest.TestCase):
    def test_full_context_budget(self):
        b = kv_budget(1048576, 16, 32)
        self.assertEqual(b['requested_tokens'], 16777216)
        self.assertEqual(b['reference_active_kv_gib'], 28.5)
        self.assertGreater(b['reference_host_cache_tokens'], b['requested_tokens'])

    def test_encoded_layout(self):
        m = {}
        for p, k, n in [('w1',5120,2304), ('w2',2304,5120), ('w3',5120,2304)]:
            key = f'layers.0.ffn.experts.0.{p}.'
            m[key+'trellis'] = dict(dtype='I16', shape=[k//16,n//16,40])
            m[key+'suh'] = dict(dtype='F16', shape=[k])
            m[key+'svh'] = dict(dtype='F16', shape=[n])
        self.assertEqual(experts(m,1,1), {40:3})
        row = m['layers.0.ffn.experts.0.w1.trellis']['shape']
        row[-1] = 12
        with self.assertRaisesRegex(ValueError, 'Unsupported'):
            experts(m,1,1)
        row[-1] = 48
        with self.assertRaisesRegex(ValueError, 'unmatched'):
            experts(m,1,1)

    def test_offline_command(self):
        inv = '\n'.join(f'GPU-{i}, NVIDIA A100, {mem}' for i,mem in enumerate([81920,40960,81920,40960]))
        cmd = plan(Path('/view'),Path('/official'),inv,1048576,16,32)
        for flag, value in [('--pull','never'),('--network','none'),('--max-model-len','1048576'),
                            ('--max-num-seqs','16'),('--kv-offloading-size','32'),
                            ('--gpu-memory-utilization','0.97')]:
            self.assertEqual(cmd[cmd.index(flag)+1], value)
        self.assertNotIn('--speculative-config',cmd)
        self.assertIn('VLLM_EXL3_MOE_TP_SMALL_CARDS=GPU-1,GPU-3',cmd)


if __name__ == '__main__':
    unittest.main()
