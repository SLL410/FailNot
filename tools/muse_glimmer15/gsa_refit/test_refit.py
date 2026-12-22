"""CPU regression tests without checkpoint downloads."""
import json
from pathlib import Path
import tempfile
import unittest

import numpy as np
import torch

import capture
import fit


class CalibrationTests(unittest.TestCase):
    def test_fractional_int4(self):
        # The lower nibble is the even column. Offset is in code units.
        x = capture.unpack(torch.full((1, 128), 0x81, dtype=torch.uint8),
                           torch.tensor([[.5]]), torch.tensor([[-1.5]]))
        self.assertEqual(x.shape, (1, 256))
        self.assertEqual(x[0, :2].tolist(), [-.25, 3.25])

    def test_nvfp4(self):
        x = capture.unpack(torch.full((1, 8), 0xF2, dtype=torch.uint8),
                           torch.tensor([[2.]]), scale2=.25)
        self.assertEqual(x[0, :2].tolist(), [.5, -3.])
        v = torch.tensor([[0., .25, .75, 1.25, 1.75, 2.5, 3.5, 5., 6.] + [0.]*7])
        self.assertEqual(capture.nv_activation(v, False)[0, :9].tolist(),
                         [0., 0., 1., 1., 2., 2., 4., 4., 6.])
        for quant in [capture.int8_rows, lambda a: capture.nv_activation(a, True)]:
            self.assertTrue(quant(torch.zeros_like(v)).eq(0).all())

    def test_grouped_attention(self):
        torch.manual_seed(7)
        q = torch.randn(3, 9, 32, 128)
        k, v = torch.randn(2, 3, 9, 2, 128)
        expected = torch.nn.functional.scaled_dot_product_attention(
            q.transpose(1, 2), k.repeat_interleave(16, 2).transpose(1, 2),
            v.repeat_interleave(16, 2).transpose(1, 2), is_causal=True)
        got = capture.attention(q, k, v)
        torch.testing.assert_close(got, expected.transpose(1, 2).flatten(-2), atol=2e-6, rtol=1e-5)

    def test_signed_storage(self):
        for bits, peak in ((4, 7), (8, 127)):
            w = np.zeros((3, 128), dtype='f')
            w[0, :4] = [-peak, peak, -1, 0]
            w[2, 64:] = .25*peak
            pair = fit.signed_pack(w, bits)
            if bits == 4:
                self.assertEqual(int(pair[0][0, 0, 0]), 0x79)
            np.testing.assert_array_equal(w, fit.signed_unpack(pair))

    def test_projection_and_rrr(self):
        rng = np.random.default_rng(49)
        x, y = rng.normal(size=(100, 13)), rng.normal(size=(100, 8))
        p, w = fit.joint(y, y + 7, 8)
        np.testing.assert_allclose(p @ w.T, np.eye(8), atol=1e-11)
        b = fit.solve_ridge(x, y, .1)
        d = fit.rrr_down(x, y, 3)
        lam = .1 * np.sum(x*x) / x.shape[1]
        _, _, vh = np.linalg.svd(np.vstack([x @ b, np.sqrt(lam)*b]), full_matrices=False)
        np.testing.assert_allclose(d.T @ d, b @ vh[:3].T @ vh[:3] @ b.T, atol=1e-10)

    def test_paired_selection(self):
        base = np.ones((4, 2))
        bad = base * .2
        bad[2, 0] = 1.03
        self.assertEqual(fit.select({'base': base, 'unsafe': bad}), 'base')
        self.assertEqual(fit.select({'base': base, 'ok': .8*base}), 'ok')

    def test_split_and_profile_rejection(self):
        with tempfile.TemporaryDirectory() as d:
            root = Path(d)
            rows = []
            for name in ('train', 'val', 'test'):
                (root / name).mkdir()
                lines = ['kv_dtype=int8', 'tokens=512', 'attn_scale=0.0883883476',
                         'global_layer_ids=' + ','.join(map(str, fit.LAYERS)),
                         'lookahead_offset=2', 'model=int4']
                (root / name / 'meta.txt').write_text(chr(10).join(lines))
                rows.append(dict(path=name, source_group=name, split=name))
            plan = root / 'manifest.json'
            def write():
                plan.write_text(json.dumps(dict(shards=rows, model='int4', kv='int8', source='torch-emulated')))
            write()
            self.assertFalse(fit.read_plan(plan, 'int4', 'int8')[1])
            for model, kv in [('int4', 'fp16'), ('nvfp4', 'int8')]:
                with self.assertRaises(ValueError):
                    fit.read_plan(plan, model, kv)
            rows[2]['source_group'] = 'Train'
            write()
            with self.assertRaises(ValueError):
                fit.read_plan(plan, 'int4', 'int8')


if __name__ == '__main__':
    unittest.main()
