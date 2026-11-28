"""Independent comparator and byte-layout regression checks; CPU, no torch needed."""
import importlib.util
import math
from pathlib import Path
import struct
import tempfile
import unittest

import numpy as np

spec = importlib.util.spec_from_file_location('reference_check', Path(__file__).resolve().parents[1]/'tools/reference_check.py')
r = importlib.util.module_from_spec(spec)
spec.loader.exec_module(r)


class ReferenceMetricsTest(unittest.TestCase):
    def test_q4_lane_order_and_signed_scale(self):
        packed = bytes((15-i) << 4 | i for i in range(16))
        raw = np.frombuffer(struct.pack('<e', -0.5)+packed, dtype=np.uint8)
        expected = np.array(list(range(-8, 8))+list(range(7, -9, -1)), dtype=np.float32)*-0.5
        np.testing.assert_array_equal(r.decode_q4_0(raw), expected)

    def test_multiple_blocks_have_independent_scales(self):
        raw = np.frombuffer(struct.pack('<e', 2)+bytes([0x98])*16 + struct.pack('<e', .25)+bytes([0xF0])*16, dtype=np.uint8)
        expected = [0]*16+[2]*16+[-2]*16+[1.75]*16
        np.testing.assert_array_equal(r.decode_q4_0(raw), expected)

    def test_combined_tolerance_including_zero(self):
        self.assertTrue(r.compare_arrays([0, 100], [.01, 101], .011, .01)['pass'])
        out = r.compare_arrays([0, 100], [.012, 101.02], .011, .01)
        self.assertFalse(out['pass'])
        self.assertEqual(out['failed_elements'], 2)

    def test_nan_and_inf_fail_even_if_identical(self):
        for value in (np.nan, np.inf, -np.inf):
            out = r.compare_arrays([value, 1], [value, 1])
            self.assertFalse(out['pass'])
            self.assertEqual(out['nonfinite_elements'], 1)

    def test_shape_and_empty_fail(self):
        self.assertFalse(r.compare_arrays([[1, 2]], [1, 2])['pass'])
        self.assertFalse(r.compare_arrays([], [])['pass'])

    def test_topk_ties_and_rank_change_diagnostic(self):
        out = r.compare_arrays([2, 2, 0], [2, 2.001, 0], .01, 0, 2)
        self.assertTrue(out['pass'])
        self.assertEqual(out['reference_topk'], [0, 1])
        self.assertEqual(out['actual_topk'], [1, 0])
        self.assertFalse(out['top1_match'])
        self.assertEqual(out['topk_overlap'], 2)

    def test_invalid_thresholds(self):
        for atol, rtol in [(-1, 0), (0, -1), (np.inf, 0), (0, np.nan)]:
            with self.assertRaises(ValueError):
                r.compare_arrays([1], [1], atol, rtol)
        with self.assertRaises(ValueError):
            r.compare_arrays([1], [1], topk=0)

    def test_tensor_slices_preserve_gguf_expert_and_row_strides(self):
        cp = object.__new__(r.Checkpoint)
        cp.data_offset = 32
        cp.tensors = {'q': {'dims': [32, 2, 2], 'type': 2, 'offset': 0},
                      'f': {'dims': [2, 3], 'type': 0, 'offset': 72}}
        blocks = b''.join(struct.pack('<e', scale)+bytes([0x99])*16 for scale in (1, 2, 3, 4))
        cp.raw = np.frombuffer(bytes(32)+blocks+np.arange(6, dtype='<f4').tobytes(), dtype=np.uint8)
        np.testing.assert_array_equal(cp.load('q', expert=1), np.array([[3]*32, [4]*32]))
        np.testing.assert_array_equal(cp.load('q', expert=0, rows=(1, 2)), [[2]*32])
        np.testing.assert_array_equal(cp.load('f', rows=(1, 3)), [[2, 3], [4, 5]])
        with self.assertRaises(ValueError):
            cp.load('q', expert=2)

    def test_rope_global_uses_full512_denominator(self):
        import torch
        x = torch.zeros((1, 1, 512))
        x[..., :256] = 1
        factors = torch.cat((torch.ones(64), torch.full((192,), 1e30)))
        out = r.rope(x, torch.tensor([123.]), 1e6, factors).numpy().ravel()
        angle = 123 / (1e6 ** (2*63/512))
        self.assertAlmostEqual(float(out[63]), math.cos(angle), places=5)
        self.assertAlmostEqual(float(out[319]), math.sin(angle), places=5)
        np.testing.assert_array_equal(out[64:256], np.ones(192))
        self.assertLess(abs(float(out[320])), 1e-25)

    def test_rms_has_no_implicit_one_plus_scale(self):
        import torch
        x = torch.tensor([[3., 4.]])
        expected = np.array([[3., 4.]]) / np.sqrt(12.5+1e-6)
        np.testing.assert_allclose(r.rms(x).numpy(), expected, rtol=1e-6)
        np.testing.assert_allclose(r.rms(x, torch.tensor([2., 0.])).numpy(), expected*[2, 0], rtol=1e-6)

    def test_fixed_rms_uses_the_pinned_shape_for_each_token(self):
        import torch
        from unittest.mock import patch
        x = torch.arange(8*2*32, dtype=torch.float32).reshape(8, 2, 32)
        weights = torch.linspace(0.5, 2, 32)
        with patch.object(r, 'rms', wraps=r.rms) as kernel:
            actual = r.token_rms(x, weights)
        self.assertEqual(len(kernel.call_args_list), 8)
        for row, call in zip(x, kernel.call_args_list):
            pair = call.args[0]
            self.assertEqual(tuple(pair.shape), (2, 2, 32))
            self.assertTrue(torch.equal(pair[0], row) and torch.equal(pair[1], row))
        self.assertTrue(torch.equal(actual[:7], r.token_rms(x[:7], weights)))

    def test_dump_comparison_requires_all_files_and_sizes(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            a, b = root/'ref', root/'native'
            for folder in (a, b):
                (folder/'token_0').mkdir(parents=True)
                for name, size in [('layer_0', 2), ('final_hidden', 2), ('raw_logits', 3), ('logits', 3)]:
                    np.arange(size, dtype='<f4').tofile(folder/'token_0'/f'{name}.f32')
            self.assertEqual(r.compare_dumps(a, b, [2], 1, 2, 3, 0, 0, 2)['status'], 'PASS')
            (b/'token_0/final_hidden.f32').rename(b/'token_0/hidden.f32')
            self.assertEqual(r.compare_dumps(a, b, [2], 1, 2, 3, 0, 0, 2)['status'], 'PASS')
            (b/'token_0/hidden.f32').unlink()
            self.assertEqual(r.compare_dumps(a, b, [2], 1, 2, 3, 0, 0, 2)['status'], 'FAIL')
            np.arange(2, dtype='<f4').tofile(b/'token_0/final_hidden.f32')
            (b/'token_0/raw_logits.f32').unlink()
            self.assertEqual(r.compare_dumps(a, b, [2], 1, 2, 3, 0, 0, 2)['status'], 'FAIL')
            np.zeros(1, dtype='<f4').tofile(b/'token_0/raw_logits.f32')
            self.assertEqual(r.compare_dumps(a, b, [2], 1, 2, 3, 0, 0, 2)['status'], 'FAIL')
            (b/'token_0/raw_logits.f32').write_bytes(np.arange(3, dtype='<f4').tobytes()+b'x')
            self.assertEqual(r.compare_dumps(a, b, [2], 1, 2, 3, 0, 0, 2)['status'], 'FAIL')

    def test_last_token_heads_layout_retains_required_checks(self):
        with tempfile.TemporaryDirectory() as tmp:
            a, b = Path(tmp)/'ref', Path(tmp)/'native'
            sizes = {'layer_0': 2, 'layer_1': 2, 'final_hidden': 2,
                     'raw_logits': 3, 'logits': 3}
            for folder in (a, b):
                for t in range(3):
                    (folder/f'token_{t}').mkdir(parents=True)
                    for name, size in sizes.items():
                        if folder == a or t == 2 or name.startswith('layer_'):
                            np.arange(size, dtype='<f4').tofile(folder/f'token_{t}/{name}.f32')

            def compare(**kwargs):
                return r.compare_dumps(a, b, [2, 3, 4], 2, 2, 3, 0, 0, 2, **kwargs)

            self.assertEqual(compare()['status'], 'FAIL')
            result = compare(native_layout='last-token-heads')
            self.assertEqual(result['status'], 'PASS')
            self.assertEqual(result['native_layout'], 'last-token-heads')
            self.assertEqual(len(result['checks']), 9)
            # Every required layer and final head must exist in both dumps.
            for key in result['checks']:
                for folder in (a, b):
                    path = folder/key
                    saved = path.read_bytes()
                    path.unlink()
                    failure = compare(native_layout='last-token-heads')
                    self.assertEqual(failure['status'], 'FAIL', (folder, key))
                    self.assertFalse(failure['checks'][key]['pass'])
                    path.write_bytes(saved)
            # Numerical, nonfinite, and byte-size failures remain fatal.
            for key in result['checks']:
                path = b/key
                saved = path.read_bytes()
                for bad in (np.full(len(saved)//4, 10, dtype='<f4').tobytes(),
                            np.full(len(saved)//4, np.nan, dtype='<f4').tobytes(),
                            saved[:-4], saved+b'x'):
                    path.write_bytes(bad)
                    self.assertEqual(compare(native_layout='last-token-heads')['status'], 'FAIL', key)
                path.write_bytes(saved)
            # Optional nonfinal heads cannot conceal failures when provided.
            for name in ('raw_logits', 'logits', 'final_hidden', 'hidden'):
                path = b/f'token_0/{name}.f32'
                size = sizes['final_hidden' if name == 'hidden' else name]
                np.arange(size, dtype='<f4').tofile(path)
                self.assertEqual(compare(native_layout='last-token-heads')['status'], 'PASS')
                np.full(size, np.inf, dtype='<f4').tofile(path)
                self.assertEqual(compare(native_layout='last-token-heads')['status'], 'FAIL')
                path.unlink()
            (b/'token_2/final_hidden.f32').rename(b/'token_2/hidden.f32')
            self.assertEqual(compare(native_layout='last-token-heads')['status'], 'PASS')

    def test_dump_layout_validation_and_missing_directories(self):
        with tempfile.TemporaryDirectory() as tmp:
            missing = Path(tmp)/'missing'
            for layout in ('all-token-heads', 'last-token-heads'):
                result = r.compare_dumps(missing, missing, [2, 3], 2, 2, 3, 0, 0, 2,
                                         native_layout=layout)
                self.assertEqual(result['status'], 'FAIL')
                self.assertTrue(all(not check['pass'] for check in result['checks'].values()))
            with self.assertRaises(ValueError):
                r.compare_dumps(missing, missing, [2], 1, 2, 3, 0, 0, 2, native_layout='auto')
            with self.assertRaises(ValueError):
                r.compare_dumps(missing, missing, [], 1, 2, 3, 0, 0, 2)


if __name__ == '__main__':
    unittest.main()
