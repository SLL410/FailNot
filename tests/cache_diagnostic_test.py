"""Test cache-boundary diagnostics at real FP16 rounding discontinuities."""
import importlib.util
from pathlib import Path
import sys
import unittest
import numpy as np

sys.path.insert(0,str(Path(__file__).resolve().parents[1]/'tools'))
from diagnose_cache import compare_cache


class CacheDiagnosticTest(unittest.TestCase):
    def test_small_float32_difference_crosses_half_midpoint(self):
        midpoint=np.float32(1+2**-11)
        left=np.nextafter(midpoint,np.float32(0))
        right=np.nextafter(midpoint,np.float32(2))
        out=compare_cache([left],[right])
        self.assertTrue(out['pass'])
        self.assertEqual(out['fp16_different_bits'],1)
        self.assertEqual(out['fp16_max_ulp_distance'],1)
        self.assertEqual(out['fp16_max_abs'],2**-10)

    def test_exact_bits_and_negative_adjacent_values(self):
        out=compare_cache([-1.,-0.],[np.float32(-1-2**-10),0.])
        self.assertEqual(out['fp16_different_bits'],2)
        self.assertEqual(out['fp16_max_ulp_distance'],1)
        self.assertEqual(out['fp16_sign_bit_differences'],1)

    def test_nonfinite_is_not_hidden_by_cache_conversion(self):
        out=compare_cache([np.nan],[np.nan])
        self.assertFalse(out['pass'])
        self.assertNotIn('fp16_different_bits',out)


if __name__=='__main__':
    unittest.main()
