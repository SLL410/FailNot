#!/usr/bin/env python3
"""Compare pre-storage tensors and exact FP16 cache bits, without changing gates."""
import argparse
import json
from pathlib import Path
import numpy as np

from reference_check import compare_arrays


def compare_cache(reference, native):
    reference = np.asarray(reference, dtype=np.float32)
    native = np.asarray(native, dtype=np.float32)
    out = compare_arrays(reference, native)
    if reference.shape != native.shape or not reference.size:
        return out
    if not np.isfinite(reference).all() or not np.isfinite(native).all():
        return out
    with np.errstate(over='ignore'):
        r16, n16 = reference.astype(np.float16), native.astype(np.float16)
    rb, nb = r16.view(np.uint16), n16.view(np.uint16)
    different = rb != nb
    # Ordered integer encodings expose FP16 ULP distance across negative values.
    def ordered(bits):
        return np.where(bits & 0x8000, 0xffff-bits.astype(np.int32), bits.astype(np.int32)+0x8000)
    out.update(fp16_different_bits=int(different.sum()), fp16_elements=int(reference.size),
               fp16_nonfinite_reference=int((~np.isfinite(r16)).sum()),
               fp16_nonfinite_native=int((~np.isfinite(n16)).sum()),
               fp16_max_ulp_distance=int(np.abs(ordered(rb)-ordered(nb)).max()),
               fp16_max_abs=float(np.abs(r16.astype(np.float32)-n16.astype(np.float32)).max()),
               fp16_sign_bit_differences=int(((rb^nb)&0x8000 != 0).sum()))
    return out


def diagnose(reference, native, token_count, layers):
    checks={}
    for token in range(token_count):
        for layer in range(layers):
            for kind in ('query','key','value','attention'):
                relative=Path(f'token_{token}/{kind}_layer_{layer}.f32')
                rp, npth=reference/relative, native/relative
                if not rp.exists() or not npth.exists():
                    checks[str(relative)]={'pass':False,'error':'missing tensor'}
                    continue
                if rp.stat().st_size%4 or npth.stat().st_size%4:
                    checks[str(relative)]={'pass':False,'error':'truncated float32 tensor'}
                    continue
                r=np.fromfile(rp,dtype='<f4');n=np.fromfile(npth,dtype='<f4')
                checks[str(relative)]=compare_cache(r,n) if kind in ('key','value') else compare_arrays(r,n)
    return {'scope':'diagnostic only; no independent model pass is inferred',
            'reference':str(reference.resolve()),'native':str(native.resolve()),'checks':checks}


if __name__=='__main__':
    parser=argparse.ArgumentParser()
    parser.add_argument('--reference',type=Path,required=True)
    parser.add_argument('--native',type=Path,required=True)
    parser.add_argument('--tokens',type=int,default=2)
    parser.add_argument('--layers',type=int,default=30)
    args=parser.parse_args()
    if args.tokens<1 or args.layers<1:
        raise ValueError('Positive diagnostic shape required')
    print(json.dumps(diagnose(args.reference,args.native,args.tokens,args.layers),indent=2,allow_nan=False))
