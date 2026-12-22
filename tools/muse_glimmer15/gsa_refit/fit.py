#!/usr/bin/env python3
"""Fit frozen Glimmer GSA projections and rank-256 G2 from target-engine rows."""
import argparse
import hashlib
import json
import math
from pathlib import Path
import sys
import time

import numpy as np
from safetensors.numpy import load_file, save_file
from scipy import linalg

LAYERS = list(range(3, 52, 4))
RANK = 256


def digest(path):
    with path.open('rb') as f:
        return hashlib.file_digest(f, 'sha256').hexdigest()


def read_plan(path, mode, kv, model_sha=None):
    plan = json.loads(path.read_text(encoding='utf-8-sig'))
    if plan['model'] != mode or plan['kv'] != kv:
        raise ValueError('model or KV profile mismatch')
    native = plan['source'] == 'bxd-gsa-native-v2'
    if native:
        if mode != 'nvfp4' or not model_sha or len(model_sha) != 64 or set(model_sha) - set('0123456789abcdef'):
            raise ValueError('expected NVFP4 native checkpoint SHA-256')
    elif plan['source'] != 'torch-emulated' or model_sha:
        raise ValueError('unknown or mixed capture source')
    splits = {'train': [], 'val': [], 'test': []}
    groups, seen, hashes = set(), set(), set()
    for row in plan['shards']:
        p = (path.parent / row['path']).resolve(strict=True)
        group = row['source_group'].strip().casefold()
        tape = row.get('tape_sha256')
        if not group or group in groups or p in seen or (tape and tape in hashes):
            raise ValueError('duplicate input, group or path')
        groups.add(group)
        seen.add(p)
        hashes.add(tape)
        lines = (p / 'meta.txt').read_text(encoding='utf-8-sig').splitlines()
        meta = dict(s.split('=', 1) for s in lines if s and not s.startswith('#'))
        if (meta['kv_dtype'] != kv or int(meta['lookahead_offset']) != 2 or
                list(map(int, meta['global_layer_ids'].split(','))) != LAYERS or
                not math.isclose(float(meta['attn_scale']), 128**-.5, rel_tol=1e-5)):
            raise ValueError(f'inconsistent geometry in {p}')
        if native:
            required = dict(calib_schema=plan['source'], model_sha=model_sha, arm='dense',
                            x_stage='live_g2_rms_f16', q_stage='post_prep_f32',
                            kv_stage='pre_cache_post_prep_f32', model_n_layer='52')
            if any(meta.get(k) != v for k, v in required.items()):
                raise ValueError(f'inconsistent native metadata in {p}')
        elif 'calib_schema' in meta or meta.get('model', mode) != mode:
            raise ValueError('capture profile mismatch')
        n = int(meta['tokens'])
        if n < 2:
            raise ValueError('empty capture')
        splits[row['split']].append((p, n))
    if not all(splits.values()):
        raise ValueError('train, val and report-only test groups required')
    return splits, native


def read_rows(folder, n, g, native, kv):
    def read(key, shape):
        ext, dtype = ('bf16', '<u2') if not native else (('f16', '<f2') if key == 'x' else ('f32', '<f4'))
        path = folder / f'{key}_g{g}.{ext}'
        if path.stat().st_size != n * math.prod(shape) * np.dtype(dtype).itemsize:
            raise ValueError(f'incomplete capture {path}')
        x = np.fromfile(path, dtype).reshape(n, *shape)
        x = (x.astype('uint32') << 16).view('f') if not native else x.astype('f', copy=False)
        if not np.isfinite(x).all():
            raise ValueError(f'nonfinite {path}')
        return x
    x, q, k = read('x', (6656,)), read('q', (2, 16, 128)), read('k', (2, 128))
    if native:  # The native v2 dump is taken before cache quantization.
        if kv == 'int8':
            s = np.maximum(np.abs(k).max(-1, keepdims=True)/127, 2**-24).astype('f2').astype('f')
            k = np.rint(k/s).clip(-127, 127)*s
        else:
            k = k.astype('f2').astype('f')
    return x, q, k


def signed_pack(w, bits):
    z = w.reshape(len(w), -1, 64)
    peak = (1 << (bits-1))-1
    scale = np.maximum(np.abs(z).max(-1)/peak, 2**-24).astype('<f2')
    if not np.isfinite(scale).all():
        raise ValueError('invalid group scale')
    codes = np.rint(z / scale[..., None].astype('f')).clip(-peak, peak).astype('i1')
    if bits == 4:
        c = codes.view('u1')
        codes = (c[..., ::2] & 15) | (c[..., 1::2] << 4)
    return codes, scale


def signed_unpack(pair):
    q, s = pair
    if q.dtype == np.uint8:
        q = ((np.stack((q & 15, q >> 4), -1).astype('i1') ^ 8) - 8).reshape(*s.shape, 64)
    return (q*s.astype('f')[..., None]).reshape(len(s), -1)


class Adapter:
    def __init__(self, args):
        self.bxd = None
        if args.model == 'nvfp4':
            sys.path.insert(0, str(args.bxd_tools.resolve(strict=True)))
            import fit_gsa_nvfp4_native as codec
            self.bxd = codec
            self.hdr, self.old = codec.read_gsa4_adapter(args.base_gsa4)
            if self.hdr['global_layer_ids'] != LAYERS or self.hdr['lookahead_offset'] != 2 or self.hdr['lookahead_rank'] != RANK:
                raise ValueError('wrong GSA4 geometry')
        else:
            self.v2, self.v3 = load_file(args.v2), load_file(args.v3)

    def base(self, g):
        if self.bxd:
            b = self.old[g]
            return (b['p_q'], b['w_k'], (b['w_down_bytes'], b['w_down_scale2']),
                    (b['w_up_bytes'], b['w_up_scale2']))
        prefix = f'muse_glimmer15.g{LAYERS[g]:02}.'
        def pair(name):
            key = prefix+'lookahead_g2.'+name
            return self.v3[key+'.data'], self.v3[key+'.scale']
        return self.v2[prefix+'indexer.p_q'], self.v2[prefix+'indexer.w_k'], pair('w_down'), pair('w_up')

    def pack(self, w, down):
        if self.bxd:
            return self.bxd.checked_quant(w)[:2]
        return signed_pack(w, 4 if down else 8)

    def unpack(self, pair, down):
        shape = (RANK, 6656) if down else (2048, RANK)
        if self.bxd:
            return self.bxd.dequantize_ggml_nvfp4(pair[0], *shape, pair[1])
        return signed_unpack(pair).reshape(shape)

    def write(self, out, layers):
        if self.bxd:
            packed = [dict(b, p_q=p, w_k=k, w_down_bytes=d[0], w_down_scale2=d[1],
                           w_up_bytes=u[0], w_up_scale2=u[1])
                      for b, (p, k, d, u) in zip(self.old, layers, strict=True)]
            target = out / 'glimmer15_nvfp4.gsa4'
            self.bxd.write_gsa4_adapter(target, self.hdr, packed)
            h, replay = self.bxd.read_gsa4_adapter(target)
            if h != self.hdr or any(not np.array_equal(b[key], a[key]) for a, b in zip(packed, replay, strict=True) for key in a):
                raise ValueError('GSA4 readback failed')
            return [target]
        idx, rrr = {}, {}
        for lid, (p, k, d, u) in zip(LAYERS, layers, strict=True):
            pref = f'muse_glimmer15.g{lid:02}.'
            idx[pref+'indexer.p_q'], idx[pref+'indexer.w_k'] = p, k
            norm = pref+'indexer.wo_head_norms'
            idx[norm] = self.v2[norm]
            for name, pair in [('w_down', d), ('w_up', u)]:
                key = pref+'lookahead_g2.'+name
                rrr[key+'.data'], rrr[key+'.scale'] = pair
        paths = []
        for name, tensors in [('indexer', idx), ('rrr', rrr)]:
            path = out / (name+'.safetensors')
            save_file({k: np.ascontiguousarray(v) for k, v in tensors.items()}, path)
            readback = load_file(path)
            if any(not np.array_equal(v, readback[k]) for k, v in tensors.items()):
                raise ValueError('safetensors readback failed')
            paths.append(path)
        return paths


def roots(c):
    # Regularize both metrics before inversion to control amplification.
    d = len(c)
    c = .98*c + .02*(c.trace()/d)*np.eye(d)
    s, u = np.linalg.eigh(c)
    if s.min() <= 0:
        raise ValueError('degenerate metric')
    return (u*np.sqrt(s)) @ u.T, (u/np.sqrt(s)) @ u.T


def joint(q, k, rank=64):
    # Center keys only. A constant per-query offset has no effect on softmax.
    q = q.reshape(-1, q.shape[-1]).astype('d')
    k = k.astype('d') - k.mean(0, dtype='d')
    a, ai = roots(q.T @ q / len(q))
    b, bi = roots(k.T @ k / len(k))
    u, s, vh = np.linalg.svd(a @ b, full_matrices=False)
    return (ai @ u[:, :rank])*np.sqrt(s[:rank]), (bi @ vh[:rank].T)*np.sqrt(s[:rank])


def solve_ridge(x, y, rel):
    gram = x.T @ x
    gram.flat[::len(gram)+1] += rel * (gram.trace()/len(gram))
    return linalg.solve(gram, x.T @ y, assume_a='pos', overwrite_a=True, overwrite_b=True)


def rrr_down(x, y, rank=RANK):
    # Top right singular subspace of the ridge-augmented fitted responses.
    b = solve_ridge(x, y, .1)
    m = (x @ b).T @ y
    _, v = linalg.eigh((m + m.T)*.5, subset_by_index=(len(m)-rank, len(m)-1))
    return np.ascontiguousarray((b @ v[:, ::-1]).T)


def error(doc, pq, wk, down, up):
    # Direct full-D teacher and approximate causal attention scores. Score the
    # last 64 queries against earlier positions of the same document only.
    x, q, k = doc
    n = len(x)
    ix = np.arange(max(1, n-64), n)
    y = ((x[ix] @ down.T).astype('f2').astype('f') @ up.T).reshape(len(ix), 2, 16, 64)
    mask = np.arange(n)[None, :] < ix[:, None]
    mse = np.zeros(2)
    for o in range(2):
        teacher = q[ix, o] @ k[:, o].T
        key = k[:, o] @ wk[o].astype('f')
        for i, proposal in enumerate((q[ix, o] @ pq[o].astype('f'), y[:, o])):
            e = (teacher - proposal @ key.T) * mask[:, None, :]
            e -= (e.sum(-1) / ix[:, None])[..., None] * mask[:, None, :]
            mse[i] += np.sum(e*e, dtype='d') / (mask.sum()*32*128)
    if not np.isfinite(mse).all():
        raise ValueError('invalid held-out score')
    return mse


def compare(docs, adapter, candidate):
    pq, wk, d, u = candidate
    down, up = adapter.unpack(d, True), adapter.unpack(u, False)
    return np.array([error(doc, pq, wk, down, up) for doc in docs])


def select(scores):
    ref = scores['base']
    # Guard both direct prefill projection and G2. Fallback is the original
    # matched tuple, never V3 lookahead in a rotated key coordinate system.
    acceptable = [name for name, a in scores.items() if np.all(a <= 1.02*ref)
                  and a[:, 0].mean() <= ref[:, 0].mean()]
    return min(acceptable, key=lambda name: scores[name][:, 1].mean())


def fit_layer(load, adapter, g):
    p0, k0, d0, u0 = base = adapter.base(g)
    x, q, k = [np.concatenate(a) for a in zip(*load('train'))]
    p, w = map(np.stack, zip(*(joint(q[:, o], k[:, o]) for o in range(2))))
    p, w = p.astype('f2'), w.astype('f2')
    target = (q @ p.astype('f')).reshape(len(x), -1)
    del q, k
    down = adapter.pack(rrr_down(x, target), True)
    candidates = {'base': base}
    for name, d in [('joint_rrr', down), ('joint_fixed_down', d0)]:
        # Solve after down quantization and FP16 hidden rounding.
        z = (x @ adapter.unpack(d, True).T).astype('f2').astype('f')
        u = adapter.pack(solve_ridge(z, target, .001).T, False)
        candidates[name] = p, w, d, u
    del x, target
    val = load('val')
    scores = {key: compare(val, adapter, item) for key, item in candidates.items()}
    winner = select(scores)
    test = load('test')
    record = dict(layer=LAYERS[g], selected=winner,
                  val={key: v.tolist() for key, v in scores.items()},
                  test={key: compare(test, adapter, candidates[key]).tolist()
                        for key in dict.fromkeys(['base', winner])})
    return candidates[winner], record


def fit(args):
    splits, native = read_plan(args.manifest, args.model, args.kv, args.model_sha)
    if sum(n for _, n in splits['train']) < RANK:
        raise ValueError('insufficient rows for requested rank')
    adapter = Adapter(args)
    args.out.mkdir(parents=True, exist_ok=False)
    layers, results = [], []
    for g, lid in enumerate(LAYERS):
        start = time.monotonic()
        def load(split):
            return [read_rows(path, n, g, native, args.kv) for path, n in splits[split]]
        item, rec = fit_layer(load, adapter, g)
        layers.append(item)
        results.append(rec)
        print(f'L{lid:02}', rec['selected'], round(time.monotonic()-start, 2), 's', flush=True)
    paths = adapter.write(args.out, layers)
    def rmse(selected):
        return np.sqrt(np.mean([r['test'][r['selected'] if selected else 'base'] for r in results], axis=(0, 1))).tolist()
    summary = dict(model=args.model, kv=args.kv, source='bxd-gsa-native-v2' if native else 'torch-emulated',
                   manifest_sha256=digest(args.manifest), model_sha=args.model_sha,
                   reference_sha256=[digest(p) for p in ([args.base_gsa4] if native or adapter.bxd else [args.v2, args.v3])],
                   rows={s: sum(n for _, n in v) for s, v in splits.items()},
                   metric='document/layer mean centered causal score MSE, square root; [direct, G2]',
                   base=rmse(False), fitted=rmse(True), outputs={p.name:digest(p) for p in paths})
    print(json.dumps(summary), flush=True)
    (args.out/'report.json').write_text(json.dumps(dict(summary=summary, layers=results), indent=2,
                                                  allow_nan=False), encoding='utf8')


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--model', choices=['int4', 'nvfp4'], required=True)
    parser.add_argument('--kv', choices=['fp16', 'int8'], required=True)
    parser.add_argument('--manifest', type=Path, required=True)
    parser.add_argument('--out', type=Path, required=True)
    parser.add_argument('--v2', type=Path)
    parser.add_argument('--v3', type=Path)
    parser.add_argument('--base-gsa4', type=Path)
    parser.add_argument('--bxd-tools', type=Path, default=Path('third_party/BlackwellXceed-Dense/tools/blackwell'))
    parser.add_argument('--model-sha')
    args = parser.parse_args()
    if args.model == 'int4' and (not args.v2 or not args.v3):
        parser.error('INT4 requires --v2 and --v3')
    if args.model == 'nvfp4' and not args.base_gsa4:
        parser.error('NVFP4 requires --base-gsa4')
    fit(args)
