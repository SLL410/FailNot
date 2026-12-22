#!/usr/bin/env python3
"""Stream Glimmer 1.5 packed text weights and emulate dense prefill for G2/Q/K capture."""
import argparse
import csv
import hashlib
import json
import math
from pathlib import Path

import numpy as np
from safetensors import safe_open
import torch
import torch.nn.functional as F

GLOBAL = list(range(3, 52, 4))
E2M1 = [0., .5, 1., 1.5, 2., 3., 4., 6.]


def rms(x, eps=1e-5):
    x = x.float()
    return x * torch.rsqrt(x.square().mean(-1, keepdim=True) + eps)


def int8_rows(x):
    s = (x.abs().amax(-1, keepdim=True) / 127).clamp_min(2**-24).half().float()
    return (x / s).round().clamp(-127, 127) * s


def nv_activation(x, two_term):
    # Blackwell mode 1 uses a common row scale for both residual terms.
    gs = x.abs().amax(-1, keepdim=True).clamp_min(1e-30).unsqueeze(-1) / 1536
    blocks = x.unflatten(-1, (-1, 16))

    def term(a):
        d = a.abs().amax(-1, keepdim=True) / (6 * gs)
        step = torch.exp2(torch.floor(torch.log2(d.clamp_min(2**-6))) - 3)
        scale = (d / step).round() * step * gs
        z = a / scale.clamp_min(1e-35)
        unit = torch.where(z.abs() < 2, .5, torch.where(z.abs() < 4, 1., 2.))
        return (z / unit).round().mul_(unit).clamp_(-6, 6) * scale

    y = term(blocks)
    if two_term:
        y += term(blocks - y)
    return y.flatten(-2)


def unpack(packed, scale, offset=None, scale2=None):
    codes = torch.stack((packed & 15, packed >> 4), -1)
    if offset is not None:
        q = codes.reshape(*scale.shape, 256).float()
        return ((q + offset.float()[..., None]) * scale.float()[..., None]).flatten(-2).bfloat16()
    lut = torch.tensor(E2M1 + [-v for v in E2M1], device=packed.device)
    values = lut[codes.reshape(*scale.shape, 16).long()]
    return (values * (scale.float() * scale2)[..., None]).flatten(-2).half()


class Weights:
    def __init__(self, root, model, device):
        self.files = {}
        self.device = device
        self.model = model
        for p in sorted(root.glob('model-*.safetensors')):
            with safe_open(p, framework='pt') as f:
                for k in f.keys():
                    if k in self.files:
                        raise ValueError('duplicate tensor ' + k)
                    self.files[k] = p
        if not self.files:
            raise ValueError('no safetensors shards')

    def get(self, name, rows=None):
        with safe_open(self.files[name], framework='pt') as f:
            x = f.get_tensor(name)
            if rows is not None:
                x = x.view(torch.uint8)[rows].view(x.dtype)
            if x.dtype == torch.float8_e4m3fn:
                x = x.float()
            return x.to(self.device)

    def weight(self, name, rows=None):
        key = name + '.weight'
        scale = self.get(key + '_scale', rows)
        if self.model == 'int4':
            return unpack(self.get(key + '_packed', rows), scale, self.get(key + '_offset', rows))
        return unpack(self.get(key, rows), scale, scale2=self.get(key + '_scale_2').reshape(()))

    def linear(self, x, name):
        w = self.weight(name)
        return F.linear(x.to(w.dtype), w).float()

    def activation(self, x, attention):
        return int8_rows(x) if self.model == 'int4' else nv_activation(x, attention)


def rotate(x):
    t = torch.arange(x.shape[1], device=x.device, dtype=torch.float32)
    freq = 500000. ** (-torch.arange(64, device=x.device, dtype=torch.float32) / 64)
    phase = (t[:, None] * freq)[None, :, None, :]
    c, s = phase.cos(), phase.sin()
    a, b = x.chunk(2, -1)
    return torch.cat((a*c - b*s, b*c + a*s), -1)


def attention(q, k, v):
    # Keep documents independent. Every window is within SWA length.
    batch, n = q.shape[:2]
    q = q.reshape(batch, n, 2, 16, 128).transpose(1, 2).flatten(0, 1).transpose(1, 2)
    k, v = [a.transpose(1, 2).flatten(0, 1)[:, None] for a in (k, v)]
    out = []
    mask = torch.ones(n, n, device=q.device, dtype=torch.bool).triu_(1)
    for start in range(0, 2*batch, 4):
        ix = slice(start, start + 4)
        scores = q[ix] @ k[ix].transpose(-1, -2) / math.sqrt(128)
        out.append(scores.masked_fill_(mask, -torch.inf).softmax(-1) @ v[ix])
    return torch.cat(out).transpose(1, 2).reshape(batch, 2, n, 16, 128).transpose(1, 2).reshape(batch, n, 4096)


def read_inputs(root, length):
    with (root / 'roster.csv').open(encoding='utf-8-sig') as f:
        rows = [r for r in csv.DictReader(f) if r['partition'] == 'dev32']
    if len(rows) != 32 or len({r['context_group'] for r in rows}) != 32:
        raise ValueError('expected 32 distinct development groups')
    ids, shards = [], []
    for i, r in enumerate(rows):
        raw = (root / 'inputs44' / r['tape']).read_bytes()
        if hashlib.sha256(raw).hexdigest() != r['tape_sha256']:
            raise ValueError('invalid input digest')
        x = np.frombuffer(raw, '<u4')
        if len(x) < length or x.max() >= 202048:
            raise ValueError('invalid tape')
        start = (i % 4) * (len(x) - length) // 4
        ids.append(np.r_[x[:1], x[start+1:start+length]])
        shards.append(dict(path=f'doc{i:02}', domain=r['language'], source_group=r['context_group'],
                           split='train' if i < 24 else 'val' if i < 28 else 'test',
                           tape_sha256=r['tape_sha256'], start=start))
    return torch.tensor(np.stack(ids), dtype=torch.long), shards


def save_rows(paths, key, x):
    if not torch.isfinite(x).all().item():
        raise ValueError('non-finite ' + key)
    values = x.bfloat16().contiguous().view(torch.int16).cpu().numpy()
    for p, row in zip(paths, values, strict=True):
        with (p / (key + '.bf16')).open('xb') as f:
            row.tofile(f)


@torch.inference_mode()
def capture(args):
    if not 32 <= args.length <= 2048:
        raise ValueError('window must fit within SWA')
    ids, shards = read_inputs(args.inputs, args.length)
    weights = Weights(args.weights, args.model, args.device)
    args.out.mkdir(parents=True, exist_ok=False)
    paths = [args.out / r['path'] for r in shards]
    for path in paths:
        path.mkdir()
    base = 'model.language_model.'
    x = rms(weights.weight(base + 'embed_tokens', ids.flatten()).view(*ids.shape, -1))
    for layer in range(52):
        prefix = base + f'layers.{layer}.'
        if layer+2 in GLOBAL:
            w = weights.get(base + f'layers.{layer+2}.input_layernorm.weight').float()
            save_rows(paths, f'x_g{GLOBAL.index(layer+2)}', rms(x) * (1+w))
        a = prefix + 'self_attn.'
        u = weights.activation(rms(x) * (1 + weights.get(prefix+'input_layernorm.weight').float()), True)
        q = rms(weights.linear(u, a+'q_proj').unflatten(-1, (32, 128))) * 3.87
        k = rms(weights.linear(u, a+'k_proj').unflatten(-1, (2, 128)))
        v = weights.linear(u, a+'v_proj').unflatten(-1, (2, 128))
        if layer not in GLOBAL:
            q, k = rotate(q), rotate(k)
        if args.kv == 'int8':
            k, v = int8_rows(k), int8_rows(v)
        else:
            k, v = k.half().float(), v.half().float()
        if layer in GLOBAL:
            g = GLOBAL.index(layer)
            save_rows(paths, f'q_g{g}', q)
            save_rows(paths, f'k_g{g}', k)
        y = attention(q, k, v) * torch.sigmoid(weights.linear(u, a+'gate_proj'))
        y = weights.linear(weights.activation(y, True), a+'o_proj')
        x = x + rms(y, 1e-8) * (1 + weights.get(prefix+'post_attention_layernorm.weight').float())
        m = prefix + 'mlp.'
        u = weights.activation(rms(x) * (1 + weights.get(prefix+'pre_feedforward_layernorm.weight').float()), False)
        y = F.silu(weights.linear(u, m+'gate_proj')) * weights.linear(u, m+'up_proj')
        y = weights.linear(weights.activation(y, False), m+'down_proj')
        x = x + rms(y, 1e-8) * (1 + weights.get(prefix+'post_feedforward_layernorm.weight').float())
        print(f'L{layer:02} residual_rms={x.square().mean().sqrt().item():.5f}', flush=True)
        del q, k, v, y, u
    if not torch.isfinite(x).all().item():
        raise ValueError('non-finite final state')
    for p in paths:
        lines = [f'tokens={args.length}', f'attn_scale={128**-0.5}', f'kv_dtype={args.kv}',
                 'lookahead_offset=2', 'global_layer_ids=' + ','.join(map(str, GLOBAL))]
        (p/'meta.txt').write_text(chr(10).join(lines), encoding='utf8')
    meta = dict(shards=shards, model=args.model, kv=args.kv, source='torch-emulated',
                weights=args.weights.name, torch_version=torch.__version__, length=args.length)
    (args.out/'manifest.json').write_text(json.dumps(meta, indent=2), encoding='utf8')


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--model', choices=['int4', 'nvfp4'], required=True)
    parser.add_argument('--kv', choices=['int8', 'fp16'], required=True)
    parser.add_argument('--device', default='cuda')
    parser.add_argument('--length', type=int, default=512)
    for name in ['inputs', 'out', 'weights']:
        parser.add_argument('--' + name, type=Path, required=True)
    torch.set_num_threads(3)
    capture(parser.parse_args())
