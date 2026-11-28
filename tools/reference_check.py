#!/usr/bin/env python3
"""Test-only FP32 Gemma4 oracle; no production engine or AutoModel imports.

Independent equations: google-deepmind/gemma at
9e1f74131ba9d45e5fe6ae7bb3941d9f2abb39c3, gemma/gm/nn/gemma4/
_modules.py, _moe.py, _layers.py. GGUF layout/conversion cross-check:
ggml-org/llama.cpp at 9214bdb554544c35e4a9e2c2e8b75d8cfee330ab,
src/models/gemma4.cpp, conversion/gemma.py, ggml/src/ggml-quants.c.
Equations are manually implemented, not imported from either runtime.

Dump contract: token_N/layer_L.f32 is post-layer-output-scale hidden [2816];
token_N/raw_logits.f32 is final normalized logits before softcap [262144];
token_N/logits.f32 is after softcap [262144]. All raw
files are little-endian FP32, N is zero-based position, L is zero-based layer.
Native process must exit before reference execution. FP32 KV is the oracle;
production lower precision caches must meet the predeclared tolerances.
--kv-dtype float16 is a separately labeled cache-boundary diagnostic.
final_hidden.f32 is the post-output-norm LM-head input; compared when native
provides final_hidden.f32 or its hidden.f32 alias (one is required). Top-k overlap is diagnostic only.
"""
import argparse
from datetime import datetime, timezone
import time
import hashlib
import json
import math
import os
from pathlib import Path
import subprocess
import sys

import numpy as np

GOOGLE_REV = '9e1f74131ba9d45e5fe6ae7bb3941d9f2abb39c3'
GGML_REV = '9214bdb554544c35e4a9e2c2e8b75d8cfee330ab'


def decode_q4_0(raw):
    """Canonical 32 lanes: sixteen low nibbles followed by sixteen high ones."""
    b = np.asarray(raw, dtype=np.uint8).reshape(-1, 18)
    d = b[:, :2].copy().view('<f2').reshape(-1, 1).astype(np.float32)
    q = b[:, 2:]
    lanes = np.concatenate((q & 15, q >> 4), axis=1).astype(np.float32) - 8
    return (d * lanes).reshape(-1)


def compare_arrays(reference, actual, atol=1e-3, rtol=1e-3, topk=10):
    """Pass iff every finite element satisfies abs(a-r) <= atol+rtol*abs(r)."""
    if not math.isfinite(atol) or not math.isfinite(rtol) or min(atol, rtol) < 0:
        raise ValueError('Tolerances must be finite and nonnegative')
    if topk < 1:
        raise ValueError('topk must be positive')
    r, a = np.asarray(reference), np.asarray(actual)
    result = {'reference_shape': list(r.shape), 'actual_shape': list(a.shape),
              'atol': atol, 'rtol': rtol,
              'reference_nan': int(np.isnan(r).sum()), 'actual_nan': int(np.isnan(a).sum()),
              'reference_inf': int(np.isinf(r).sum()), 'actual_inf': int(np.isinf(a).sum()),
              'pass': False}
    if r.shape != a.shape or not r.size:
        result['error'] = 'shape mismatch or empty tensor'
        return result
    r, a = r.astype(np.float64).ravel(), a.astype(np.float64).ravel()
    finite = np.isfinite(r) & np.isfinite(a)
    if finite.any():
        diff = np.abs(a[finite] - r[finite])
        relative = diff / np.maximum(np.abs(r[finite]), np.finfo(np.float32).tiny)
        result.update(max_abs=float(diff.max()), max_rel=float(relative.max()),
                      rmse=float(np.sqrt(np.mean(diff**2))),
                      failed_elements=int((diff > atol + rtol * np.abs(r[finite])).sum()))
    else:
        result['failed_elements'] = 0
    result['nonfinite_elements'] = int((~finite).sum())
    result['pass'] = bool(finite.all() and result['failed_elements'] == 0)
    if finite.all():
        # Stable ties use lowest vocabulary ID; top-k is diagnostic, not a gate.
        k = min(topk, r.size)
        ri, ai = np.argsort(-r, kind='stable')[:k], np.argsort(-a, kind='stable')[:k]
        result.update(reference_topk=ri.tolist(), actual_topk=ai.tolist(),
                      topk_overlap=len(set(ri) & set(ai)), top1_match=bool(ri[0] == ai[0]))
    return result


class Checkpoint:
    """Validate the report against native GgufReader before mmap payload reads."""
    def __init__(self, checkpoint, header, inspector):
        self.path = Path(checkpoint).resolve()
        self.report = json.loads(Path(header).read_text())
        native = json.loads(subprocess.check_output([str(Path(inspector).resolve()), str(self.path)]))
        if self.path.stat().st_size != self.report['file_bytes'] or native['file_bytes'] != self.report['file_bytes']:
            raise ValueError('Checkpoint size disagrees with header/native reader')
        self.data_offset = native['data_offset']
        if self.data_offset != 15822464:
            raise ValueError('Unexpected checkpoint data_offset')
        self.tensors = {t['name']: t for t in self.report['tensors']}
        nt = {t['name']: t for t in native['tensors']}
        if set(nt) != set(self.tensors):
            raise ValueError('Native/header tensor inventory mismatch')
        for name, t in self.tensors.items():
            n = nt[name]
            count = math.prod(t['dims'])
            size = count * 4 if t['type'] == 0 else count // 32 * 18
            if t['type'] not in (0, 2) or (t['type'] == 2 and t['dims'][0] % 32):
                raise ValueError('Unsupported dtype/block dimension: ' + name)
            if (n['shape'], n['type_id'], n['offset'], n['bytes']) != (t['dims'], t['type'], t['offset'], size):
                raise ValueError('Native/header descriptor mismatch: ' + name)
        self.raw = np.memmap(self.path, dtype=np.uint8, mode='r')
        self.metadata = self.report['metadata']

    def load(self, name, expert=None, rows=None):
        t = self.tensors[name]
        shape = tuple(reversed(t['dims']))
        offset = self.data_offset + t['offset']
        if expert is not None:
            if len(shape) != 3 or not 0 <= expert < shape[0]:
                raise ValueError('Invalid expert slice')
            shape = shape[1:]
            count = math.prod(shape)
            offset += expert * (count * 4 if t['type'] == 0 else count // 32 * 18)
        if rows is not None:
            start, stop = rows
            if len(shape) != 2 or not 0 <= start < stop <= shape[0]:
                raise ValueError('Invalid row slice')
            stride = shape[1] * 4 if t['type'] == 0 else shape[1] // 32 * 18
            offset += start * stride
            shape = (stop - start, shape[1])
        count = math.prod(shape)
        if t['type'] == 0:
            return self.raw[offset:offset + count * 4].view('<f4').copy().reshape(shape)
        return decode_q4_0(self.raw[offset:offset + count // 32 * 18]).reshape(shape)


def rms(x, weight=None, eps=1e-6):
    import torch
    y = x * torch.rsqrt(x.square().mean(dim=-1, keepdim=True) + eps)
    return y if weight is None else y * weight


def rope(x, positions, base, factors=None):
    import torch
    half = x.shape[-1] // 2
    inv = base ** (-torch.arange(half, device=x.device, dtype=torch.float32) * 2 / x.shape[-1])
    if factors is not None:
        inv = inv / factors
    angles = positions[:, None, None] * inv[None, None, :]
    a, b = x[..., :half], x[..., half:]
    return torch.cat((a * angles.cos() - b * angles.sin(), b * angles.cos() + a * angles.sin()), dim=-1)


def token_rms(x, weight=None, eps=1e-6):
    import torch
    # Pin the reduction shape to the original two-token GPU reference, including
    # the head dimension. Changing the row count can change the FP32 sum tree.
    return torch.cat([rms(torch.cat((row, row)), weight, eps)[:1] for row in x.split(1)])


def forward(cp, tokens, output, device, kv_dtype="float32", diagnostic_native_kv=None,
            rms_schedule=None):
    import torch
    import torch.nn.functional as F
    torch.backends.cuda.matmul.allow_tf32 = False
    torch.set_float32_matmul_precision('highest')
    m = cp.metadata
    schedule = rms_schedule or ('fixed-token' if kv_dtype == 'float16' else 'whole-prompt')
    normalize = {'fixed-token': token_rms, 'whole-prompt': rms}[schedule]
    if m['gemma4.attention.shared_kv_layers'] or m['gemma4.embedding_length_per_layer_input']:
        raise ValueError('Shared KV/PLE unsupported by this checkpoint-specific oracle')
    def w(name, **kw):
        return torch.from_numpy(cp.load(name, **kw)).to(device)
    def linear(x, name, **kw):
        return F.linear(x, w(name, **kw))
    def norm(x, name):
        return normalize(x, w(name), m['gemma4.attention.layer_norm_rms_epsilon'])
    def gelu(x):
        # Explicit tanh-GELU equation; no activation runtime from another engine.
        return .5 * x * (1 + torch.tanh(math.sqrt(2 / math.pi) * (x + .044715 * x**3)))
    hidden = m['gemma4.embedding_length']
    vocab = cp.tensors['token_embd.weight']['dims'][1]
    if not 1 <= len(tokens) <= 8 or any(t < 0 or t >= vocab for t in tokens):
        raise ValueError('Reference accepts one to eight in-vocabulary text token IDs')
    x = torch.cat([w('token_embd.weight', rows=(t, t+1)) for t in tokens]) * math.sqrt(hidden)
    pos = torch.arange(len(tokens), device=device, dtype=torch.float32)
    factors = w('rope_freqs.weight')
    expected = torch.cat((torch.ones(64, device=device), torch.full((192,), 1e30, device=device)))
    if not torch.equal(factors, expected):
        raise ValueError('Unexpected proportional RoPE factors')
    def dump(name, values):
        values = values.detach().cpu().numpy().astype('<f4')
        if not np.isfinite(values).all():
            raise FloatingPointError('Nonfinite reference: ' + name)
        for t, row in enumerate(values):
            folder = output / f'token_{t}'
            folder.mkdir(parents=True, exist_ok=True)
            row.tofile(folder / (name + '.f32'))
    with torch.no_grad():
        for layer in range(m['gemma4.block_count']):
            p = f'blk.{layer}.'
            local = m['gemma4.attention.sliding_window_pattern'][layer]
            hd = m['gemma4.attention.key_length_swa' if local else 'gemma4.attention.key_length']
            kv = m['gemma4.attention.head_count_kv'][layer]
            nh = m['gemma4.attention.head_count']
            a = norm(x, p+'attn_norm.weight')
            q = norm(linear(a, p+'attn_q.weight').reshape(-1, nh, hd), p+'attn_q_norm.weight')
            k0 = linear(a, p+'attn_k.weight').reshape(-1, kv, hd)
            v0 = linear(a, p+'attn_v.weight').reshape(-1, kv, hd) if local else k0
            v = normalize(v0)
            k = norm(k0, p+'attn_k_norm.weight')
            base = m['gemma4.rope.freq_base_swa' if local else 'gemma4.rope.freq_base']
            q, k = rope(q, pos, base, None if local else factors), rope(k, pos, base, None if local else factors)
            dump(f'query_layer_{layer}', q)
            dump(f'key_layer_{layer}', k)
            dump(f'value_layer_{layer}', v)
            # An explicitly labelled intervention isolates cache rounding from
            # the rest of the forward. It is never an independent accuracy pass.
            if diagnostic_native_kv is not None:
                def native_cache(kind, expected):
                    values = []
                    for t in range(len(tokens)):
                        path = diagnostic_native_kv / f'token_{t}/{kind}_layer_{layer}.f32'
                        raw = np.fromfile(path, dtype='<f4')
                        if path.stat().st_size != kv*hd*4 or not np.isfinite(raw).all():
                            raise ValueError('Invalid diagnostic cache dump: '+str(path))
                        values.append(raw.reshape(kv, hd))
                    return torch.from_numpy(np.stack(values)).to(expected.device)
                k, v = native_cache('key', k), native_cache('value', v)
            # Independently model the declared storage boundary, after K RoPE / V norm.
            if kv_dtype == 'float16':
                k, v = k.half().float(), v.half().float()
            k, v = k.repeat_interleave(nh//kv, dim=1), v.repeat_interleave(nh//kv, dim=1)
            scores = torch.einsum('thd,shd->hts', q, k)
            mask = pos[None, :] <= pos[:, None]
            if local:
                mask &= pos[None, :] > pos[:, None] - m['gemma4.attention.sliding_window']
            probs = scores.masked_fill(~mask[None], -float('inf')).softmax(-1)
            attention = torch.einsum('hts,shd->thd', probs, v).reshape(len(tokens), -1)
            dump(f'attention_layer_{layer}', attention)
            r = x + norm(linear(attention, p+'attn_output.weight'), p+'post_attention_norm.weight')
            d = norm(r, p+'ffn_norm.weight')
            dense = linear(gelu(linear(d, p+'ffn_gate.weight')) * linear(d, p+'ffn_up.weight'), p+'ffn_down.weight')
            dense = norm(dense, p+'post_ffw_norm_1.weight')
            expert_input = norm(r, p+'pre_ffw_norm_2.weight')
            router = linear(normalize(r) / math.sqrt(hidden) * w(p+'ffn_gate_inp.scale'), p+'ffn_gate_inp.weight')
            # Stable descending order fixes router ties to ascending expert ID.
            ids = router.argsort(dim=-1, descending=True, stable=True)[:, :m['gemma4.expert_used_count']]
            weights = router.softmax(-1).gather(-1, ids)
            weights = weights / weights.sum(-1, keepdim=True)
            scales = w(p+'ffn_down_exps.scale')
            # Record both probabilities and independently scaled combine weights.
            ordering = router.argsort(dim=-1, descending=True, stable=True)
            sorted_logits = router.gather(-1, ordering)
            for t in range(len(tokens)):
                folder = output / f'token_{t}'
                folder.mkdir(parents=True, exist_ok=True)
                ids[t].cpu().numpy().astype('<i4').tofile(folder / f'router_ids_layer_{layer}.i32')
                weights[t].cpu().numpy().astype('<f4').tofile(folder / f'router_weights_layer_{layer}.f32')
                router[t].cpu().numpy().astype('<f4').tofile(folder / f'router_logits_layer_{layer}.f32')
                (weights[t] * scales[ids[t]]).cpu().numpy().astype('<f4').tofile(
                    folder / f'router_scaled_weights_layer_{layer}.f32')
                margin = float((sorted_logits[t, 7] - sorted_logits[t, 8]).cpu())
                (folder / f'layer_{layer}.routing.json').write_text(json.dumps({
                    'top8_minus_top9_logit': margin,
                    'tie_policy': 'descending logits, ascending expert ID',
                    'weights': 'selected probabilities renormalized before expert scales'})+'\n')
            moe = torch.zeros_like(r)
            for t in range(len(tokens)):
                for j, e in enumerate(ids[t].tolist()):
                    gu = linear(expert_input[t], p+'ffn_gate_up_exps.weight', expert=e)
                    gate, up = gu.chunk(2, dim=-1)
                    z = linear(gelu(gate) * up, p+'ffn_down_exps.weight', expert=e)
                    moe[t] += (z * scales[e]) * weights[t, j]
            x = (r + norm(dense + norm(moe, p+'post_ffw_norm_2.weight'), p+'post_ffw_norm.weight')) * w(p+'layer_output_scale.weight')
            dump(f'layer_{layer}', x)
            print(f'completed layer {layer}', file=sys.stderr, flush=True)
        x = norm(x, 'output_norm.weight')
        dump('final_hidden', x)
        # Chunk the tied embedding output to avoid a whole-model FP32 expansion.
        logits = torch.empty((len(tokens), vocab), device=device)
        for start in range(0, vocab, 4096):
            stop = min(start+4096, vocab)
            logits[:, start:stop] = linear(x, 'token_embd.weight', rows=(start, stop))
        cap = m['gemma4.final_logit_softcapping']
        dump('raw_logits', logits)
        dump('logits', cap * torch.tanh(logits / cap))


def compare_dumps(reference, native, tokens, layers, hidden, vocab, atol, rtol, topk,
                  native_layout='all-token-heads'):
    if native_layout not in ('all-token-heads', 'last-token-heads'):
        raise ValueError('Unknown native dump layout: '+native_layout)
    if not tokens or min(layers, hidden, vocab) <= 0:
        raise ValueError('Dump comparison requires tokens and positive tensor dimensions')
    checks = {}
    for t in range(len(tokens)):
        require_heads = native_layout == 'all-token-heads' or t == len(tokens)-1
        names = [(f'layer_{l}', hidden) for l in range(layers)]
        # Chunked prefill omits nonfinal heads; compare any it does provide.
        names.extend((name, vocab) for name in ('raw_logits', 'logits')
                     if require_heads or (native / f'token_{t}/{name}.f32').exists())
        hidden_names = [name for name in ('final_hidden', 'hidden')
                        if (native / f'token_{t}/{name}.f32').exists()]
        names.extend((name, hidden) for name in (hidden_names or (['final_hidden'] if require_heads else [])))
        for name, size in names:
            key = f'token_{t}/{name}.f32'
            reference_key = f'token_{t}/final_hidden.f32' if name == 'hidden' else key
            try:
                if (reference/reference_key).stat().st_size != size*4 or (native/key).stat().st_size != size*4:
                    raise ValueError(f'Expected exactly {size*4} bytes')
                r = np.fromfile(reference/reference_key, dtype='<f4')
                a = np.fromfile(native/key, dtype='<f4')
                if r.size != size or a.size != size:
                    raise ValueError(f'Expected {size} FP32 elements')
                checks[key] = compare_arrays(r, a, atol, rtol, topk)
                checks[key]['reference_sha256'] = hashlib.sha256((reference/reference_key).read_bytes()).hexdigest()
                checks[key]['native_sha256'] = hashlib.sha256((native/key).read_bytes()).hexdigest()
            except (OSError, ValueError) as exc:
                checks[key] = {'pass': False, 'error': str(exc)}
    routing = {}
    for t in range(len(tokens)):
        for layer in range(layers):
            key = f'token_{t}/router_ids_layer_{layer}.i32'
            if not (native/key).exists() or not (reference/key).exists():
                continue
            ri = np.fromfile(reference/key, dtype='<i4')
            ai = np.fromfile(native/key, dtype='<i4')
            routing[key] = {'reference_ids': ri.tolist(), 'native_ids': ai.tolist(),
                            'ordered_match': bool(np.array_equal(ri, ai)),
                            'selected_set_match': bool(ri.size == ai.size == 8 and set(ri) == set(ai))}
            for kind, size in (('logits', 128), ('weights', 8), ('scaled_weights', 8)):
                fkey = f'token_{t}/router_{kind}_layer_{layer}.f32'
                if (reference/fkey).exists() and (native/fkey).exists():
                    rv = np.fromfile(reference/fkey, dtype='<f4')
                    av = np.fromfile(native/fkey, dtype='<f4')
                    routing[key][kind] = compare_arrays(rv, av, atol, rtol, topk) if rv.size == av.size == size else {'pass': False, 'error': 'routing size mismatch'}
    return {'status': 'PASS' if all(c['pass'] for c in checks.values()) else 'FAIL',
            'native_layout': native_layout,
            'checks': checks, 'routing_status': 'AVAILABLE' if routing else 'NOT_RUN',
            'routing': routing}



def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--checkpoint', required=True)
    parser.add_argument('--header', default=str(Path(__file__).resolve().parents[1]/'reports/gguf-header.json'))
    parser.add_argument('--inspector', default=str(Path(__file__).resolve().parents[1]/'build/g4_inspect'))
    parser.add_argument('--tokens', default='2')
    parser.add_argument('--output', type=Path, required=True)
    parser.add_argument('--native', type=Path)
    parser.add_argument('--native-layout', choices=['all-token-heads', 'last-token-heads'],
                        default='all-token-heads',
                        help='Require all layers at every token; require heads at every token (default) or only the last token')
    parser.add_argument('--compare-only', action='store_true')
    parser.add_argument('--rms-schedule', choices=['fixed-token', 'whole-prompt'],
                        help='RMS reduction schedule (default: fixed-token for new FP16 KV runs, whole-prompt for FP32)')
    parser.add_argument('--diagnostic-native-kv', type=Path,
                        help='Intervention only: inject native K/V before the declared cache rounding; cannot pass the independent numerical gate')
    parser.add_argument('--device', default='cuda')
    parser.add_argument('--kv-dtype', choices=['float32', 'float16'], default='float32',
                        help='Explicit reference cache storage boundary; FP32 remains the default oracle')
    parser.add_argument('--atol', type=float, default=1e-3)
    parser.add_argument('--rtol', type=float, default=1e-3)
    parser.add_argument('--topk', type=int, default=10)
    args = parser.parse_args()
    compare_arrays([0.], [0.], args.atol, args.rtol, args.topk)
    tokens = [int(t) for t in args.tokens.split(',')]
    cp = Checkpoint(args.checkpoint, args.header, args.inspector)
    args.output.mkdir(parents=True, exist_ok=True)
    manifest = {'schema_version': 1, 'tokens': tokens, 'google_revision': GOOGLE_REV,
                'ggml_revision': GGML_REV, 'header_sha256': hashlib.sha256(Path(args.header).read_bytes()).hexdigest(),
                'inspector_sha256': hashlib.sha256(Path(args.inspector).read_bytes()).hexdigest(),
                'checkpoint': str(cp.path), 'checkpoint_bytes': cp.path.stat().st_size,
                'data_offset': cp.data_offset, 'precision': 'FP32 weights/activations', 'kv_dtype': args.kv_dtype,
                'thresholds': {'atol': args.atol, 'rtol': args.rtol, 'topk': args.topk},
                'reference_forward': 'NOT_RUN', 'numerical_gate': {'status': 'NOT_RUN'},
                'translation_quality': 'NOT_RUN',
                'diagnostic_native_kv': str(args.diagnostic_native_kv.resolve()) if args.diagnostic_native_kv else None,
                'independent_reference': args.diagnostic_native_kv is None}
    manifest_path = args.output/'reference_report.json'
    default_schedule = 'fixed-token' if args.kv_dtype == 'float16' else 'whole-prompt'
    if manifest_path.exists():
        old = json.loads(manifest_path.read_text())
        stored_schedule = old.get('rms_schedule', 'whole-prompt')
        schedule = args.rms_schedule or (stored_schedule if args.compare_only else default_schedule)
        if schedule != stored_schedule:
            raise ValueError('Reference RMS schedule mismatch; use a separate output directory')
    else:
        schedule = args.rms_schedule or default_schedule
    manifest['rms_schedule'] = schedule
    def timestamp():
        return datetime.now(timezone.utc).isoformat()
    if args.compare_only:
        old = json.loads(manifest_path.read_text())
        for key in ('tokens', 'header_sha256', 'checkpoint', 'checkpoint_bytes', 'data_offset', 'thresholds', 'kv_dtype'):
            if old[key] != manifest[key]:
                raise ValueError('Reference manifest mismatch: '+key)
        if old.get('diagnostic_native_kv') != manifest['diagnostic_native_kv']:
            raise ValueError('Reference intervention mismatch')
        if old['reference_forward'] != 'PASS':
            raise ValueError('Reference forward has not completed')
        for key in ('torch_version', 'hip_version', 'device', 'forward_started_utc',
                    'forward_finished_utc', 'forward_seconds', 'source_sha256', 'matmul_precision',
                    'cuda_matmul_allow_tf32', 'environment'):
            if key in old:
                manifest[key] = old[key]
        manifest['reference_forward'] = old['reference_forward']
    else:
        # Persist chosen thresholds before any results or comparisons exist.
        manifest['source_sha256'] = hashlib.sha256(Path(__file__).read_bytes()).hexdigest()
        manifest['forward_started_utc'] = timestamp()
        started = time.monotonic()
        manifest_path.write_text(json.dumps(manifest, indent=2)+'\n')
        import torch
        manifest.update(torch_version=torch.__version__, hip_version=torch.version.hip,
                        device=str(args.device),
                        matmul_precision=torch.get_float32_matmul_precision(),
                        cuda_matmul_allow_tf32=False,
                        environment={k: os.environ.get(k) for k in (
                            'HIP_VISIBLE_DEVICES', 'ROCR_VISIBLE_DEVICES', 'HSA_OVERRIDE_GFX_VERSION',
                            'TORCH_BLAS_PREFER_HIPBLASLT', 'ROCBLAS_USE_HIPBLASLT',
                            'NVIDIA_TF32_OVERRIDE')})
        try:
            forward(cp, tokens, args.output, args.device, args.kv_dtype, args.diagnostic_native_kv, schedule)
        except Exception as exc:
            manifest['reference_forward'] = 'FAIL'
            manifest['error'] = str(exc)
            manifest_path.write_text(json.dumps(manifest, indent=2)+'\n')
            raise
        manifest['matmul_precision'] = torch.get_float32_matmul_precision()
        manifest['cuda_matmul_allow_tf32'] = torch.backends.cuda.matmul.allow_tf32
        manifest['reference_forward'] = 'PASS'
        manifest['forward_finished_utc'] = timestamp()
        manifest['forward_seconds'] = time.monotonic() - started
    if args.native:
        manifest['native_dump_directory'] = str(args.native.resolve())
        manifest['comparison_started_utc'] = timestamp()
        m = cp.metadata
        manifest['numerical_gate'] = compare_dumps(args.output, args.native, tokens,
            m['gemma4.block_count'], m['gemma4.embedding_length'],
            cp.tensors['token_embd.weight']['dims'][1], args.atol, args.rtol, args.topk,
            native_layout=args.native_layout)
        manifest['comparison_finished_utc'] = timestamp()
        if args.diagnostic_native_kv:
            manifest['intervention_comparison'] = manifest.pop('numerical_gate')
            manifest['numerical_gate'] = {'status': 'NOT_RUN', 'reason': 'Native KV injection is a diagnostic intervention, not an independent reference'}
    manifest_path.write_text(json.dumps(manifest, indent=2, allow_nan=False)+'\n')
    print(json.dumps({k: v for k, v in manifest.items() if k != 'numerical_gate'}))
    print('numerical_gate:', manifest['numerical_gate']['status'])
    return 1 if manifest['numerical_gate']['status'] == 'FAIL' else 0


if __name__ == '__main__':
    sys.exit(main())
