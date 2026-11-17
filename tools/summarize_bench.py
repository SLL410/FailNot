#!/usr/bin/env python3
"""Summarize raw trials without substituting benchmark acceptance thresholds."""
import argparse
import json
import math
from pathlib import Path
import statistics


def percentile(values, p):
    if not values:
        return None
    values = sorted(values)
    rank = (len(values)-1)*p
    lo, hi = math.floor(rank), math.ceil(rank)
    return values[lo] + (values[hi]-values[lo])*(rank-lo)


def summarize(path):
    rows = [json.loads(line) for line in Path(path).read_text().splitlines() if line.strip()]
    meta = next((r for r in rows if r['kind']=='engine_benchmark_metadata'), None)
    trials = [r for r in rows if r['kind']=='engine_trial']
    failures = [r for r in rows if r['kind']=='engine_benchmark_failure']
    if not meta or len(trials)!=5 or failures:
        raise ValueError(f'{path}: missing metadata, five trials, or recorded failure')
    throughput = [t['aggregate_decode_tokens_per_second'] for t in trials]
    prefill = [t['prefill_tokens_per_second'] for t in trials]
    itls = [x for t in trials for s in t['sessions'] for x in s['itl_seconds']]
    if not all(math.isfinite(x) and x >= 0 for x in throughput+prefill+itls):
        raise ValueError('Nonfinite/negative timing')
    for t in trials:
        if t['actual_timed_decode_tokens'] != sum(s['actual_decode_tokens'] for s in t['sessions']):
            raise ValueError('Inconsistent aggregate count')
    acceptance_workload = (meta['prompt_tokens_per_session'] == 10000 and
                           meta['requested_decode_steps_per_session'] == 10000 and
                           meta['resident_sessions'] in (1, 2))
    decode_target = 200 if meta['resident_sessions'] == 1 else 350
    decode_gate = ('PASS' if statistics.median(throughput) >= decode_target else 'FAIL') if acceptance_workload else 'NOT_RUN'
    prefill_gate = ('PASS' if statistics.median(prefill) >= 4000 else 'FAIL') if acceptance_workload else 'NOT_RUN'
    return {'source': str(path), 'backend': meta['backend'], 'concurrency': meta['resident_sessions'],
            'prefill_backend':meta.get('prefill_backend','sequential'),
            'prefill_passes':meta.get('prefill_passes'),
            'native_prefill_chunk':meta.get('native_prefill_chunk'),
            'kv_format':meta.get('kv_format','f16'),
            'decode_graph':meta.get('decode_graph',False),
            'fast_attention':meta.get('fast_attention',False),
            'parallel_ffn':meta.get('parallel_ffn',False),
            'fused_ffn_dag':meta.get('fused_ffn_dag',False),
            'repack_global_output':meta.get('repack_global_output',False),
            'local_attention_splits':meta.get('local_attention_splits',16),
            'global_attention_splits':meta.get('global_attention_splits',32),
            'rows_per_wave':meta.get('rows_per_wave',1),
            'prompt_tokens': meta['prompt_tokens_per_session'], 'decode_steps': meta['requested_decode_steps_per_session'],
            'context': meta['context'], 'execution': meta['execution'], 'eos_suppressed': meta['eos_suppressed'],
            'decode_tokens_s': {'median':statistics.median(throughput), 'minimum':min(throughput),
                               'stddev':statistics.pstdev(throughput), 'samples':throughput},
            'prefill_tokens_s': {'median':statistics.median(prefill), 'minimum':min(prefill),
                                'stddev':statistics.pstdev(prefill), 'samples':prefill},
            'host_completion_interval_ms': {'p50':1000*percentile(itls,.50) if itls else None,
                                             'p95':1000*percentile(itls,.95) if itls else None,
                                             'p99':1000*percentile(itls,.99) if itls else None},
            'speed_acceptance':('PASS' if decode_gate == prefill_gate == 'PASS' else 'FAIL') if acceptance_workload else 'NOT_RUN',
            'decode_speed_target':decode_gate, 'prefill_speed_target':prefill_gate,
            'acceptance_scope':'P10000/G10000 median numeric rates only; quality/capacity independent',
            'translation_quality':'NOT_RUN',
            'model_sha256':meta['model_sha256'], 'sources_hash':meta['sources_hash_user_supplied']}


if __name__ == '__main__':
    parser=argparse.ArgumentParser()
    parser.add_argument('files', nargs='+')
    args=parser.parse_args()
    print(json.dumps([summarize(p) for p in args.files], indent=2, allow_nan=False))
