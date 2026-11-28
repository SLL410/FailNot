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
    metadata = [r for r in rows if r['kind']=='engine_benchmark_metadata']
    meta = metadata[0] if len(metadata) == 1 else None
    cold_rows = [r for r in rows if r['kind']=='engine_cold_trial']
    trials = [r for r in rows if r['kind']=='engine_trial']
    failures = [r for r in rows if r['kind']=='engine_benchmark_failure']
    if not meta or len(trials)!=5 or failures:
        raise ValueError(f'{path}: missing metadata, five trials, or recorded failure')
    concurrency = meta['resident_sessions']
    prompt = meta['prompt_tokens_per_session']
    requested = meta['requested_decode_steps_per_session']
    if (type(concurrency) is not int or concurrency not in (1, 2, 3, 4) or
            type(prompt) is not int or prompt <= 0 or
            type(requested) is not int or requested < 0):
        raise ValueError('Invalid workload dimensions')
    if sorted(t['trial'] for t in trials) != [1, 2, 3, 4, 5]:
        raise ValueError('Expected five distinct trials numbered 1..5')
    throughput = [t['aggregate_decode_tokens_per_second'] for t in trials]
    prefill = [t['prefill_tokens_per_second'] for t in trials]
    itls = [x for t in trials for s in t['sessions'] for x in s['itl_seconds']]
    if not all(math.isfinite(x) and x >= 0 for x in throughput+prefill+itls):
        raise ValueError('Nonfinite/negative timing')
    decode_complete = True
    prefill_complete = True
    for t in trials:
        sessions = t['sessions']
        if (len(sessions) != concurrency or
                sorted(s['gpu_session'] for s in sessions) != list(range(concurrency))):
            raise ValueError('Missing or duplicate sessions')
        for s in sessions:
            count, prefilled = s['actual_decode_tokens'], s['prefilled_tokens']
            if (type(count) is not int or not 0 <= count <= requested or
                    type(prefilled) is not int or not 0 <= prefilled <= prompt):
                raise ValueError('Invalid session token count')
            if len(s['itl_seconds']) != count:
                raise ValueError('Inconsistent session completion intervals')
            if s['final_position'] != prefilled + count:
                raise ValueError('Inconsistent final position')
            decode_complete &= count == requested and prefilled == prompt
            prefill_complete &= prefilled == prompt
        if t['actual_timed_decode_tokens'] != sum(s['actual_decode_tokens'] for s in t['sessions']):
            raise ValueError('Inconsistent aggregate count')
        if t['prefill_new_nonpadding_tokens'] != sum(s['prefilled_tokens'] for s in sessions):
            raise ValueError('Inconsistent prefill count')
    decode_workload = prompt == 10000 and requested == 5000 and concurrency in (1, 2, 4)
    prefill_workload = prompt == 10000 and concurrency in (1, 2, 4)
    decode_target = {1: 250, 2: 350, 4: 450}.get(concurrency) if decode_workload else None
    prefill_target = 3500 if prefill_workload else None

    def gates(rates, target, complete):
        if target is None:
            return 'NOT_RUN', 'NOT_RUN', 'NOT_RUN'
        median = 'PASS' if complete and statistics.median(rates) >= target else 'FAIL'
        worst = 'PASS' if complete and min(rates) >= target else 'FAIL'
        return median, worst, 'PASS' if median == worst == 'PASS' else 'FAIL'

    decode_median, decode_worst, decode_gate = gates(throughput, decode_target, decode_complete)
    prefill_median, prefill_worst, prefill_gate = gates(prefill, prefill_target, prefill_complete)
    applicable = [g for g in (decode_gate, prefill_gate) if g != 'NOT_RUN']
    cold_summary = None
    if cold_rows:
        c = cold_rows[0]
        cold_itls = [x for s in c.get('sessions', []) for x in s.get('itl_seconds', [])]
        cold_summary = {
            'model_load_seconds': c.get('model_load_seconds'),
            'prefill_seconds': c.get('prefill_seconds'),
            'prefill_tokens_s': c.get('prefill_tokens_per_second'),
            'decode_seconds': c.get('decode_seconds'),
            'decode_tokens_s': c.get('aggregate_decode_tokens_per_second'),
            'host_completion_interval_ms': {
                'p50': 1000*percentile(cold_itls,.50) if cold_itls else None,
                'p95': 1000*percentile(cold_itls,.95) if cold_itls else None,
                'p99': 1000*percentile(cold_itls,.99) if cold_itls else None,
            },
        }
    return {'source': str(path), 'backend': meta['backend'], 'concurrency': meta['resident_sessions'],
            'prefill_backend':meta.get('prefill_backend','sequential'),
            'prefill_passes':meta.get('prefill_passes'),
            'native_prefill_chunk':meta.get('native_prefill_chunk'),
            'kv_format':meta.get('kv_format','f16'),
            'decode_graph':meta.get('decode_graph',False),
            'fast_attention':meta.get('fast_attention',False),
            'tiled_prefill_attention':meta.get('tiled_prefill_attention',False),
            'parallel_ffn':meta.get('parallel_ffn',False),
            'fused_ffn_dag':meta.get('fused_ffn_dag',False),
            'repack_global_output':meta.get('repack_global_output',False),
            'local_attention_splits':meta.get('local_attention_splits',16),
            'global_attention_splits':meta.get('global_attention_splits',32),
            'rows_per_wave':meta.get('rows_per_wave',1),
            'prompt_tokens': meta['prompt_tokens_per_session'], 'decode_steps': meta['requested_decode_steps_per_session'],
            'context': meta['context'], 'execution': meta['execution'], 'eos_suppressed': meta['eos_suppressed'],
            'workload': meta.get('workload', 'unknown'), 'chat_user': meta.get('chat_user', False),
            'cold_start': cold_summary,
            'decode_tokens_s': {'median':statistics.median(throughput), 'minimum':min(throughput),
                               'stddev':statistics.pstdev(throughput), 'samples':throughput},
            'prefill_tokens_s': {'median':statistics.median(prefill), 'minimum':min(prefill),
                                'stddev':statistics.pstdev(prefill), 'samples':prefill},
            'host_completion_interval_ms': {'p50':1000*percentile(itls,.50) if itls else None,
                                             'p95':1000*percentile(itls,.95) if itls else None,
                                             'p99':1000*percentile(itls,.99) if itls else None},
            'speed_acceptance':('PASS' if all(g == 'PASS' for g in applicable) else 'FAIL') if applicable else 'NOT_RUN',
            'decode_speed_target':decode_gate, 'prefill_speed_target':prefill_gate,
            'decode_target_tokens_s':decode_target, 'prefill_target_tokens_s':prefill_target,
            'decode_speed_target_median':decode_median, 'decode_speed_target_worst':decode_worst,
            'prefill_speed_target_median':prefill_median, 'prefill_speed_target_worst':prefill_worst,
            'decode_workload_complete':decode_complete, 'prefill_workload_complete':prefill_complete,
            'actual_timed_decode_tokens':[t['actual_timed_decode_tokens'] for t in trials],
            'acceptance_scope':'P10000/G5000: decode C1/C2/C4 aggregate 250/350/450 tokens/s, '
                               'prefill 3500 tokens/s; independent profiles; '
                               'stable requires complete workload and both median and worst of five trials at target; '
                               'quality/capacity independent',
            'translation_quality':'NOT_RUN',
            'model_sha256':meta['model_sha256'], 'sources_hash':meta['sources_hash_user_supplied']}


if __name__ == '__main__':
    parser=argparse.ArgumentParser()
    parser.add_argument('files', nargs='+')
    args=parser.parse_args()
    print(json.dumps([summarize(p) for p in args.files], indent=2, allow_nan=False))
