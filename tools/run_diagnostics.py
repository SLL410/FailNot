#!/usr/bin/env python3
"""Run isolated diagnostic trials, never concurrent GPU performance processes."""
import argparse
import datetime
import hashlib
import json
from pathlib import Path
import subprocess
import sys
import uuid

from capture_manifest import source_digest, digest_file
from summarize_bench import summarize


def main():
    parser=argparse.ArgumentParser()
    parser.add_argument('--model', type=Path, required=True)
    parser.add_argument('--concurrency', nargs='+', type=int, default=[1,2,4])
    parser.add_argument('--backends', nargs='+', choices=['reference','wave32'], default=['reference','wave32'])
    parser.add_argument('--execution', choices=['round_robin_unbatched','batched_decode'], default='round_robin_unbatched')
    parser.add_argument('--report-name', default='bench')
    parser.add_argument('--prefill-backend', choices=['sequential','rocblas'], default='sequential')
    parser.add_argument('--native-prefill-chunk', type=int, default=128)
    parser.add_argument('--prompt-tokens', type=int, default=32)
    parser.add_argument('--decode-steps', type=int, default=16)
    parser.add_argument('--context', type=int, default=128)
    parser.add_argument('--kv-format', choices=['f16','f32'], default='f16')
    args=parser.parse_args()
    root=Path(__file__).resolve().parents[1]
    if any(c not in (1,2,4) for c in args.concurrency):
        raise ValueError('Diagnostic concurrency must be 1, 2 or 4')
    if not args.report_name or not all(c.isalnum() or c in '-_' for c in args.report_name):
        raise ValueError('Report name must be a simple directory name')
    source_hash,_=source_digest(root)
    executable=root/'build/g4_engine_bench'
    executable_hash=digest_file(executable)
    env_hash=digest_file(root/'environment_lock.json')
    folder=root/'reports'/args.report_name
    folder.mkdir(parents=True, exist_ok=True)
    summaries=[]
    for concurrency in args.concurrency:
        for backend in args.backends:
            path=folder/f'c{concurrency}-{backend}.jsonl'
            command=['/opt/gemma4-rocm10.2/run-7900xtx',str(executable),
                '--model',str(args.model.resolve()),'--concurrency',str(concurrency),
                '--prompt-tokens',str(args.prompt_tokens),'--generated-tokens',str(args.decode_steps),'--context',str(args.context),
                '--diagnostic','native-short-ablation-v1','--ignore-eos','--backend',backend,
                '--execution',args.execution,
                '--prefill-backend',args.prefill_backend,'--native-prefill-chunk',str(args.native_prefill_chunk),
                '--kv-format',args.kv_format,
                '--sources-hash',source_hash,'--output',str(path)]
            run_id=str(uuid.uuid4())
            print(json.dumps({'event':'start','concurrency':concurrency,'backend':backend,'run_id':run_id}),flush=True)
            result=subprocess.run(command, cwd=root, capture_output=True, text=True)
            if source_digest(root)[0]!=source_hash or digest_file(executable)!=executable_hash:
                raise RuntimeError('Sources or executable changed during measurement; exclude this run')
            if result.returncode:
                print(result.stderr, file=sys.stderr)
                raise RuntimeError(f'Engine benchmark failed with exit {result.returncode}; see {path}')
            provenance={'run_id':run_id,'env_hash':env_hash,'engine_executable_sha256':executable_hash,
                        'sources_sha256':source_hash,'recorded_at_utc':datetime.datetime.now(datetime.timezone.utc).isoformat(),
                        'diagnostic_only':True,'precision':f'Q4_0/F32 weights, FP32 activations, {args.kv_format} KV',
                        'prefix_cache_policy':'disabled','draft_enabled':False}
            records=[dict(json.loads(line),**provenance) for line in path.read_text().splitlines() if line.strip()]
            with (root/'reports/bench.jsonl').open('a') as combined:
                for row in records:
                    combined.write(json.dumps(row,allow_nan=False)+'\n')
            item=summarize(path)
            summaries.append(item)
            print(json.dumps({'event':'complete','concurrency':concurrency,'backend':backend,
                              'median_decode_tokens_s':item['decode_tokens_s']['median']}),flush=True)
    (root/'reports'/f'{args.report_name}-summary.json').write_text(json.dumps(summaries,indent=2,allow_nan=False)+'\n')


if __name__=='__main__':
    main()
