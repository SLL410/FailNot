"""Native FP16 cache and graph regression on any Gemma 4 26B-A4B Q4_0 checkpoint."""
import hashlib
import os
from pathlib import Path
import subprocess
import sys
import tempfile


def digest(files):
    result = hashlib.sha256()
    for path, size in files:
        data = path.read_bytes()
        if len(data) != size:
            raise ValueError(f'{path} has {len(data)} bytes, expected {size}')
        result.update(data)
    return result.hexdigest()


def main(executable, model):
    args = [executable, '--model', model, '--sessions', '1', '--context', '64',
            '--diagnostic', 'fp16-cache', '--kv-format', 'f16', '--greedy', '--tokens', '2,100']
    with tempfile.TemporaryDirectory() as scratch:
        root = Path(scratch)
        subprocess.run([*args, '--dump-dir', str(root)], check=True)
        cache = []
        for pos in range(2):
            for layer in range(30):
                width = 1024 if layer % 6 == 5 else 2048
                for name in ('key', 'value'):
                    cache.append((root / f'token_{pos}/cache_{name}_layer_{layer}.f16', width * 2))
        expected_cache = digest(cache)

        chunk = root / 'prefill'
        subprocess.run([*args, '--prefill-backend', 'rocblas', '--dump-dir', str(chunk)], check=True)
        chunk_cache = [(chunk / path.relative_to(root), size) for path, size in cache]
        if digest(chunk_cache) != expected_cache:
            raise AssertionError('rocBLAS prefill stored different FP16 K/V')
        if ((chunk / 'token_1/raw_logits.f32').read_bytes()
                != (root / 'token_1/raw_logits.f32').read_bytes()):
            raise AssertionError('rocBLAS prefill raw logits differ from sequential execution')

        exact_env = dict(os.environ, G4_FP16_PREFILL_FAST_WMMA='0')
        for backend in ('wmma', 'ggml'):
            accel = root / backend
            proc = subprocess.run([
                *args, '--backend', 'packed4', '--prefill-backend', backend,
                '--prefill-passes', '3', '--prefill-chunk', '512',
                '--fast-attention', '--tiled-prefill-attention',
                '--dump-dir', str(accel),
            ], env=exact_env, capture_output=True, text=True)
            if proc.returncode != 0:
                if backend == 'ggml' and 'ggml prefill was not compiled' in proc.stderr:
                    continue
                raise subprocess.CalledProcessError(
                    proc.returncode, proc.args, output=proc.stdout, stderr=proc.stderr
                )
            accel_cache = [(accel / path.relative_to(root), size) for path, size in cache]
            if digest(accel_cache) != expected_cache:
                raise AssertionError(f'{backend} prefill stored different FP16 K/V')
            if ((accel / 'token_1/raw_logits.f32').read_bytes()
                    != (root / 'token_1/raw_logits.f32').read_bytes()):
                raise AssertionError(f'{backend} prefill raw logits differ from sequential execution')

        # Exercise the real graph path with layer dumping disabled and verify
        # bitwise parity against sequential reference raw logits.
        seq_prefix = root / 'seq'
        subprocess.run([*args, '--dump-prefix', str(seq_prefix)], check=True)
        seq_logits = [(root / f'seq.step{i}.logits.f32', 262144 * 4) for i in range(2)]
        expected_logits = digest(seq_logits)

        graph_prefix = root / 'graph'
        subprocess.run([*args, '--decode-graph', '--dump-prefix', str(graph_prefix)], check=True)
        graph_logits = [(root / f'graph.step{i}.logits.f32', 262144 * 4) for i in range(2)]
        if digest(graph_logits) != expected_logits:
            raise AssertionError('Graph decode logits differ from sequential reference')


if __name__ == '__main__':
    main(*sys.argv[1:])
