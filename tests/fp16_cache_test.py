"""Native FP16 cache and graph regression on the pinned gfx1100 checkpoint."""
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
    # Independent two-token FP32 forward, rounded to binary16 only at K/V storage.
    # Source, checkpoint and reference hashes are recorded in the investigation report.
    expected_cache = '7c1d50a4effdf264405ee790c3ea73c24d5605f9cd2a60489e0bd25bbe51152b'
    expected_logits = '10fbaef1c7caac0ed31235ac8153e3cc94e3a559d20e344809985a8a89352a08'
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
        if digest(cache) != expected_cache:
            raise AssertionError('Stored FP16 K/V differs from the independent reference')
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
        # Exercise the real graph path with layer dumping disabled.
        prefix = root / 'graph'
        subprocess.run([*args, '--decode-graph', '--dump-prefix', str(prefix)], check=True)
        logits = [(root / f'graph.step{i}.logits.f32', 262144 * 4) for i in range(2)]
        if digest(logits) != expected_logits:
            raise AssertionError('Graph decode logits differ from the independent reference')


if __name__ == '__main__':
    main(*sys.argv[1:])
