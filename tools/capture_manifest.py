#!/usr/bin/env python3
"""Offline evidence capture. Production inference has no Python dependency."""
import argparse
import collections
import datetime
import hashlib
import json
import os
from pathlib import Path
import platform
import struct
import subprocess


def digest_file(path):
    h = hashlib.sha256()
    with open(path, 'rb') as f:
        while chunk := f.read(8 << 20):
            h.update(chunk)
    return h.hexdigest()


def source_digest(root):
    h = hashlib.sha256()
    paths = [root/'CMakeLists.txt']
    for base in ('include', 'src', 'tools', 'tests'):
        paths.extend(p for p in (root/base).rglob('*') if p.is_file() and p.suffix in ('.cpp', '.hpp', '.hip', '.py', '.sh'))
    files = {}
    for path in sorted(paths):
        relative = path.relative_to(root).as_posix()
        digest = digest_file(path)
        files[relative] = digest
        h.update(relative.encode()+b'\0'+bytes.fromhex(digest))
    return h.hexdigest(), files


def metadata(path):
    # A successful native reader validation precedes this evidence-only decoder.
    with open(path, 'rb') as f:
        def read(n):
            data = f.read(n)
            if len(data) != n:
                raise ValueError('Truncated metadata')
            return data
        def number(fmt):
            return struct.unpack(fmt, read(struct.calcsize(fmt)))[0]
        def string():
            return read(number('<Q')).decode('utf-8')
        formats = {0:'<B', 1:'<b', 2:'<H', 3:'<h', 4:'<I', 5:'<i', 6:'<f', 7:'<?', 10:'<Q', 11:'<q', 12:'<d'}
        def value(kind):
            if kind == 8:
                return string()
            if kind == 9:
                subtype, count = number('<I'), number('<Q')
                values = [value(subtype) for _ in range(count)]
                return values if count <= 256 else {'type': subtype, 'count': count, 'values_omitted': True}
            return number(formats[kind])
        if read(4) != b'GGUF' or number('<I') != 3:
            raise ValueError('GGUF v3 required')
        tensors, count = number('<Q'), number('<Q')
        result, hashes = {}, {}
        for _ in range(count):
            key = string()
            start = f.tell()
            result[key] = value(number('<I'))
            end = f.tell()
            f.seek(start)
            hashes[key] = hashlib.sha256(read(end-start)).hexdigest()
        return result, hashes, tensors


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('--model', type=Path, required=True)
    args = parser.parse_args()
    root = Path(__file__).resolve().parents[1]
    launcher = '/opt/gemma4-rocm10.2/run-7900xtx'
    probe = subprocess.run([launcher, str(root/'build/g4_device_probe')], check=True, capture_output=True, text=True)
    devices = json.loads(probe.stdout)
    if len(devices['devices']) != 1 or devices['devices'][0]['gfx_target'].split(':')[0] != 'gfx1100':
        raise ValueError('Expected exactly one selected gfx1100 device')
    gpu = devices['devices'][0]
    cmd = [str(root/'build/g4_inspect'), str(args.model.resolve()), '--device-bytes', str(gpu['total_bytes'])]
    inspect = subprocess.run(cmd, capture_output=True, text=True)
    if inspect.returncode not in (0, 2):
        raise RuntimeError(inspect.stderr)
    parsed = json.loads(inspect.stdout)
    meta, hashes, count = metadata(args.model)
    model = {'schema_version': 1, 'model_path': str(args.model.resolve()), 'file_bytes': parsed['file_bytes'],
             'sha256': digest_file(args.model), 'checkpoint_revision': 'LOCAL_FILE_SHA256',
             'gguf_version': 3, 'tensor_count': count, 'tensor_payload_bytes': parsed['tensor_payload_bytes'],
             'tensor_type_counts': dict(collections.Counter(t['dtype'] for t in parsed['tensors'])),
             'metadata': meta, 'metadata_value_hashes': hashes, 'tensors': parsed['tensors'],
             'native_context_metadata': meta['gemma4.context_length'],
             'end_to_end_200k_verification': 'NOT_RUN', 'filename_controls_dtype': False}
    setup = json.loads(Path('/opt/gemma4-rocm10.2/setup-status.json').read_text())
    cpuinfo = Path('/proc/cpuinfo').read_text().splitlines()
    cpu = next(s.split(':', 1)[1].strip() for s in cpuinfo if s.startswith('model name'))
    mem = int(next(s.split()[1] for s in Path('/proc/meminfo').read_text().splitlines() if s.startswith('MemTotal:')))*1024
    fingerprint, sources = source_digest(root)
    environment = {'schema_version': 1, 'captured_at_utc': datetime.datetime.now(datetime.timezone.utc).isoformat(),
                   'os_release': Path('/etc/os-release').read_text(), 'kernel': platform.release(),
                   'cpu': cpu, 'logical_cpus': os.cpu_count(), 'ram_bytes': mem,
                   'rocm_distribution': setup['pinned_rocm'], 'channel': setup['release_channel'],
                   'installed_packages_record': Path('/opt/gemma4-rocm10.2/installed-packages.txt').read_text().splitlines(),
                   'native_probe': devices, 'gpu_launcher': launcher,
                   'python_production_dependency': False, 'power_and_clock_lock': False,
                   'bandwidth_measurement': 'NOT_RUN', 'container_digest': None}
    sdk = Path(subprocess.run(['/opt/gemma4-rocm10.2/.venv/bin/rocm-sdk','path','--root'],
                              check=True,capture_output=True,text=True).stdout.strip())
    rocblas = (sdk/'lib/librocblas.so').resolve()
    environment['native_low_level_libraries'] = {'rocblas': {
        'version_header': (sdk/'include/rocblas/internal/rocblas-version.h').read_text(),
        'library_path': str(rocblas), 'sha256': digest_file(rocblas),
        'scope': 'explicit experimental chunk prefill', 'license': 'MIT'}}
    budget = parsed['memory_budget']
    budget.update(device=gpu['name'], device_count=1, offload=False, prefix_sharing=False,
                  capacity_gate='FAIL_MEMORY_ADMISSION' if inspect.returncode == 2 else 'NOT_RUN',
                  real_800k_prefill_and_decode='NOT_RUN', kv_precision_approval='PENDING',
                  lower_bound_without_reserve_bytes=budget['weights_bytes']+budget['kv_bytes'],
                  deficit_without_reserve_bytes=max(0,budget['weights_bytes']+budget['kv_bytes']-gpu['total_bytes']),
                  weights_note='Payload excludes per-tensor arena alignment; g4_infer --inspect reports its complete plan.')
    provenance = {'schema_version': 1, 'sources_sha256': fingerprint, 'files': sources,
                  'executable_sha256': {p.name:digest_file(p) for p in (root/'build').glob('g4_*') if p.is_file() and os.access(p, os.X_OK)}}
    for name, data in [('model_manifest.json',model), ('environment_lock.json',environment),
                       ('memory_budget.json',budget), ('reports/build-provenance.json',provenance)]:
        (root/name).write_text(json.dumps(data, indent=2, ensure_ascii=False, allow_nan=False)+'\n')
    print(json.dumps({'sources_sha256': fingerprint, 'model_sha256': model['sha256'], 'memory_gate': budget['capacity_gate']}))


if __name__ == '__main__':
    main()
