#!/usr/bin/env python3
"""Read-only sysfs telemetry for the explicitly selected PCI device."""
import argparse
import collections
import json
import pathlib
import signal
import statistics
import struct
import sys
import time

# Layout source pinned from torvalds/linux, verified with C sizeof/_Alignof/
# offsetof: gpu_metrics_v1_3 is naturally aligned (8), size 120, not packed.
# The header is 4 bytes; throttle_status follows the clock fields at offset 68.
# temperature_hbm occupies 88..95; firmware_timestamp is at 96. Three voltages
# and padding1 occupy 104..111, then indep_throttle_status is at 112. No bit names
# are inferred: the first mask is ASIC dependent, the second is independent.
METRICS_SOURCE = (
    'https://github.com/torvalds/linux/blob/'
    'ad6eb088a508d927641c8a76d1ca7911dfb7c80b/'
    'drivers/gpu/drm/amd/include/kgd_pp_interface.h'
)
METRICS_SIZE = 120
THROTTLE_FIELDS = {
    'gpu_metrics_throttle_status_raw': (68, '<I'),
    'gpu_metrics_indep_throttle_status_raw': (112, '<Q'),
}


def parse_gpu_metrics(data):
    """Decode only the verified little-endian v1.3 ABI; preserve raw masks."""
    values = dict.fromkeys(THROTTLE_FIELDS)
    metadata = {
        'bytes_read': len(data), 'structure_size': None,
        'format_revision': None, 'content_revision': None,
        'layout': None, 'status': 'short_header', 'flags_interpreted': False,
    }
    if len(data) < 4:
        return values, metadata
    size, format_revision, content_revision = struct.unpack_from('<HBB', data)
    metadata.update(structure_size=size, format_revision=format_revision,
                    content_revision=content_revision)
    if sys.byteorder != 'little':
        metadata['status'] = 'unsupported_host_byteorder'
    elif (format_revision, content_revision) != (1, 3):
        metadata['status'] = 'unsupported_revision'
    elif size != METRICS_SIZE or len(data) != METRICS_SIZE:
        metadata['status'] = 'size_mismatch'
    else:
        metadata.update(layout='gpu_metrics_v1_3', status='ok')
        for key, (offset, fmt) in THROTTLE_FIELDS.items():
            values[key] = struct.unpack_from(fmt, data, offset)[0]
    return values, metadata


def read_gpu_metrics(path):
    try:
        return parse_gpu_metrics(path.read_bytes())
    except OSError as error:
        values, metadata = parse_gpu_metrics(b'')
        metadata.update(bytes_read=None, status='read_error', error=str(error))
        return values, metadata


def read_text(path):
    try:
        return path.read_text().strip() if path is not None else None
    except OSError:
        return None


def read_int(path):
    try:
        return int(read_text(path))
    except (TypeError, ValueError):
        return None


def sensor_fields(device):
    candidates = sorted((device / 'hwmon').glob('hwmon*'))
    hwmon = next((h for h in candidates if read_text(h / 'name') == 'amdgpu'),
                 candidates[0] if candidates else None)
    labels = {}
    if hwmon is not None:
        for label_path in sorted(hwmon.glob('temp*_label')):
            label = read_text(label_path)
            if label is not None:
                labels[label.lower()] = label_path.with_name(
                    label_path.name.removesuffix('_label') + '_input')
    fields = {'gpu_busy_percent': device / 'gpu_busy_percent',
              'mem_busy_percent': device / 'mem_busy_percent'}
    for key, name in {'core_hz': 'freq1_input', 'memory_hz': 'freq2_input',
                      'power_uw': 'power1_average', 'power_cap_uw': 'power1_cap',
                      'temperature_mc': 'temp1_input', 'fan_rpm': 'fan1_input'}.items():
        fields[key] = hwmon / name if hwmon is not None else None
    # Match labels rather than assuming another device uses temp2/temp3.
    fields['hotspot_temperature_mc'] = labels.get('junction', labels.get('hotspot'))
    fields['memory_temperature_mc'] = labels.get('mem', labels.get('memory'))
    return fields


def summarize(rows, fields, stop_signal):
    result = {'samples': len(rows), 'scope': 'sysfs sampled telemetry; not hardware occupancy',
              'termination_signal': signal.Signals(stop_signal).name if stop_signal else None,
              'sensor_sources': {key: str(path) if path is not None else None
                                 for key, path in fields.items()},
              'gpu_metrics_layout_source': METRICS_SOURCE,
              'gpu_metrics_supported_layout': {'name': 'gpu_metrics_v1_3', 'size': METRICS_SIZE,
                                     'alignment': 8, 'byteorder': 'little',
                                     'throttle_status_offset': 68,
                                     'indep_throttle_status_offset': 112},
              'gpu_metrics_flags_interpreted': False}
    for key in fields:
        values = [r[key] for r in rows if r[key] is not None]
        if values:
            result[key] = {'min': min(values), 'median': statistics.median(values), 'max': max(values)}
    # Raw masks are aggregated with OR and counts, never numerical averages or
    # named throttle reasons. Counts are sampled observations, not durations.
    for key in THROTTLE_FIELDS:
        values = [r[key] for r in rows if r[key] is not None]
        mask = 0
        for value in values:
            mask |= value
        result[key] = {'valid_samples': len(values), 'nonzero_samples': sum(v != 0 for v in values),
                       'bitwise_or': mask if values else None, 'last': values[-1] if values else None}
    counts = collections.Counter(json.dumps(r['gpu_metrics'], sort_keys=True) for r in rows)
    result['gpu_metrics_metadata'] = [dict(json.loads(meta), samples=count) for meta, count in counts.items()]
    return result


def main(argv=None):
    p = argparse.ArgumentParser()
    p.add_argument('--device', default='/sys/bus/pci/devices/0000:03:00.0')
    p.add_argument('--seconds', type=float, default=60)
    p.add_argument('--output', required=True)
    a = p.parse_args(argv)
    device = pathlib.Path(a.device)
    rows, fields = [], {}
    stop_signal = None

    def stop(signum, _frame):
        nonlocal stop_signal
        if stop_signal is None:
            stop_signal = signum

    previous = {s: signal.signal(s, stop) for s in (signal.SIGTERM, signal.SIGINT)}
    try:
        fields = sensor_fields(device)
        end = time.monotonic() + a.seconds
        with open(a.output, 'w') as f:
            while stop_signal is None and time.monotonic() < end:
                row = {'unix_time': time.time(), 'device': str(device)}
                row.update((key, read_int(path)) for key, path in fields.items())
                masks, metadata = read_gpu_metrics(device / 'gpu_metrics')
                row.update(masks)
                row['gpu_metrics'] = metadata
                f.write(json.dumps(row) + '\n')
                f.flush()
                rows.append(row)
                if stop_signal is None:
                    time.sleep(min(.5, max(0, end - time.monotonic())))
    finally:
        # SIGTERM/SIGINT request a normal loop exit so stdout receives the final
        # summary, including zero-sample termination; no I/O in the handler.
        print(json.dumps(summarize(rows, fields, stop_signal)), flush=True)
        for s, handler in previous.items():
            signal.signal(s, handler)


if __name__ == '__main__':
    main()
