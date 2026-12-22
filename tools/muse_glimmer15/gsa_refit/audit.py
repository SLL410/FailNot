"""Paired B4 retrieval proxy using exported GSA weights on the report split."""
import argparse
import json
from pathlib import Path

import numpy as np
from scipy.special import softmax

from fit import Adapter, LAYERS, digest, read_plan, read_rows


def retained(doc, adapter, g):
    x, q, k = doc
    if len(x) < 256:
        raise ValueError('need at least 256 tokens')
    # One list per KV owner and query, using a fixed past-only candidate set.
    # Exclude the first 32 tokens and reserve the last 64 for query rows.
    end = (len(x) - 64) // 4 * 4
    k = k[32:end]
    blocks = len(k) // 4
    take = max(1, blocks // 8)
    p, w, d, u = adapter.base(g)
    hidden = (x[-64:] @ adapter.unpack(d, True).T).astype('f2').astype('f')
    lookahead = (hidden @ adapter.unpack(u, False).T).reshape(64, 2, 16, 64)
    result = np.zeros(2)
    for o in range(2):
        teacher = softmax((q[-64:, o] @ k[:, o].T) / np.sqrt(128.), -1).mean(1)
        mass = teacher.reshape(64, blocks, 4).sum(-1)
        pooled = k[:, o].reshape(blocks, 4, 128).mean(1) @ w[o].astype('f')
        for i, query in enumerate((q[-64:, o] @ p[o].astype('f'), lookahead[:, o])):
            votes = softmax((query @ pooled.T) / np.sqrt(128.), -1).mean(1)
            ids = np.argsort(-votes, axis=1, kind='stable')[:, :take]
            result[i] += np.take_along_axis(mass, ids, axis=1).sum(1).mean() / 2
    return result


def audit(args):
    report = json.loads((args.candidate / 'report.json').read_text())['summary']
    args.model = report['model']
    if digest(args.manifest) != report['manifest_sha256']:
        raise ValueError('capture manifest mismatch')
    for name, sha in report['outputs'].items():
        if digest(args.candidate / name) != sha:
            raise ValueError('adapter checksum mismatch')
    refs = [args.base_gsa4] if args.model == 'nvfp4' else [args.v2, args.v3]
    if [digest(p) for p in refs] != report['reference_sha256']:
        raise ValueError('reference mismatch')
    splits, native = read_plan(args.manifest, args.model, report['kv'], report['model_sha'])
    ref = Adapter(args)
    args.v2 = args.candidate / 'indexer.safetensors'
    args.v3 = args.candidate / 'rrr.safetensors'
    args.base_gsa4 = args.candidate / 'glimmer15_nvfp4.gsa4'
    new = Adapter(args)
    rows = []
    for g, lid in enumerate(LAYERS):
        for i, (p, n) in enumerate(splits['test']):
            doc = read_rows(p, n, g, native, report['kv'])
            rows.append(dict(layer=lid, doc=i, base=retained(doc, ref, g).tolist(),
                             fitted=retained(doc, new, g).tolist()))
    summary = {key: np.mean([r[key] for r in rows], axis=0).tolist() for key in ('base', 'fitted')}
    print(json.dumps(summary))
    with (args.candidate / 'retrieval.json').open('x', encoding='utf8') as f:
        json.dump(dict(metric='B4 past mass [direct, G2], top floor(blocks/8), float key index',
                       summary=summary, rows=rows), f, indent=2, allow_nan=False)


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--manifest', type=Path, required=True)
    parser.add_argument('--candidate', type=Path, required=True)
    parser.add_argument('--base-gsa4', type=Path)
    parser.add_argument('--v2', type=Path)
    parser.add_argument('--v3', type=Path)
    parser.add_argument('--bxd-tools', type=Path, default=Path('third_party/BlackwellXceed-Dense/tools/blackwell'))
    audit(parser.parse_args())
