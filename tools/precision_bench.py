#!/usr/bin/env python3
"""Compare teacher-forced Gemma 4 logits on the RX 7900 XTX."""

import argparse
import hashlib
import json
import math
import os
from pathlib import Path
import subprocess
import sys
import tempfile

import numpy as np


ROOT = Path(__file__).resolve().parents[1]
FIXTURES = ROOT / "tools/fixtures/translation_en_ko_p10k"
VOCAB = 262_144
ROW_BYTES = VOCAB * 4


def sha256_file(path):
    digest = hashlib.sha256()
    with path.open("rb") as source:
        for block in iter(lambda: source.read(8 << 20), b""):
            digest.update(block)
    return digest.hexdigest()


def top5(row):
    cutoff = np.partition(row, -5)[-5]
    higher = np.flatnonzero(row > cutoff)
    return set(np.concatenate((higher, np.flatnonzero(row == cutoff)[:5 - len(higher)])))


def score_row(ref, candidate, target):
    if not np.isfinite(candidate).all():
        raise ValueError("nonfinite capped logit")
    ref = ref.astype(np.float64)
    candidate = candidate.astype(np.float64)
    ref_shifted = ref - ref.max()
    cand_shifted = candidate - candidate.max()
    ref_exp = np.exp(ref_shifted)
    ref_sum = ref_exp.sum()
    cand_sum = np.exp(cand_shifted).sum()
    ref_logsum, cand_logsum = math.log(ref_sum), math.log(cand_sum)
    ref_top = ref.argmax()
    cand_top = candidate.argmax()
    diff = ref - candidate
    # Sum all vocabulary terms, then clamp negative FP64 roundoff at zero.
    kld = np.sum((ref_exp / ref_sum) * (ref_shifted - cand_shifted)) + cand_logsum - ref_logsum
    return (
        float(cand_logsum - cand_shifted[target]) if target is not None else math.nan,
        max(float(kld), 0.0),
        ref_top == cand_top,
        len(top5(ref) & top5(candidate)) / 5,
        abs(1 / ref_sum - math.exp(cand_shifted[ref_top]) / cand_sum),
        np.einsum("i,i->", ref, candidate) / math.sqrt(
            np.einsum("i,i->", ref, ref) * np.einsum("i,i->", candidate, candidate)
        ),
        np.einsum("i,i->", diff, diff) / VOCAB,
        np.abs(diff).max(),
    )


def summarize(rows, oracle_nll):
    nll, kld, top1, overlap, prob_diff, cosine, mse, max_abs = rows.T
    return {
        "ppl": math.exp(np.nanmean(nll)),
        "delta_ppl_pct": 100 * math.expm1(np.nanmean(nll) - oracle_nll),
        "kld_mean": float(kld.mean()),
        "kld_p99": float(np.quantile(kld, 0.99, method="linear")),
        "kld_max": float(kld.max()),
        "top1_pct": 100 * float(top1.mean()),
        "top5_overlap_pct": 100 * float(overlap.mean()),
        "mean_abs_ref_top1_prob_delta": float(prob_diff.mean()),
        "logit_cosine_mean": float(cosine.mean()),
        "logit_rms": math.sqrt(mse.mean()),
        "logit_max_abs": float(max_abs.max()),
    }


def score_mode(command, env, reference, targets, is_oracle):
    # Only the oracle corpus stays in RAM. Candidate rows arrive one at a time
    # through a pipe, on a descriptor separate from normal backend output.
    rows = np.empty((len(targets), 8), dtype=np.float64)
    read_fd, write_fd = os.pipe()
    with os.fdopen(read_fd, "rb") as pipe:
        try:
            argv = [part.replace("{stream}", f"/proc/self/fd/{write_fd}") for part in command]
            child = subprocess.Popen(argv, env=env, pass_fds=(write_fd,), stdout=sys.stderr)
        finally:
            os.close(write_fd)
        with child:
            try:
                for i, target in enumerate(targets):
                    data = pipe.read(ROW_BYTES)
                    if len(data) != ROW_BYTES:
                        raise RuntimeError(
                            f"short logit stream at row {i + 1}/{len(targets)} "
                            f"(probe exit status {child.wait()})"
                        )
                    candidate = np.frombuffer(data, dtype="<f4")
                    if is_oracle:
                        reference[i] = candidate
                    rows[i] = score_row(reference[i], candidate, target)
                if pipe.read(1):
                    raise RuntimeError("extra data after final logit row")
                if child.wait() != 0:
                    raise RuntimeError(f"probe failed with exit status {child.returncode}")
            finally:
                if child.poll() is None:
                    child.kill()
    return rows


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--model", required=True, type=Path)
    parser.add_argument("--failnot-probe", type=Path, default=ROOT / "build/g4_precision_probe")
    parser.add_argument("--llama-probe", type=Path, default=ROOT / "build/precision_llama_probe")
    parser.add_argument("--tokens-per-prompt", type=int, default=512,
                        help="512–1024 for measurements, down to 2 for smoke tests")
    parser.add_argument("--fixture", action="append", type=Path,
                        help="Repeat for multiple fixtures. Defaults to TLS and libpng.")
    parser.add_argument("--kv-quant", action="store_true", help="Include the two quantized KV cases.")
    args = parser.parse_args()
    if not 2 <= args.tokens_per_prompt <= 1024:
        parser.error("--tokens-per-prompt must be 2..1024")
    fixtures = args.fixture or [FIXTURES / "01_tls_networking.txt", FIXTURES / "02_libpng_graphics.txt"]
    model = args.model.resolve(strict=True)
    failnot = str(args.failnot_probe.resolve(strict=True))
    llama = str(args.llama_probe.resolve(strict=True))
    # Inherit the launcher GPU selection and SDK, and pin engine mode variables below.
    base_env = {k: v for k, v in os.environ.items()
                if not k.startswith(("G4_", "GGML_", "LLAMA_"))}
    encode_args = [failnot, "tokenize", str(model), str(args.tokens_per_prompt),
                   *(str(path.resolve(strict=True)) for path in fixtures)]
    corpus = subprocess.check_output(encode_args, env=base_env)
    prompts = [list(map(int, line.split())) for line in corpus.splitlines()]
    if len(prompts) != len(fixtures) or any(
        len(ids) != args.tokens_per_prompt or not all(0 <= token < VOCAB for token in ids)
        for ids in prompts
    ):
        raise ValueError("unexpected tokenized corpus")
    targets = [target for prompt in prompts for target in [*prompt[1:], None]]
    reference = np.empty((len(targets), VOCAB), dtype=np.float32)
    report = {
        "model": model.name,
        "model_sha256": sha256_file(model),
        "fixtures": [{"file": path.name, "sha256": sha256_file(path)} for path in fixtures],
        "corpus_sha256": hashlib.sha256(corpus).hexdigest(),
        "positions": len(targets),
        "ppl_targets": len(targets) - len(prompts),
        "tokens_per_prompt": [len(prompt) for prompt in prompts],
        "vocab": VOCAB,
        "results": {},
    }

    with tempfile.TemporaryDirectory(prefix="gemma4-precision-") as tmp:
        corpus_path = Path(tmp) / "tokens.txt"
        corpus_path.write_bytes(corpus)
        native = [failnot, "run", str(model), str(corpus_path), "{stream}"]
        modes = [
            ("oracle", [*native, "sequential", "f16", "f16"], 0, 0),
            ("failnot_skip0", [*native, "wmma", "f16", "f16"], 1, 0),
            ("failnot_skip3", [*native, "wmma", "f16", "f16"], 1, 1),
            ("llama_hip", [llama, str(model), str(corpus_path), "{stream}"], None, None),
        ]
        if args.kv_quant:
            modes.extend([
                ("failnot_q8_q8", [*native, "wmma", "q8_0", "q8_0"], 1, 0),
                ("failnot_q8_q4", [*native, "wmma", "q8_0", "q4_0"], 1, 0),
            ])

        for name, command, wmma, ultra in modes:
            print(f"Measuring {name} on {len(targets)} positions", file=sys.stderr, flush=True)
            env = base_env.copy()
            if wmma is not None:
                env["G4_FP16_PREFILL_FAST_WMMA"] = str(wmma)
                env["G4_ULTRA_FAST"] = str(ultra)
            rows = score_mode(command, env, reference, targets, name == "oracle")
            if name == "oracle":
                oracle_nll = np.nanmean(rows[:, 0])
            report["results"][name] = summarize(rows, oracle_nll)
    json.dump(report, sys.stdout, indent=2, allow_nan=False)
    print()


if __name__ == "__main__":
    main()
