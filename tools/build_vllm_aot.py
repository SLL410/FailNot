#!/usr/bin/env python3
# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""Reproduce the rejected C2 attention experiment; compile only, never launch.

Derived from pinned vLLM and the project's temporary AOT research scripts.
This is a fixed FP32-Q/output, FP16-KV, QH16/KVH2/D512 decode specialization.
"""
import argparse
import ast
import hashlib
import importlib.metadata
import importlib.util
import json
import os
from pathlib import Path
import platform
import shutil
import time

ROOT = Path(__file__).resolve().parents[1]
K64_SOURCE = "\n# The pinned upstream split-KV layout and online softmax are retained. K is\n# consumed in 64-element slices so F32 decomposition does not keep D512 tiles\n# live at once. F16 cache values remain unchanged; Q/P have two scaled halves.\n@triton.jit\ndef kernel_unified_attention(output_ptr,query_ptr,key_cache_ptr,value_cache_ptr,\n    block_tables_ptr,seq_lens_ptr,query_start_len_ptr,segm_output_ptr,segm_max_ptr,\n    segm_expsum_ptr,NUM_SEGMENTS_PER_SEQ:tl.constexpr=16,TILE_SIZE:tl.constexpr=32,\n    HEAD_SIZE:tl.constexpr=512):\n    seq=tl.program_id(0)\n    kh=tl.program_id(1)\n    segment=tl.program_id(2)\n    if seq>=2:\n        return\n    length=tl.load(seq_lens_ptr+seq)\n    per_segment=tl.cdiv(length,NUM_SEGMENTS_PER_SEQ*TILE_SIZE)*TILE_SIZE\n    first=segment*per_segment\n    last=tl.minimum(length,first+per_segment)\n    h=tl.arange(0,16)\n    dk=tl.arange(0,64)\n    kvn=tl.arange(0,TILE_SIZE)\n    dv=tl.arange(0,HEAD_SIZE)\n    m=tl.full((16,),float('-inf'),tl.float32)\n    den=tl.zeros((16,),tl.float32)\n    acc=tl.zeros((16,HEAD_SIZE),tl.float32)\n    for base in tl.range(first,last,TILE_SIZE,num_stages=1):\n        keys=base+kvn\n        block=tl.load(block_tables_ptr+seq*2048+keys//16)\n        location=block*16384+(keys%16)*1024+kh*HEAD_SIZE\n        score=tl.zeros((16,TILE_SIZE),tl.float32)\n        for k0 in tl.range(0,HEAD_SIZE,64,loop_unroll_factor=1):\n            qa=tl.load(query_ptr+seq*8192+(kh*8+h[:,None])*HEAD_SIZE+k0+dk[None,:],mask=h[:,None]<8,other=0.)\n            kb=tl.load(key_cache_ptr+location[None,:]+k0+dk[:,None],mask=keys[None,:]<last,other=0.)\n            high=qa.to(tl.float16)\n            low=((qa-high.to(tl.float32))*256.).to(tl.float16)\n            score=tl.dot(high,kb,score,input_precision='ieee')+tl.dot(low,kb,input_precision='ieee')*(1./256.)\n        score=tl.where((h[:,None]<8)&(keys[None,:]<last),score,float('-inf'))\n        nm=tl.maximum(m,tl.max(score,1))\n        alpha=tl.exp(m-nm)\n        p=tl.exp(score-nm[:,None])\n        den=den*alpha+tl.sum(p,1)\n        m=nm\n        vb=tl.load(value_cache_ptr+location[:,None]+dv[None,:],mask=keys[:,None]<last,other=0.)\n        high=p.to(tl.float16)\n        low=((p-high.to(tl.float32))*256.).to(tl.float16)\n        acc=tl.dot(high,vb,acc*alpha[:,None],input_precision='ieee')+tl.dot(low,vb,input_precision='ieee')*(1./256.)\n    head=kh*8+h\n    index=(seq*16+head)*NUM_SEGMENTS_PER_SEQ+segment\n    tl.store(segm_output_ptr+index[:,None]*HEAD_SIZE+dv[None,:],acc,mask=h[:,None]<8)\n    tl.store(segm_max_ptr+index,m,mask=h<8)\n    tl.store(segm_expsum_ptr+index,den,mask=h<8)\n"
F16_HELPER = "@triton.jit\ndef g4_f16x2_dot(a, b):\n    high = a.to(tl.float16)\n    low = ((a - high.to(tl.float32)) * 256.0).to(tl.float16)\n    return tl.dot(high, b, input_precision='ieee') + tl.dot(low, b, input_precision='ieee') * (1.0 / 256.0)\n"


def sha256(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def dump(path, value):
    path.write_text(json.dumps(value, indent=2, default=str) + "\n")


class Precision(ast.NodeTransformer):
    def __init__(self, mode):
        self.mode = mode

    def visit_Call(self, node):
        self.generic_visit(node)
        if isinstance(node.func, ast.Attribute) and ast.unparse(node.func) == "tl.dot":
            if self.mode == "f16x2":
                node.func = ast.Name(id="g4_f16x2_dot", ctx=ast.Load())
                node.keywords = []
                # Preserve the FP32 softmax probabilities before decomposition.
                if ast.unparse(node.args[0]) == "(P * p_scale).to(V.dtype)":
                    node.args[0] = node.args[0].func.value
            else:
                node.keywords = [k for k in node.keywords if k.arg != "input_precision"]
                node.keywords.append(ast.keyword(arg="input_precision", value=ast.Constant(self.mode)))
        return node


def extract(provenance, mode):
    functions = []
    for entry in provenance["sources"]:
        path = ROOT / entry["path"]
        if sha256(path) != entry["sha256"]:
            raise ValueError(f"Pinned source hash mismatch: {path}")
        for node in ast.parse(path.read_text()).body:
            if isinstance(node, ast.FunctionDef) and any(ast.unparse(d) == "triton.jit" for d in node.decorator_list):
                functions.append(node)
    if [n.name for n in functions] != provenance["extracted_jit_functions"] or len(functions) != 17:
        raise ValueError("Expected exactly the 17 pinned upstream JIT functions")
    for i, node in enumerate(functions):
        if mode == "f16x2_k64" and node.name == "kernel_unified_attention":
            functions[i] = ast.parse(K64_SOURCE).body[0]
        elif mode == "f16x2" and node.name == "_cast_kv_tile":
            node.body = [ast.Return(value=ast.Name(id="data", ctx=ast.Load()))]
        elif node.name != "reduce_segments":
            functions[i] = Precision("ieee" if mode == "f16x2_k64" else mode).visit(node)
    # Keep the pinned reduce_segments body unchanged for every mode.
    if mode == "f16x2":
        functions.extend(ast.parse(F16_HELPER).body)
    source = "\n\n".join(ast.unparse(ast.fix_missing_locations(n)) for n in functions)
    header = """# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
# Authors: Burkhard Ringlein <ngl@zurich.ibm.com>
# Jan van Lunteren <jvl@zurich.ibm.com>
# Chih-Chieh Yang <chih.chieh.yang@ibm.com>
# Thomas Parnell <tpa@zurich.ibm.com>
# Modified by the native Gemma4 research project: isolated JIT extraction,
# explicit dot precision; optional compensated FP16 / tiled K64 main.
# See provenance.json and LICENSE copied alongside this generated module.
import triton
import triton.language as tl
from types import SimpleNamespace
float8_info = SimpleNamespace(min=-448.0, max=448.0)
is_batch_invariant = False

"""
    return header + source + "\n"


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--precision", choices=("ieee", "bf16x6", "f16x2", "f16x2_k64"), default="ieee")
    parser.add_argument("--tile", type=int, choices=(16, 32), default=32)
    parser.add_argument("--warps", type=int, choices=(4, 8, 16), default=8)
    parser.add_argument("--splits", type=int, choices=(16, 32, 64), default=16)
    parser.add_argument("--output-dir", type=Path)
    parser.add_argument("--emit-only", action="store_true", help="Generate source/provenance without importing Triton")
    args = parser.parse_args()
    out = args.output_dir or ROOT / f"build/vllm-aot-{args.precision}-t{args.tile}-w{args.warps}-s{args.splits}"
    out = out.resolve()
    if out.exists() and any(out.iterdir()):
        parser.error("Output directory must be empty; preserve previous experiment artifacts")
    out.mkdir(parents=True, exist_ok=True)
    provenance_path = ROOT / "third_party/vllm/provenance.json"
    provenance = json.loads(provenance_path.read_text())
    (out / "kernels.py").write_text(extract(provenance, args.precision))
    shutil.copyfile(provenance_path, out / "provenance.json")
    license_path = ROOT / provenance["license"]["path"]
    if sha256(license_path) != provenance["license"]["sha256"]:
        raise ValueError("Pinned Apache license hash mismatch")
    shutil.copyfile(license_path, out / "LICENSE")
    (out / "precision.txt").write_text(("f16x2_compensated" if args.precision.startswith("f16x2") else args.precision) + "\n")
    manifest = dict(status="SOURCE_ONLY", gpu_execution="NOT_RUN", production_adoption=False,
                    arguments=vars(args), python=platform.python_version(), builder_sha256=sha256(Path(__file__)),
                    target=dict(backend="hip", arch="gfx1100", warp_size=32),
                    environment={k:v for k,v in os.environ.items() if k.startswith(("TRITON_", "LLVM_", "AMDGCN_", "HIPCC_"))},
                    versions={})
    for package in ("triton", "torch"):
        try:
            manifest["versions"][package] = importlib.metadata.version(package)
        except importlib.metadata.PackageNotFoundError:
            manifest["versions"][package] = "NOT_INSTALLED"
    manifest["artifacts"] = {p.name:sha256(p) for p in out.iterdir() if p.is_file()}
    dump(out / "build_manifest.json", manifest)
    if args.emit_only:
        print(out)
        return
    import triton
    from triton.compiler import ASTSource
    from triton.backends.compiler import GPUTarget
    spec = importlib.util.spec_from_file_location("g4_vllm_research_aot", out / "kernels.py")
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    pointers = {"output_ptr":"*fp32", "query_ptr":"*fp32", "key_cache_ptr":"*fp16", "value_cache_ptr":"*fp16",
                "block_tables_ptr":"*i32", "seq_lens_ptr":"*i32", "query_start_len_ptr":"*i32",
                "segm_output_ptr":"*fp32", "segm_max_ptr":"*fp32", "segm_expsum_ptr":"*fp32"}
    constants = dict(scale=1., num_query_heads=16, num_queries_per_kv=8, block_table_stride=2048,
        query_stride_0=8192, query_stride_1=512, output_stride_0=8192, output_stride_1=512,
        BLOCK_SIZE=16, TILE_SIZE=args.tile, HEAD_SIZE=512, HEAD_SIZE_PADDED=512, USE_CAUSAL=True,
        stride_k_cache_0=16384, stride_k_cache_1=1024, stride_k_cache_2=512, stride_k_cache_3=1,
        stride_v_cache_0=16384, stride_v_cache_1=1024, stride_v_cache_2=512, stride_v_cache_3=1,
        BLOCK_Q=2, num_seqs=2, BLOCK_M=16, NUM_SEGMENTS_PER_SEQ=args.splits, IS_3D=True,
        FP8_MIN=-448., FP8_MAX=448., CHUNK_LOOKBACK=-1, CHUNK_SIZE=-1)
    compiled_metadata = {}
    for name in ("kernel_unified_attention", "reduce_segments"):
        fn = getattr(module, name)
        runtime = {k:pointers[k] for k in fn.arg_names if k in pointers}
        constexprs = {k:constants.get(k, 0) for k in fn.arg_names if k not in runtime}
        signature = {k:runtime.get(k, "constexpr") for k in fn.arg_names}
        options = dict(num_warps=args.warps if name == "kernel_unified_attention" else 4,
                       num_stages=1, enable_fp_fusion=True, allow_flush_denorm=False)
        begin = time.monotonic()
        compiled = triton.compile(ASTSource(fn=fn, signature=signature, constexprs=constexprs),
                                  target=GPUTarget("hip", "gfx1100", 32), options=options)
        meta = compiled.metadata._asdict()
        meta.update(runtime_parameters=[dict(name=k, type=runtime[k]) for k in fn.arg_names if k in runtime],
                    signature=signature, constants=constexprs, compile_options=options,
                    build_seconds=time.monotonic()-begin)
        dump(out / (name + ".json"), meta)
        (out / (name + ".hsaco")).write_bytes(compiled.asm["hsaco"])
        (out / (name + ".amdgcn")).write_text(compiled.asm["amdgcn"])
        compiled_metadata[name] = meta
        print(name, "compiled", flush=True)
    a, b = compiled_metadata.values()
    (out / "launch_config.txt").write_text(
        f"kernel_unified_attention {a['num_warps']*32} {a['shared']} 3 2 {args.splits}\n"
        f"reduce_segments {b['num_warps']*32} {b['shared']} 2 16 1\n")
    manifest.update(status="COMPILED_NOT_RUN", triton_version=triton.__version__, kernels=compiled_metadata)
    manifest["artifacts"] = {p.name:sha256(p) for p in out.iterdir() if p.is_file() and p.name != "build_manifest.json"}
    dump(out / "build_manifest.json", manifest)
    print(out)


if __name__ == "__main__":
    main()
