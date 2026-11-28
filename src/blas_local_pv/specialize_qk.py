"""Specialize the pinned gfx1100 FP32 GEMM to masked D256 QK."""
import argparse
import re
from pathlib import Path

parser = argparse.ArgumentParser(description=__doc__)
parser.add_argument("output", type=Path)
args = parser.parse_args()
s = Path(__file__).with_name("kernel8_batched_gmem.s").read_text()
s = "; MIT, Copyright (c) 2025 seb-v, see LICENSE. Upstream abf7530c379b5d37a5976dafd72e3197de74739e.\n" + s
dim, rows, keys, key_pitch = 256, 1024, 1535, 1536

s = s.replace(";; Init code for matrix A and B buffer Loads  - START", f"""s_lshr_b32 s57, s15, 1
    ;; A reordered query block pairs two 64-row groups with the same
    ;; rocBLAS stagger. Its valid key interval intersects nine 128-key tiles.
    s_add_u32 s14, s14, s57
    s_lshl_b32 s64, s57, 8
    s_and_b32 s58, s15, 1
    s_lshl_b32 s59, s58, 6
    s_add_u32 s64, s64, s59
    s_lshl_b32 s59, s58, 2
    s_add_u32 s58, s14, s59
    s_and_b32 s58, s58, 7
    s_lshl_b32 s58, s58, 5
    s_mul_i32 s59, s58, {key_pitch * 4}
    s_lshl_b32 s60, s58, 2
    s_mov_b32 s56, {key_pitch}
    s_mov_b32 s57, {keys}
    s_mul_i32 s17, s16, {rows * dim * 4}
    s_mul_i32 s18, s16, {key_pitch * dim * 4}
    s_mul_i32 s16, s16, {rows * keys * 4}
    ;; Init code for matrix A and B buffer Loads  - START""")

anchor = "\ts_waitcnt lgkmcnt(0)\n\n\t; Matrix B offsets:"
assert s.count(anchor) == 1
s = s.replace(anchor, """\ts_waitcnt lgkmcnt(0)
    s_add_u32 s20, s20, s17
    s_addc_u32 s21, s21, 0
    s_add_u32 s22, s22, s18
    s_addc_u32 s23, s23, 0

    ; Matrix B offsets:""")
s = re.sub(r"(s_add_u32 s(?:24|26|28|30|32|34|36|38), s22, )(0x[0-9a-f]+)",
           lambda m: m[1] + hex(int(m[2], 16) // 0x4000 * key_pitch * 4), s)
s = re.sub(r"(s_add_u32 s(?:40|42|44|46|48|50|52|54), s20, )(0x[0-9a-f]+)",
           lambda m: m[1] + hex(int(m[2], 16) // 0x40000 * 16 * dim * 4), s)
s = s.replace("s_lshl_b32 s19, s15, 19", "s_lshl_b32 s19, s15, 15")
s = s.replace("v_lshlrev_b32_e32 v1, 12, v1", "v_lshlrev_b32_e32 v1, 8, v1")
for reg, rotation in ((203, 59), (215, 60)):
    pat = rf"^(\s*v_lshlrev_b32_e32\s+v{reg},2, v{reg}[^\n]*)(?=\n)"
    s, n = re.subn(pat, rf"\1\n    v_add_nc_u32_e32 v{reg}, s{rotation}, v{reg}", s, flags=re.MULTILINE)
    assert n == 1
s = s.replace("v_add_nc_u32_e32 v203, 0x20000, v203", f"v_add_nc_u32_e32 v203, {hex(8 * key_pitch * 4)}, v203")
anchor = "\tv_add_nc_u32_e32 v215, 0x20, v215"
assert s.count(anchor) == 1
s = s.replace(anchor, anchor + f"""
    s_add_u32 s61, s58, s12
    s_cmp_eq_u32 s61, {dim - 8}
    s_cselect_b32 s62, {dim * key_pitch * 4}, 0
    s_cselect_b32 s63, {dim * 4}, 0
    v_subrev_nc_u32_e32 v203, s62, v203
    v_subrev_nc_u32_e32 v215, s63, v215
""")

entry, epilogue = s.split(".LBB0_13:                               ; %Flow1143", 1)
entry = re.sub(r"(v_add_nc_u32_e32 v(?:3|7|2|11|13|15|4), )s4(?=,)", r"\g<1>s56", entry)
anchor = "\ts_waitcnt lgkmcnt(0)\n\tv_add_nc_u32_e32 v3, s56, v1"
assert entry.count(anchor) == 1
entry = entry.replace(anchor, """\ts_waitcnt lgkmcnt(0)
    s_add_u32 s8, s8, s17
    s_addc_u32 s9, s9, 0
    s_add_u32 s10, s10, s18
    s_addc_u32 s11, s11, 0
    s_add_u32 s0, s0, s16
    s_addc_u32 s1, s1, 0
    s_add_u32 s8, s8, s60
    s_addc_u32 s9, s9, 0
    s_add_u32 s10, s10, s59
    s_addc_u32 s11, s11, 0
\tv_add_nc_u32_e32 v3, s56, v1""")
epilogue = re.sub(r"\bs4\b", "s57", epilogue)
# The two 64-row groups were adjacent in packed Q, and are 128 rows apart
# in the original scores. Each wave writes 32 adjacent rows.
original_rows = "v_add_nc_u32_e32 v0, s3, v0"
assert epilogue.count(original_rows) == 1
epilogue = epilogue.replace(original_rows, """v_and_b32_e32 v216, 64, v0
    v_add_nc_u32_e32 v0, v216, v0
    v_add_nc_u32_e32 v0, s64, v0""")

def zero_c(match):
    reg = int(match[1])
    return (f"\tv_dual_mov_b32 v{reg}, 0 :: v_dual_mov_b32 v{reg+1}, 0\n"
            f"\tv_dual_mov_b32 v{reg+2}, 0 :: v_dual_mov_b32 v{reg+3}, 0")

epilogue, n = re.subn(r"^\s*global_load_b128 v\[(\d+):\d+\], v\[\d+:\d+\], off",
                       zero_c, epilogue, flags=re.MULTILINE)
assert n == 32

stores = list(re.finditer(r"^\tglobal_store_b128 (v\[\d+:\d+\]), v\[(\d+):\d+\], off",
                           epilogue, flags=re.MULTILINE))
assert len(stores) == 32
# The two trailing 16-row subtiles each emit four column strips.
# In their fourth strip the final vector must store only three scores.
for i in reversed((12, 13, 14, 15, 28, 29, 30, 31)):
    m = stores[i]
    addr, vgpr = m[1], int(m[2])
    guard = f"""    v_cmp_eq_u32_e64 s61, 1436, v118
    s_mov_b32 s62, exec_lo
    s_andn2_b32 exec_lo, s62, s61
{m[0]}
    s_and_b32 exec_lo, s62, s61
    global_store_b96 {addr}, v[{vgpr}:{vgpr+2}], off
    s_mov_b32 exec_lo, s62"""
    epilogue = epilogue[:m.start()] + guard + epilogue[m.end():]
s = entry + ".LBB0_13:                               ; %Flow1143" + epilogue
s = s.replace(".amdhsa_system_sgpr_workgroup_id_z 0", ".amdhsa_system_sgpr_workgroup_id_z 1")
s = s.replace(".amdhsa_next_free_sgpr 16", ".amdhsa_next_free_sgpr 65")
s = s.replace(".sgpr_count:     60", ".sgpr_count:     65")
s = s.replace(".amdhsa_next_free_vgpr 216", ".amdhsa_next_free_vgpr 217")
s = s.replace(".vgpr_count:     216", ".vgpr_count:     217")
s = re.sub(r"(?<![\w.])kernel(?!\w)", "g4_local_d256_qk", s)
args.output.write_text(s)
