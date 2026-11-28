"""Specialize the upstream FP32 inner loop to the saturated D256 ring."""
import argparse
import re
from pathlib import Path

args = argparse.ArgumentParser(description=__doc__)
args.add_argument("output", type=Path)
output = args.parse_args().output
s = Path(__file__).with_name("kernel8_batched_gmem.s").read_text()
revision = "abf7530c379b5d37a5976dafd72e3197de74739e"
s = f"; MIT, Copyright (c) 2025 seb-v, see LICENSE. Upstream {revision}\n" + s
d, rows, keys = 256, 1024, 1535
s = s.replace(";; Init code for matrix A and B buffer Loads  - START",
              f"""s_mov_b32 s56, {d}
    s_mov_b32 s57, {keys}
    ;; Each 128-row query block starts the 1024-position window at
    ;; its earliest query. Their full union is 1087 positions wide.
    s_lshl_b32 s58, s15, 6
    s_lshl_b32 s59, s58, 2
    s_lshl_b32 s60, s58, 10
    s_mul_i32 s17, s16, {rows * keys * 4}
    s_add_u32 s17, s17, s59
    s_mul_i32 s18, s16, {d * keys * 4}
    s_add_u32 s18, s18, s60
    s_mul_i32 s16, s16, {rows * d * 4}
    ;; Init code for matrix A and B buffer Loads  - START""")
key = "\ts_waitcnt lgkmcnt(0)\n\n\t; Matrix B offsets:"
assert s.count(key) == 1
s = s.replace(key, """\ts_waitcnt lgkmcnt(0)
    s_add_u32 s20, s20, s17
    s_addc_u32 s21, s21, 0
    s_add_u32 s22, s22, s18
    s_addc_u32 s23, s23, 0

    ; Matrix B offsets:""")
s = re.sub(r"(s_add_u32 s(?:24|26|28|30|32|34|36|38), s22, )(0x[0-9a-f]+)",
           lambda m: m[1] + hex(int(m[2], 16) // 0x4000 * d * 4), s)
s = re.sub(r"(s_add_u32 s(?:40|42|44|46|48|50|52|54), s20, )(0x[0-9a-f]+)",
           lambda m: m[1] + hex(int(m[2], 16) // 0x40000 * 16 * keys * 4), s)
s = s.replace("s_lshl_b32 s19, s15, 19", f"s_mul_i32 s19, s15, {128 * keys}")
s = s.replace("v_lshlrev_b32_e32 v1, 12, v1", "v_mul_lo_u32 v1, v1, s57")
s = s.replace("v_add_nc_u32_e32 v203, 0x20000, v203", f"v_add_nc_u32_e32 v203, {hex(8 * d * 4)}, v203")
s = s.replace("v_mul_lo_u32 v119, v22, s4", "v_mul_lo_u32 v119, v22, s57")
s = s.replace("s_lshl_b32 s7, s4, 4", "s_lshl_b32 s7, s57, 4")
split = s.index(".LBB0_13: ")
entry, exit = s[:split], s[split:]
entry = re.sub(r"(v_add_nc_u32_e32 v(?:3|7|2|11|13|15|4), )s4(?=,)", r"\g<1>s56", entry)
exit = re.sub(r"\bs4\b", "s56", exit)
def zero_c_load(match):
    reg = int(match[1])
    return (f"\tv_dual_mov_b32 v{reg}, 0 :: v_dual_mov_b32 v{reg+1}, 0\n"
            f"\tv_dual_mov_b32 v{reg+2}, 0 :: v_dual_mov_b32 v{reg+3}, 0")
exit, n = re.subn(r"^\s*global_load_b128 v\[(\d+):\d+\], v\[\d+:\d+\], off",
                  zero_c_load, exit, flags=re.MULTILINE)
assert n == 32
s = entry + exit
key = "\ts_waitcnt lgkmcnt(0)\n\tv_add_nc_u32_e32 v3, s56, v1"
assert s.count(key) == 1
s = s.replace(key, """\ts_waitcnt lgkmcnt(0)
    s_add_u32 s8, s8, s17
    s_addc_u32 s9, s9, 0
    s_add_u32 s10, s10, s18
    s_addc_u32 s11, s11, 0
    s_add_u32 s0, s0, s16
    s_addc_u32 s1, s1, 0
    ;; The final seven keys are processed by the native scalar epilogue
    ;; after the matrix tile. All panel loads remain within a full slab.
    s_cmp_eq_u32 s15, 7
    s_cselect_b32 s4, 1080, s4
\tv_add_nc_u32_e32 v3, s56, v1""")
s = s.replace(".amdhsa_system_sgpr_workgroup_id_z 0", ".amdhsa_system_sgpr_workgroup_id_z 1")
s = s.replace(".amdhsa_next_free_sgpr 16", ".amdhsa_next_free_sgpr 64")
s = s.replace(".sgpr_count:     60", ".sgpr_count:     64")
s = re.sub(r"(?<![\w.])kernel(?!\w)", "g4_local_d256_pv", s)
output.write_text(s)
