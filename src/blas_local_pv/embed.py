from pathlib import Path
import sys

data = Path(sys.argv[1]).read_bytes()
name = sys.argv[3] if len(sys.argv) > 3 else "local_pv_image"
lines = [", ".join(f"0x{byte:02x}" for byte in data[i:i+16]) for i in range(0, len(data), 16)]
Path(sys.argv[2]).write_text(
    "#pragma once\nnamespace g4::gpu::detail {\nalignas(16) inline constexpr unsigned char " + name + "[] = {\n"
    + ",\n".join(lines) + "\n};\n}\n"
)
