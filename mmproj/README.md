# Vision Projector (`mmproj`) Directory

Place optional Gemma 4 or Qwen4 (`qwen3vl_merger`, still images only) vision projector (`mmproj`) `.gguf` files (or symlinks to them) in this directory.
All `*.gguf` files inside `mmproj/` are ignored by Git so large checkpoints are never committed.

## Opt-in Multimodal Usage

- **Text-only by default (`+0 B` VRAM):** Omitting `--mmproj` keeps FailNot strictly text-only even when `.gguf` files exist in this directory.
- **Dynamic vision residency (`--vision dynamic`):** Keeps projector weights in pinned host RAM (`0 B` persistent GPU weight/scratch arena) and allocates GPU space only while encoding images. On **Qwen4-35B** with a VMM-capable ROCm driver, it can borrow up to `1,588 MiB` from the MoE expert cache when free VRAM is tight. On **Gemma 4** (or non-VMM drivers such as Windows WDDM), it allocates transiently from free VRAM via `hipMalloc`—when pairing with `--kv-pool-tokens auto`, keep headroom via an explicit `--kv-pool-tokens` or `--vram-reserve-mib`:
  ```bash
  failnot-server --mmproj auto --vision dynamic
  g4_infer --mmproj auto --vision dynamic --image photo.png --text "Describe this image."
  ```
- **Auto-select (single projector):** Pass `--mmproj auto` when this directory contains exactly one `.gguf` file:
  ```bash
  failnot-server --mmproj auto
  g4_infer --mmproj auto --image photo.png --text "Describe this image."
  ```
- **Select by name or explicit path:** Pass a filename (with or without `.gguf`), a unique case-insensitive basename/stem, or an explicit file path:
  ```bash
  failnot-server --mmproj mmproj-gemma-4-26b-a4b-f16
  failnot-server --mmproj /absolute/path/to/mmproj.gguf
  ```
- **Override directory:** Pass `--mmproj-dir <DIR>` or set `G4_MMPROJ_DIR=<DIR>`. By default, FailNot checks `./mmproj` relative to the current working directory first, then `<executable-dir>/mmproj`.
