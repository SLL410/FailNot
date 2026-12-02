# Vision Projector (`mmproj`) Directory

Place optional Gemma 4 vision projector (`mmproj`) `.gguf` files (or symlinks to them) in this directory.
All `*.gguf` files inside `mmproj/` are ignored by Git so large checkpoints are never committed.

## Opt-in Multimodal Usage

- **Text-only by default (`+0 B` VRAM):** Omitting `--mmproj` keeps FailNot strictly text-only even when `.gguf` files exist in this directory.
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
