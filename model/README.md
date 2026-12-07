# Models Directory

Place Gemma 4 (`26B-A4B`, `31B`) or Qwen4 (`35B-A3B`) `.gguf` model checkpoints (or symlinks to them) in this directory.
Keep all shards of a split GGUF (e.g. `*-00001-of-00002.gguf`, `*-00002-of-00002.gguf`) in the same folder.
All `*.gguf` files inside `model/` are ignored by Git so large checkpoints are never committed.

## Discovery & CLI Usage

- **Auto-select (single model):** If this directory contains exactly one `.gguf` file, you can omit `--model` or pass `--model auto`:
  ```bash
  failnot-server
  g4_infer --text "Hello" --chat
  ```
- **Select by name or shorthand stem:** Pass a filename (with or without `.gguf`), a unique case-insensitive basename/stem, or an explicit file path:
  ```bash
  failnot-server --model gemma-4-26b-a4b-it-q4_0
  failnot-server --model /absolute/path/to/model.gguf
  ```
- **List discovered models and projectors:**
  ```bash
  failnot-server --list-models
  g4_infer --list-models
  ```
- **Override directory:** Pass `--model-dir <DIR>` or set `G4_MODEL_DIR=<DIR>`. By default, FailNot checks `./model` relative to the current working directory first, then `<executable-dir>/model`.
