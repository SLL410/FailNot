# Realistic EN->KO Translation Fixtures (Exact P=10,000 Tokens)

Four distinct, non-repeating long-form English technical manuals formatted for `g4::Tokenizer::encode_chat_user` (pinned Gemma 4 no-thinking chat template) at **exact 10,000 tokens per session**, designed for realistic P=10,000 / G=5,000 translation benchmarking at concurrency B=1, B=2, and B=4.

## Inventory & Provenance

| File | Domain | Local Source Document | Chat-Wrapped Tokens | SHA256 |
|---|---|---|---:|---|
| `01_tls_networking.txt` | TLS/SSL Cryptography & Networking | `/usr/share/doc/nodejs/api/tls.md` (MIT) | 10,000 | `4eb2ef489f082b75afa433e02994d0a21f96cb5058be98b7a830dd8a541eff41` |
| `02_libpng_graphics.txt` | PNG Image Engineering Manual | `/usr/share/doc/libpng16-16t64/libpng-manual.txt.gz` (libpng) | 10,000 | `a7d512c8618dcb4c5fcff600afa2d959d7aa1f4db0ce2a622a6b95e666201691` |
| `03_x11_protocol.txt` | X11 Window System Protocol | `/usr/share/doc/xproto/x11protocol.txt.gz` (MIT/X11) | 10,000 | `cb5c3344ba03bb1c003b25ec25db8d703b911b7784626a55ea158db638102b87` |
| `04_accessibility_manual.txt` | Assistive Technology Reference | `/usr/share/doc/brltty/English/BRLTTY.txt.gz` (GPL/LGPL docs) | 10,000 | `a005992f6a4818d1f2d8402b98789653a2d4abad1094d40a6bdf293eabb3f702` |

## Usage

```bash
# Verify exact token counts (CPU-only, no GPU needed):
./build/g4_engine_bench --model gemma-4-26B-A4B-it-qat-heretic-UD-Q4_K_XL.gguf \
  --concurrency 4 --prompt-tokens 10000 --generated-tokens 5000 --context 16384 \
  --diagnostic check --prompt-dir tools/fixtures/translation_en_ko_p10k --chat-user --check-prompts-only

# Run 5-trial P=10,000 / G=5,000 realistic translation benchmark (B=1, 2, or 4):
/opt/gemma4-rocm10.2/run-7900xtx ./build/g4_engine_bench \
  --model gemma-4-26B-A4B-it-qat-heretic-UD-Q4_K_XL.gguf \
  --backend packed4 --kv-format f16 --execution batched_decode \
  --decode-graph --fast-attention --tiled-prefill-attention \
  --local-attention-splits 32 --global-attention-splits 32 \
  --prefill-backend wmma --native-prefill-chunk 512 --prefill-chunk 10000 \
  --concurrency 4 --prompt-tokens 10000 --generated-tokens 5000 --context 16384 \
  --prompt-dir tools/fixtures/translation_en_ko_p10k --chat-user \
  --repetitions 5 --warmup 1 --diagnostic translation-p10k-g5k \
  --output reports/translation-b4-p10k-g5k.jsonl
```

Add `--dump-output <dir>` (opt-in only; disabled by default so user/fixture text is never logged in telemetry) to save the final trial's decoded Korean translations and token IDs for quality inspection.
