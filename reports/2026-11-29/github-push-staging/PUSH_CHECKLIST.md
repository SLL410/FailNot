# GitHub Push Checklist

No commits or remote pushes have been performed yet. When ready to publish:

## 1. Decide Runtime Default
- Currently `G4_FP16_PREFILL_FAST_WMMA` defaults to `0` (0-bit-exact FP32 ordered path, `~1,880 tok/s` P=10k) in `src/model.cpp`.
- Keep `0` if you want strict 0-bit-exactness by default with opt-in `G4_FP16_PREFILL_FAST_WMMA=1`, or promote `skip0_2pass_both` (`3,561–3,617 tok/s`) before committing.

## 2. Verify Clean Tree & Exclusions
Ensure large local artifacts are NOT staged:
- Model weights (`*.gguf`)
- Build trees (`build-candidate/`, `build-ggml/`, `build-kv-audit/`)
- Any temporary scratch files in `/tmp/`

Check `.gitignore` and review tracked changes:
```bash
git status --short
git diff --stat
```

## 3. Suggested Commit Grouping (Optional)
1. **Engine core & tests**:
   ```bash
   git add .gitignore CMakeLists.txt THIRD_PARTY.md include/ src/ tests/ tools/
   ```
2. **Reports & handoff documentation** (select only the dated reports you want in version control):
   ```bash
   git add reports/2026-11-28/fp16-kv.md reports/2026-11-28/fp16-prefill-handoff.md \
           reports/2026-11-29/external-prefill-comparison.json \
           reports/2026-11-29/github-push-staging/
   ```

## 4. Final Pre-Push Verification
```bash
source /opt/gemma4-rocm10.2/env.sh
cmake --build build-candidate -j8
flock /tmp/g4-gpu-sprint.lock /opt/gemma4-rocm10.2/run-7900xtx \
  ctest --test-dir build-candidate --output-on-failure
```

## 5. Commit & Push (Manual When Ready)
```bash
git commit -m "Fix FP16-KV prefill precision and optimize native ROCm 10.2 Gemma 4 engine"
git push origin <branch>
```
