# Gemma 4 26B-A4B 네이티브 HIP 엔진 — Windows x64 포터블

**언어**: [English](README.md) | **한국어** | [日本語](README.ja.md) | [简体中文](README.zh-CN.md)

**AMD RDNA3 (`gfx1100`, wave32)** GPU 대상 **Gemma 4 26B-A4B** (`Q4_0` GGUF) 네이티브 Windows x64 HIP 포트 및 독립 실행형 포터블 ZIP 패키저입니다.

- **순수 자기회귀 및 원본 모델 구조 보존**: 드래프팅/투기적 디코딩 미사용(`draft_enabled: false`, MTP 텐서 `0`개), 전체 30층(로컬 1024 슬라이딩 윈도우 링 25층 + 글로벌 풀 어텐션 5층), 128개 라우팅 전문가(`top-8`), 원본 `Q4_0` 가중치, FP32 정규화/RoPE/소프트맥스/누적을 유지하며 CPU 오프로드나 컨텍스트 절단이 없습니다.
- **디바이스 Paged 글로벌 KV 캐시 및 K/V 독립 양자화**: 선택형 64-토큰 공유 Paged 글로벌 KV 풀(`--paged-kv`, `--kv-pool-tokens <N|auto>`)로 동시 세션 간 글로벌 KV 용량을 유연하게 공유하고 `reset()` 시 즉시 회수하며, `--kv-k-format` / `--kv-v-format`(`f16`, `q8_0`, `q4_0`)으로 최대 **256K** 컨텍스트를 지원합니다.
- **OpenAI 호환 HTTP/SSE 서버, 추론(Thinking) 제어 및 Tool Calling**: 내장 `failnot-server.exe` (기본 `http://127.0.0.1:8080`)에서 `/v1/chat/completions` (SSE 스트리밍), `/v1/completions`, `/v1/models`, `/health`, 4세션 연속 배칭, Thinking ON/OFF(`--thinking`, `enable_thinking`) 및 `reasoning_content` 분리·`--thinking-budget <N>` 강제 종료, Gemma 4 Tool Calling(`tools` / `tool_calls`), GPU repeat/presence/frequency 페널티를 지원합니다.
- **Windows 포트 주요 특징**: Win32 메모리 매핑 GGUF 로더(15 GB 이상 지원), 내장 C++20 SHA-256, 실행 파일·HIP/rocBLAS/hipBLASLt DLL·Tensile 커널 테이블·배치 런처를 일괄 번들링하는 로컬 포터블 ZIP 패키저(`scripts/build_windows_portable.ps1`).

---

## 실행 환경 및 빠른 시작 (Windows 10/11 x64)

### 요구 사항
- **GPU**: 최신 AMD Adrenalin 드라이버가 설치된 AMD RDNA3 `gfx1100` (wave32, 예: Radeon RX 7900 XTX 24 GB)
- **실행 환경**: Visual C++ 2022 재배포 가능 패키지 (x64) + 호환 Gemma 4 26B-A4B `Q4_0` GGUF 체크포인트
- **로컬 빌드**: AMD HIP SDK / ROCm for Windows (`clang++`, `ld.lld`, `rocBLAS`, `hipBLASLt`), CMake >= 3.25, Ninja, Python 3

### 로컬 포터블 ZIP 빌드
```powershell
.\scripts\build_windows_portable.ps1
# HIP SDK 경로를 직접 지정할 경우:
.\scripts\build_windows_portable.ps1 -HipPath "C:\Program Files\AMD\ROCm\6.4"
```
출력물: `dist\gemma4-26b-a4b-win64-portable\` 및 `dist\gemma4-26b-a4b-win64-portable.zip`.

### 포터블 번들 실행
```bat
:: OpenAI 호환 HTTP/SSE 서버 실행 (기본 http://127.0.0.1:8080, 4세션 Paged KV)
serve_gemma4.bat C:\path\to\model.gguf ^
  --host 127.0.0.1 --port 8080 --sessions 4 --context 262144 ^
  --paged-kv --kv-pool-tokens 262144

:: 단발 CLI 추론 (--thinking, --thinking-budget N, --system, --tools-json 지원)
run_gemma4.bat C:\path\to\model.gguf ^
  --sessions 1 --context 16384 --diagnostic run --chat --max-output 256 ^
  --text "Translate into Korean: The meeting starts at nine tomorrow morning."

:: 벤치마크
bench_gemma4.bat C:\path\to\model.gguf --greedy
```

### 주요 실행 옵션
- **프리필**: 기본값 `skip0` (무손실 2-pass FP16 WMMA) | `set G4_ULTRA_FAST=1` (`skip3`, 1.5배 고속) | `set G4_FP16_PREFILL_FAST_WMMA=0` (0-bit 정확 FP32)
- **추론 및 툴 콜링**: `--thinking` / `--no-thinking` (기본 OFF, API `chat_template_kwargs.enable_thinking`), `--thinking-budget <N>` (N토큰 도달 시 `<channel|>` 강제 종료 후 답변), `--system <text>`, OpenAI `tools` / `tool_calls`
- **샘플링**: `failnot-server.exe`는 공식 Gemma 4 기본값(`--temp 1.0 --top-k 64 --top-p 0.95 --repeat-penalty 1.0`) 적용; `--min-p`, `--presence-penalty`, `--frequency-penalty`, `--stop`, `--greedy` 지원
- **KV 캐시**: `--kv-format <f16|q8_0|q4_0>`, `--kv-k-format <fmt>`, `--kv-v-format <fmt>`, `--paged-kv --kv-pool-tokens <N|auto>`

---

## 권장 설정 (싱글카드 24 GB 기준)

Windows 데스크톱(DWM/브라우저가 GPU 공유)에서는 여유 VRAM을 최소 `3~4 GiB` 이상 확보하는 데스크톱 안전 프리셋을 권장합니다.

| 배치 | 목표 컨텍스트 | 권장 플래그 | 실측 VRAM (사용 / 여유) | 비고 |
|---:|---|---|---:|---|
| **B=1** | 최대 **256K** | `--kv-format f16` *(기본값)* | `19,462 / 5,098 MiB` | 무손실 FP16 + 최고 디코드 속도 (`227.8 tok/s`) |
| **B=2** | 최대 **256K** | `--kv-format q8_0` *(데스크톱)* / `--kv-k-format f16 --kv-v-format q8_0` *(품질)* | `19,802 / 4,758 MiB` / `22,342 / 2,218 MiB` | `f16/q8_0`은 10K EN→KO `65/65` 완전 일치 |
| **B=4** | 혼합 최대 **256K** *(Paged)* | `--kv-format f16 --paged-kv --kv-pool-tokens 262144` *(데스크톱)* / `auto` *(474K)* | `20,384 / 4,176 MiB` / `24,398 / 162 MiB` | 4세션 간 무손실 FP16 동적 공유 (`524.0–524.6 tok/s`) |
| **B=4** | 혼합 최대 **256K** *(Paged)* | `--kv-format q8_0 --paged-kv --kv-pool-tokens 524288` *(데스크톱)* | `20,134 / 4,426 MiB` | 4세션 512K Q8_0 풀 공유 (`505.0 tok/s`) |
| **B=4** | 전체 **4 × 200K** | `--kv-k-format q8_0 --kv-v-format q4_0` *(데스크톱)* / `q8_0/q8_0` *(단독 GPU)* | `20,892 / 3,668 MiB` / `22,994 / 1,566 MiB` | 4세션 동시 200K 수용 (`476.4` / `508.5 tok/s`) |
| **B=4** | 전체 **4 × 256K** | `--kv-format q4_0` *(데스크톱)* / `--kv-k-format q8_0 --kv-v-format q4_0` *(단독 GPU)* | `20,154 / 4,406 MiB` / `22,864 / 1,696 MiB` | 단일 카드 1,048,576 토큰 수용 (`491.1` / `475.8 tok/s`) |

---

## 대표 성능 (참고 — Linux 실측)

동일 엔진 코드베이스 기준 단독 **AMD Radeon RX 7900 XTX (`gfx1100`, 24,560 MiB VRAM)**, Linux ROCm, 공식 Unsloth `gemma-4-26B-A4B-it-qat-UD-Q4_K_XL.gguf` (`Q4_0`, MTP `0`개, `--decode-graph`, `--greedy`) 실측. 테스트 스위트: `ctest` **30/30 PASS**.

| 워크로드 | 모드 / KV 설정 | Warm 프리필 (tok/s) | Warm 디코드 (tok/s) | VRAM (사용 / 여유) | 일치도 / 비고 |
|---|---|---:|---:|---:|---|
| `10K EN→KO` (`B=1`, `C=16K`) | 기본 (`skip0`), `f16/f16` | 4,131.7 | **214.4** | 14,662 / 9,898 MiB | `MODE=0` 대비 **65/65** (5회 중앙값) |
| `10K EN→KO` (`B=4`, `C=16K`) | 기본 (`skip0`), `f16/f16` | 4,084.7 | **434.9** | 16,542 / 8,018 MiB | 5회 중앙값 |
| `10K EN→KO` (`B=1`, `C=16K`) | 초고속 (`skip3`), `f16/f16` | **6,298.0** | **214.8** | 14,662 / 9,898 MiB | `MODE=0` 대비 54/65 (5회 중앙값) |
| `10K EN→KO` (`B=4`, `C=16K`) | 초고속 (`skip3`), `f16/f16` | **6,280.5** | **435.1** | 16,542 / 8,018 MiB | 5회 중앙값 |
| `10K EN→KO` (`B=1`, `C=16K`) | 기본, `f16/f16` + `--paged-kv` | 4,171.9 | **211.8** | 14,664 / 9,896 MiB | 연속 캐시 대비 **65/65** 완전 일치 |
| `10K EN→KO` (`B=1`, `C=16K`) | 기본, `f16/q8_0` | 4,131.8 | **175.3** | 14,512 / 10,048 MiB | `f16/f16` 대비 **65/65** 완전 일치 |
| `128K 장문` (`B=1`, `P=131K`) | 기본 / 초고속, `f16/f16` | 2,389.4 / **2,987.9** | **130.0** / **130.4** | 16,906 / 7,654 MiB | 128K 깊이 디코드 |
| `20K 장문 생성` (`B=1` / `B=4`) | 기본, `f16/f16` (`P=1K`) | 4,502.0 / 4,526.1 | **211.5** / **503.4** | 14,830 / 15,918 MiB | `G=20,000` / `G=5,000×4` |
| `Paged 풀` (`B=4`, `C=256K`) | `f16/f16`, `--kv-pool-tokens 262144` | 4,661.6 | **524.0** | 20,384 / 4,176 MiB | 4,096페이지 공유 (`P=1K / G=64`) |
| `Paged 풀` (`B=4`, `C=256K`) | `q8_0/q8_0`, `--kv-pool-tokens 524288` | 4,631.4 | **505.0** | 20,134 / 4,426 MiB | 8,192페이지 공유 (`P=1K / G=64`) |
| `4 × 200K` (`B=4`, `C=200K`) | 기본, `q8_0/q8_0` | 4,626.2 | **508.5** | 22,994 / 1,566 MiB | 싱글카드 `4 × 200K` (`P=1K / G=64`) |
| `논그리디` (`B=1`, `P=1K`) | 기본 샘플러 vs `--greedy` | — | **223.0** vs 223.9 | 14,422 MiB (`+0 MiB`) | 스텝 오버헤드 `0.4%` (`G=128`) |

> **Linux 사용자**: [`gemma4-26b-a4b`](https://github.com/SLL410/FailNot/tree/gemma4-26b-a4b) 브랜치 및 [GitHub Releases](https://github.com/SLL410/FailNot/releases)를 참고하세요.
