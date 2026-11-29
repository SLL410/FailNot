# Gemma 4 26B-A4B 네이티브 HIP 엔진 — Windows x64 포터블

**언어**: [English](README.md) | **한국어** | [日本語](README.ja.md) | [简体中文](README.zh-CN.md)

**AMD Radeon RX 7900 XTX (`gfx1100`, RDNA3, 24 GB VRAM)** 대상 **Gemma 4 26B-A4B** (`Q4_0` GGUF) 네이티브 Windows 64비트 HIP 포트 및 독립 실행형 포터블 ZIP 패키저입니다.

- **드래프팅 / 투기적 디코딩 미사용**: MTP·드래프팅 없는 순수 자기회귀 디코딩만 사용합니다(`draft_enabled: false`, MTP 텐서 `0`개).
- **원본 모델 구조 완전 보존**: 전체 30개 레이어(로컬 1024 슬라이딩 윈도우 링 캐시 25층 + 글로벌 풀 어텐션 5층), 128개 라우팅 전문가(`top-8`), 원본 `Q4_0` 양자화, FP16 KV 캐시, FP32 잔차/정규화/RoPE/소프트맥스/누적/라우터 연산을 유지합니다. CPU 오프로드, 추가 양자화, 컨텍스트 절단이 없습니다.
- **제로-오버헤드 GPU 샘플러 (논그리디 기본값)**: 100% GPU 측 2-pass top-K / min-P / top-P / temperature 샘플러(`--decode-graph` 캡처 호환, 추가 VRAM `0 B`, 스텝당 `<0.8%` 오버헤드)를 기본 적용하며, 결정론적 `--greedy` 옵션을 선택할 수 있습니다.
- **메모리 최적화 워크스페이스 (`-1.0 GiB` VRAM 절감)**: 단일 `hipBLASLt` 핸들 공유, `rocBLAS` 지연 초기화, 프리필 단계별 버퍼 에일리어싱, 컴팩트 FP16 어텐션 스크래치, 2nd 프리필 레인 지연 할당을 적용해 24 GB VRAM에서 128K 단일 세션(`16.5 GiB` 사용, `7.5 GiB` 여유) 및 4세션 동시 `118,528` 컨텍스트를 수용합니다.
- **Windows 포트 주요 특징**:
  - Win32 메모리 매핑 GGUF 로더 (`CreateFileW` / `CreateFileMappingW` / `MapViewOfFile`, 15 GB 이상 체크포인트 지원)
  - `g4_engine_bench.exe` 내 순수 C++20 스트리밍 SHA-256 구현 (외부 해시 바이너리 불필요)
  - 포터블 ZIP 패키저 (`scripts/build_windows_portable.ps1`): `g4_infer.exe`, `g4_engine_bench.exe`, `g4_inspect.exe`, `g4_device_probe.exe`, HIP/rocBLAS/hipBLASLt DLL, Tensile 커널 테이블, 배치 런처 일괄 번들링
  - GitHub Actions 워크플로우 (`.github/workflows/build-windows-portable.yml`)로 `gemma4-26b-a4b-win64-portable.zip` 자동 빌드

---

## 실행 및 샘플링 모드

### 프리필 실행 모드
| 모드 | 환경변수 | 설명 |
|---|---|---|
| **기본값 (`skip0`)** | *(설정 불필요)* | Full 2-pass (`hi + lo/256`) Dense + MoE (`BN=64`, Fused GELU→FP16 분할) + FP16 WMMA Global/Local Attention (`hipBLASLt` `1982`/`1969`, FP32 소프트맥스 및 누적). |
| **초고속 모드 (`skip3`)** | `set G4_ULTRA_FAST=1` *(또는 `set G4_FAST_WMMA_SKIP_LO=3`)* | 1-pass `hi` Dense + MoE (`BN=64`, 8 KB LDS) + FP16 WMMA Global/Local Attention. |
| **0-Bit 정확 모드 (`MODE=0`)** | `set G4_FP16_PREFILL_FAST_WMMA=0` | 독립 FP16-KV 오라클과 비트 단위 일치하는 FP32 정렬 Dense/MoE 및 FP32 어텐션 경로. |

### 디코드 / 샘플링 모드 (`g4_infer.exe`, `g4_engine_bench.exe`)
| 모드 | CLI 플래그 | 설명 |
|---|---|---|
| **기본값 (논그리디)** | *(기본: `--temp 0.3 --top-k 64 --top-p 0.95 --min-p 0.05 --seed 42`)* | `(seed, session, position)` 기반 SplitMix64 RNG를 사용하는 GPU 측 top-K / min-P / top-P / temperature 샘플러. 번역 및 자연스러운 장문 생성에 적합합니다. |
| **그리디 (선택 옵션)** | `--greedy` *(또는 `--temp 0`)* | Softcap 로짓(`30.0 * tanh(x / 30.0)`) 기준 결정론적 argmax 디코딩. 정밀 회귀 테스트 및 결정론적 벤치마크에 사용합니다. |

---

## 요구 사항 및 빌드 (Windows 10/11 x64)

### 실행 환경 (포터블 ZIP)
- 최신 AMD Software: Adrenalin Edition 드라이버가 설치된 AMD Radeon RX 7900 XTX (`gfx1100`)
- Visual C++ 2022 재배포 가능 패키지 (x64)
- 로컬 체크포인트: `gemma-4-26B-A4B-it-qat-heretic-UD-Q4_K_XL.gguf`

### 로컬 포터블 ZIP 빌드
AMD HIP SDK / ROCm for Windows (`clang++`, `ld.lld`, `rocBLAS`, `hipBLASLt`), CMake >= 3.25, Ninja, Python 3 필요:

```powershell
.\scripts\build_windows_portable.ps1
# HIP SDK 경로를 직접 지정할 경우:
.\scripts\build_windows_portable.ps1 -HipPath "C:\Program Files\AMD\ROCm\6.4"
```

출력물:
- 포터블 디렉터리: `dist\gemma4-26b-a4b-win64-portable\`
- 포터블 아카이브: `dist\gemma4-26b-a4b-win64-portable.zip`

### 포터블 번들 실행
`gemma4-26b-a4b-win64-portable.zip` 압축 해제 후 실행:

```bat
:: 기본 모드 (skip0 + 논그리디 GPU 샘플링: temp=0.3, top_k=64, top_p=0.95, min_p=0.05)
run_gemma4.bat C:\path\to\gemma-4-26B-A4B-it-qat-heretic-UD-Q4_K_XL.gguf ^
  --sessions 1 --context 16384 --diagnostic run --chat --max-output 256 ^
  --text "Translate into Korean: The meeting starts at nine tomorrow morning."

:: 결정론적 그리디 모드
run_gemma4.bat C:\path\to\gemma-4-26B-A4B-it-qat-heretic-UD-Q4_K_XL.gguf ^
  --sessions 1 --context 16384 --diagnostic run --chat --max-output 256 --greedy ^
  --text "Hello"

:: 초고속 프리필 모드 (skip3)
set G4_ULTRA_FAST=1
run_gemma4.bat C:\path\to\gemma-4-26B-A4B-it-qat-heretic-UD-Q4_K_XL.gguf ^
  --sessions 1 --context 16384 --diagnostic run --chat --max-output 256 ^
  --text "Hello"

:: 벤치마크 (기본 5k 토큰, 결정론 실행 시 --greedy 추가)
bench_gemma4.bat C:\path\to\gemma-4-26B-A4B-it-qat-heretic-UD-Q4_K_XL.gguf --greedy
```

---

## 참고 벤치마크 및 측정 조건 (Linux ROCm 10.2 실측)

> **측정 플랫폼 안내**: 아래 모든 수치는 동일 엔진 코드베이스를 **Linux ROCm `10.2.0a20261022`** 및 단독 **AMD Radeon RX 7900 XTX (`gfx1100`, `24,560 MiB` VRAM)**에서 실측한 결과입니다(`ctest`: **25/25 PASS**).

### 공통 측정 조건
- **체크포인트**: `gemma-4-26B-A4B-it-qat-heretic-UD-Q4_K_XL.gguf` (SHA-256 `2f18525262c8c914cefffa79a0418188167daf9e841a5a315af4361e9e81f7fd`, `Q4_0` 266개 + `F32` 392개, MTP 0개)
- **플래그**: `--kv-format f16 --backend packed4 --prefill-backend wmma --native-prefill-chunk 1024 --prefill-chunk 1024 --fast-attention --tiled-prefill-attention --decode-graph --execution batched_decode --local-attention-splits 32 --global-attention-splits 32`

### 1. 실제 EN→KO P=10,000 / G=64 5회 반복 벤치마크 (`B=1, 2, 4`)
워크로드: 10,000토큰 영한 번역 문서 4종 (`tools/fixtures/translation_en_ko_p10k/`, `--chat-user`), `--context 16384`, `--warmup 1 --repetitions 5`, `--greedy`, 열평형 연속 측정.

#### 기본값 (`skip0`)
| 동시 세션 | Cold 프리필 (tok/s / ms) | Warm 프리필 중앙값 (최소–최대, tok/s / ms) | Warm 디코드 중앙값 (tok/s) | VRAM 사용 / 여유 |
|---:|---:|---:|---:|---:|
| B=1 | 4,100.2 (2,438.9 ms) | 4,087.5 (4,084.1–4,090.0 / 2,446.5 ms) | **214.9** | 14,662 / 9,898 MiB |
| B=2 | 4,081.5 (4,900.2 ms) | 4,073.0 (4,066.3–4,083.3 / 4,910.4 ms) | **324.6** | 15,288 / 9,272 MiB |
| B=4 | 4,080.7 (9,802.3 ms) | 4,056.2 (4,050.3–4,063.9 / 9,861.5 ms) | **437.5** | 16,542 / 8,018 MiB |

#### 초고속 모드 (`G4_ULTRA_FAST=1` / `skip3`)
| 동시 세션 | Cold 프리필 (tok/s / ms) | Warm 프리필 중앙값 (최소–최대, tok/s / ms) | Warm 디코드 중앙값 (tok/s) | VRAM 사용 / 여유 |
|---:|---:|---:|---:|---:|
| B=1 | 6,303.8 (1,586.3 ms) | 6,284.1 (6,272.9–6,298.0 / 1,591.3 ms) | **214.4** | 14,662 / 9,898 MiB |
| B=2 | 6,306.1 (3,171.6 ms) | 6,271.2 (6,269.3–6,282.0 / 3,189.2 ms) | **325.3** | 15,288 / 9,272 MiB |
| B=4 | 6,288.7 (6,360.6 ms) | 6,256.4 (6,245.2–6,263.2 / 6,393.4 ms) | **436.7** | 16,542 / 8,018 MiB |

### 2. 128K 장문 프리필 및 디코드 (`P=131,072`, `G=64`, `B=1`)
- **측정 조건**: `--concurrency 1 --context 131200 --prompt-tokens 131072 --generated-tokens 64 --ignore-eos --warmup 1 --repetitions 1`.

| 모드 | Cold 프리필 (tok/s / 초) | Warm 프리필 (tok/s / 초) | 128K 깊이 디코드 (tok/s) | VRAM 사용 / 여유 |
|---|---:|---:|---:|---:|
| **기본값 (`skip0`)** | **2,442.5** (53.66 s) | **2,413.2** (54.31 s) | **131.5** | 16,906 / 7,654 MiB |
| **초고속 (`G4_ULTRA_FAST=1`)** | **3,015.9** (43.46 s) | **3,000.0** (43.69 s) | **132.2** | 16,906 / 7,654 MiB |

### 3. 20K 장문 디코드 (`기본값 skip0`)
- **측정 조건**: `--ignore-eos --warmup 0 --repetitions 1`, `P=1,024`.

| 구성 | 총 생성 토큰 | 프리필 (tok/s / 초) | 합산 디코드 (tok/s / 소요 시간) | VRAM 사용 / 여유 |
|---|---:|---:|---:|---:|
| `B=1`, `G=20,000`, `--context 24576` | 20,000 tok | 4,534.5 (0.23 s) | **213.5 tok/s** (93.70 s) | 14,830 / 9,730 MiB |
| `B=4`, `G=5,000 × 4`, `--context 8192` | 20,000 tok | 4,523.9 (0.91 s) | **473.4 tok/s** (42.25 s) | 15,918 / 8,642 MiB |

### 4. 논그리디 기본값 vs 그리디 디코드 오버헤드 (`B=1`, `P=1,024`, `G=128`)
- **측정 조건**: `--context 4096 --ignore-eos --warmup 1 --repetitions 5`, `--decode-graph`, 기본값 `skip0`.

| 샘플링 모드 | Warm 디코드 중앙값 (tok/s) | VRAM 사용 (`hipMemGetInfo`) | 추가 VRAM |
|---|---:|---:|---:|
| **기본 논그리디** (`temp=0.3, top_k=64, top_p=0.95, min_p=0.05`) | **226.9** | 14,422 MiB | **0 MiB** |
| **그리디 (`--greedy`)** | **228.6** | 14,422 MiB | — |

### 5. VRAM 점유량 및 컨텍스트 수용량 (`24,560 MiB` RX 7900 XTX)

| 구성 | VRAM 사용 | VRAM 여유 | 최적화 전 대비 절감 |
|---|---:|---:|---:|
| `B=1`, `C=16,384` | **14,662 MiB** | 9,898 MiB | -1,024 MiB |
| `B=2`, `C=16,384` | **15,288 MiB** | 9,272 MiB | -1,034 MiB |
| `B=4`, `C=16,384` | **16,542 MiB** | 8,018 MiB | -1,050 MiB |
| `B=1`, `C=131,200` (128K) | **16,906 MiB** | 7,654 MiB | — |
| `B=4`, `C=65,536` | **20,410 MiB** | 4,150 MiB | -1,022 MiB |
| `B=4`, `C=118,528` (단일 24 GB 최대 수용) | **24,350 MiB** | 210 MiB | 세션당 +7,680 ctx |

### 6. 프롬프트 길이별 TTFT 곡선 (`B=1`, `G=1`, `--context 12000`, 5회 중앙값)

| 프롬프트 길이 | 기본값 (`skip0`) Cold / Warm | 초고속 (`G4_ULTRA_FAST=1`) Cold / Warm |
|---:|---:|---:|
| 128 tok | 66.6 ms / **56.0 ms** (2,286 tok/s) | 49.7 ms / **40.2 ms** (3,186 tok/s) |
| 512 tok | 132.9 ms / **125.4 ms** (4,083 tok/s) | 88.0 ms / **80.1 ms** (6,389 tok/s) |
| 1,024 tok | 223.3 ms / **219.9 ms** (4,657 tok/s) | 141.3 ms / **136.3 ms** (7,515 tok/s) |
| 5,000 tok | 1,148.8 ms / **1,149.5 ms** (4,350 tok/s) | 723.9 ms / **725.8 ms** (6,889 tok/s) |
| 10,000 tok | 2,330.0 ms / **2,332.8 ms** (4,287 tok/s) | 1,507.4 ms / **1,506.3 ms** (6,639 tok/s) |

### 7. 5,000토큰 EN→KO 정밀도 및 속도 비교 vs `llama.cpp` (`B=1`, `--greedy`, 동일 5,000 토큰 ID)

| 엔진 / 모드 | 5k Cold (tok/s / ms) | 5k Warm (tok/s / ms) | B=1 디코드 (tok/s) | Softcap `max_abs` | Softcap `RMSE` | Top-1 | Top-10 | 65토큰 일치 |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| `llama.cpp` + ROCm (`FA=on`, `n_batch=1024`) | 3,939.4 (1,269 ms) | 4,543.8 (1,100 ms) | 83.4 | 3.289 | 0.930 | 일치 | 9/10 | 65/65 |
| Native `MODE=0` (`G4_FP16_PREFILL_FAST_WMMA=0`) | 1,966.5 (2,543 ms) | 1,953.8 (2,559 ms) | 222.7 | 0.000 | 0.000 | 일치 | 10/10 | 65/65 |
| **Native 기본값 (`skip0`)** | **4,352.3 (1,149 ms)** | **4,349.8 (1,150 ms)** | **222.7** | **0.702** | **0.139** | **일치** | **10/10** | **65/65** |
| **Native 초고속 (`G4_ULTRA_FAST=1`)** | **6,907.0 (724 ms)** | **6,888.6 (726 ms)** | **223.1** | **1.795** | **0.332** | **일치** | **10/10** | **65/65** |

> **Linux 사용자**: [`gemma4-26b-a4b`](https://github.com/ALV0118/Fail-Not/tree/gemma4-26b-a4b) 브랜치를 참고하세요.
