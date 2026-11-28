# Gemma 4 26B-A4B 네이티브 HIP 엔진 — Windows x64 포터블

**언어**: [English](README.md) | **한국어** | [日本語](README.ja.md) | [简体中文](README.zh-CN.md)

**AMD Radeon RX 7900 XTX (`gfx1100`, RDNA3, 24 GB VRAM)** 환경에서 **Gemma 4 26B-A4B** (`Q4_0` GGUF)를 구동하는 Windows 64비트 네이티브 HIP 포트 및 포터블 ZIP 패키저 브랜치입니다.

- **드래프팅 / 투기적 디코딩 미사용**: MTP·드래프팅 없는 순수 자기회귀(greedy) 디코딩만 사용합니다(`draft_enabled: false`, MTP 텐서 `0`개).
- **원본 모델 구조 완전 보존**: 전체 30개 레이어(로컬 1024 슬라이딩 윈도우 링 캐시 25층 + 글로벌 풀 어텐션 5층), 128개 라우팅 전문가(`top-8`), 원본 `Q4_0` 가중치, FP16 KV 캐시, FP32 잔차/정규화/RoPE/소프트맥스/누적/라우터 연산을 유지합니다. CPU 오프로드, 추가 양자화, 컨텍스트 절단이 없습니다.
- **Windows 포팅 구성**:
  - Win32 메모리 매핑 GGUF 로더 (`CreateFileW` / `CreateFileMappingW` / `MapViewOfFile`, 15 GB 이상 체크포인트 지원)
  - `g4_engine_bench.exe`용 순수 C++20 스트리밍 SHA-256 (외부 해시 유틸리티 불필요)
  - 포터블 ZIP 패키저 (`scripts/build_windows_portable.ps1`): `g4_infer.exe`, `g4_engine_bench.exe`, `g4_inspect.exe`, `g4_device_probe.exe`, HIP/rocBLAS/hipBLASLt DLL, Tensile 커널 라이브러리, 배치 런처 일괄 패키징
  - GitHub Actions 워크플로우 (`.github/workflows/build-windows-portable.yml`): `gemma4-26b-a4b-win64-portable.zip` 자동 빌드 및 아티팩트 업로드

---

## 프리필 실행 모드

| 모드 | 환경변수 | 설명 |
|---|---|---|
| **기본값 (`skip0`)** | *(설정 불필요)* | Full 2-pass (`hi + lo/256`) Dense + MoE (`BN=64`, Fused GELU→FP16 분할) + FP16 WMMA Global/Local Attention (`hipBLASLt` `1982`/`1969`, FP32 소프트맥스 및 누적). |
| **초고속 모드 (`skip3`)** | `set G4_ULTRA_FAST=1` *(또는 `set G4_FAST_WMMA_SKIP_LO=3`)* | 1-pass `hi` Dense + MoE (`BN=64`, 8 KB LDS) + FP16 WMMA Global/Local Attention. |
| **0-Bit 정확 모드 (`MODE=0`)** | `set G4_FP16_PREFILL_FAST_WMMA=0` | 독립 FP16-KV 오라클과 비트 단위 일치하는 FP32 정렬 Dense/MoE 및 FP32 어텐션 경로. |

---

## 요구 사항 및 빌드 (Windows 10/11 x64)

### 실행 환경 (포터블 ZIP)
- AMD Radeon RX 7900 XTX (`gfx1100`) 및 최신 AMD Software: Adrenalin Edition 드라이버
- Visual C++ 2022 Redistributable (x64)
- 로컬 체크포인트: `gemma-4-26B-A4B-it-qat-heretic-UD-Q4_K_XL.gguf`

### Windows 로컬 포터블 ZIP 빌드
AMD HIP SDK / ROCm for Windows (`clang++`, `ld.lld`, `rocBLAS`, `hipBLASLt`), CMake >= 3.25, Ninja, Python 3 필요:

```powershell
.\scripts\build_windows_portable.ps1
# HIP SDK 경로를 직접 지정할 경우:
.\scripts\build_windows_portable.ps1 -HipPath "C:\Program Files\AMD\ROCm\6.4"
```

생성 결과:
- 포터블 폴더: `dist\gemma4-26b-a4b-win64-portable\`
- 포터블 압축파일: `dist\gemma4-26b-a4b-win64-portable.zip`

### 포터블 번들 실행
`gemma4-26b-a4b-win64-portable.zip` 압축 해제 후 실행:

```bat
:: 기본 모드 (skip0, 고정밀)
run_gemma4.bat C:\path\to\gemma-4-26B-A4B-it-qat-heretic-UD-Q4_K_XL.gguf ^
  --sessions 1 --context 16384 --diagnostic run --chat --max-output 256 ^
  --text "Translate into Korean: The meeting starts at nine tomorrow morning."

:: 초고속 모드 (skip3)
set G4_ULTRA_FAST=1
run_gemma4.bat C:\path\to\gemma-4-26B-A4B-it-qat-heretic-UD-Q4_K_XL.gguf ^
  --sessions 1 --context 16384 --diagnostic run --chat --max-output 256 ^
  --text "Hello"

:: 벤치마크 실행 (기본 5,000토큰, 추가 옵션 전달 가능)
bench_gemma4.bat C:\path\to\gemma-4-26B-A4B-it-qat-heretic-UD-Q4_K_XL.gguf
```

---

## 참고 벤치마크 및 측정 조건

> **플랫폼 검증 안내**: 아래 수치는 동일 엔진 코드베이스를 **Linux ROCm `10.2.0a20261022`** + 단독 **AMD Radeon RX 7900 XTX (`gfx1100`, 24 GB VRAM)** 에서 측정한 결과입니다(`ctest`: 25/25 PASS). 네이티브 Windows 바이너리 컴파일 및 Windows 실기 측정은 리눅스 호스트에서 `NOT_RUN` 상태이며, Windows 로컬 빌드 또는 `.github/workflows/build-windows-portable.yml`에서 실행해야 합니다.

### 공통 측정 조건
- **체크포인트**: `gemma-4-26B-A4B-it-qat-heretic-UD-Q4_K_XL.gguf` (SHA-256 `2f18525262c8c914cefffa79a0418188167daf9e841a5a315af4361e9e81f7fd`, `Q4_0` 266개 + `F32` 392개, MTP 0개)
- **플래그**: `--kv-format f16 --backend packed4 --prefill-backend wmma --native-prefill-chunk 1024 --prefill-chunk 1024 --fast-attention --tiled-prefill-attention --decode-graph --execution batched_decode --local-attention-splits 32 --global-attention-splits 32`

### 1. 실제 EN→KO P=10,000 / G=64 5회 반복 벤치마크 (`B=1, 2, 4`, Linux ROCm 10.2)
워크로드: 10,000토큰 영한 번역 문서 4종 (`tools/fixtures/translation_en_ko_p10k/`, `--chat-user`), `--context 16384`, `--warmup 1 --repetitions 5`.

#### 기본값 (`skip0`)
| 동시 세션 | Cold 프리필 (tok/s / ms) | Warm 프리필 중앙값 (최소–최대, tok/s / ms) | Warm 디코드 중앙값 (tok/s) |
|---:|---:|---:|---:|
| B=1 | 4,176.8 (2,394.2 ms) | 4,168.7 (4,161.3–4,173.7 / 2,398.8 ms) | **216.9** |
| B=2 | 4,166.2 (4,800.5 ms) | 4,147.7 (4,140.3–4,160.1 / 4,822.0 ms) | **320.8** |
| B=4 | 4,141.7 (9,657.8 ms) | 4,116.7 (4,108.0–4,134.7 / 9,716.6 ms) | **440.3** |

#### 초고속 모드 (`G4_ULTRA_FAST=1` / `skip3`)
| 동시 세션 | Cold 프리필 (tok/s / ms) | Warm 프리필 중앙값 (최소–최대, tok/s / ms) | Warm 디코드 중앙값 (tok/s) |
|---:|---:|---:|---:|
| B=1 | 6,352.3 (1,574.2 ms) | 6,342.6 (6,338.9–6,355.0 / 1,576.6 ms) | **216.2** |
| B=2 | 6,359.3 (3,145.0 ms) | 6,345.0 (6,332.7–6,351.1 / 3,152.1 ms) | **320.1** |
| B=4 | 6,343.5 (6,305.7 ms) | 6,319.7 (6,315.8–6,335.4 / 6,329.4 ms) | **439.8** |

### 2. 프롬프트 길이별 TTFT 곡선 (`B=1`, `G=1`, `--context 12000`, 5회 중앙값, Linux ROCm 10.2)

| 프롬프트 길이 | 기본값 (`skip0`) Cold / Warm | 초고속 (`G4_ULTRA_FAST=1`) Cold / Warm |
|---:|---:|---:|
| 128 tok | 66.6 ms / **56.0 ms** (2,286 tok/s) | 49.7 ms / **40.2 ms** (3,186 tok/s) |
| 512 tok | 132.9 ms / **125.4 ms** (4,083 tok/s) | 88.0 ms / **80.1 ms** (6,389 tok/s) |
| 1,024 tok | 223.3 ms / **219.9 ms** (4,657 tok/s) | 141.3 ms / **136.3 ms** (7,515 tok/s) |
| 5,000 tok | 1,148.8 ms / **1,149.5 ms** (4,350 tok/s) | 723.9 ms / **725.8 ms** (6,889 tok/s) |
| 10,000 tok | 2,330.0 ms / **2,332.8 ms** (4,287 tok/s) | 1,507.4 ms / **1,506.3 ms** (6,639 tok/s) |

### 3. 5,000토큰 EN→KO 정밀도 및 속도 비교 vs `llama.cpp` (`B=1`, 동일 5,000 토큰 ID, Linux ROCm 10.2)

| 엔진 / 모드 | 5k Cold (tok/s / ms) | 5k Warm (tok/s / ms) | B=1 디코드 (tok/s) | Softcap `max_abs` | Softcap `RMSE` | Top-1 | Top-10 | 65토큰 일치 |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| `llama.cpp` + ROCm (`FA=on`, `n_batch=1024`) | 3,939.4 (1,269 ms) | 4,543.8 (1,100 ms) | 83.4 | 3.289 | 0.930 | 일치 | 9/10 | 65/65 |
| Native `MODE=0` (`G4_FP16_PREFILL_FAST_WMMA=0`) | 1,966.5 (2,543 ms) | 1,953.8 (2,559 ms) | 222.7 | 0.000 | 0.000 | 일치 | 10/10 | 65/65 |
| **Native 기본값 (`skip0`)** | **4,352.3 (1,149 ms)** | **4,349.8 (1,150 ms)** | **222.7** | **0.702** | **0.139** | **일치** | **10/10** | **65/65** |
| **Native 초고속 (`G4_ULTRA_FAST=1`)** | **6,907.0 (724 ms)** | **6,888.6 (726 ms)** | **223.1** | **1.795** | **0.332** | **일치** | **10/10** | **65/65** |

### 미실행 항목 (`NOT_RUN`)
- Windows 실기 HIP SDK 빌드 및 실행 벤치마크: `NOT_RUN` (Linux 호스트)
- P=10,000/G=5,000 장문 생성 게이트 및 4개 동시 200k 컨텍스트 상주 게이트: `NOT_RUN`

> **Linux 사용자**: [`gemma4-26b-a4b`](https://github.com/ALV0118/Fail-Not/tree/gemma4-26b-a4b) 브랜치를 참고하세요.
