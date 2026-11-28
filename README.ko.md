# Gemma 4 26B-A4B 네이티브 HIP/ROCm 엔진 (Linux)

**언어**: [English](README.md) | **한국어** | [日本語](README.ja.md) | [简体中文](README.zh-CN.md)

**AMD Radeon RX 7900 XTX (`gfx1100`, RDNA3, 24 GB VRAM)** 및 ROCm 10.2 환경에 최적화된 **Gemma 4 26B-A4B** (`Q4_0` GGUF) 네이티브 C++20/HIP 추론 엔진입니다.

- **드래프팅 / 투기적 디코딩 미사용**: 모든 속도 수치는 MTP·드래프팅 없는 순수 자기회귀(greedy) 디코딩 결과입니다(`draft_enabled: false`, MTP 텐서 `0`개).
- **원본 모델 구조 완전 보존**: 전체 30개 레이어(로컬 1024 슬라이딩 윈도우 링 캐시 25층 + 글로벌 풀 어텐션 5층), 128개 라우팅 전문가(`top-8`), 원본 `Q4_0` 양자화, FP16 KV 캐시, FP32 잔차/정규화/RoPE/소프트맥스/누적/라우터 연산을 유지합니다. CPU 오프로드, 추가 양자화, 컨텍스트 절단이 없습니다.
- **최소 런타임 구성**: 읽기 전용 `mmap` GGUF 로더, 네이티브 C++ 토크나이저/스케줄러, 커스텀 RDNA3 HIP/WMMA 커널, `rocBLAS` / `hipBLASLt`만으로 구동됩니다.

---

## 프리필 실행 모드

| 모드 | 환경변수 | 설명 |
|---|---|---|
| **기본값 (`skip0`)** | *(설정 불필요)* | Full 2-pass (`hi + lo/256`) Dense + MoE (`BN=64`, Fused GELU→FP16 분할) + FP16 WMMA Global/Local Attention (`hipBLASLt` `1982`/`1969`, FP32 소프트맥스 및 누적). |
| **초고속 모드 (`skip3`)** | `G4_ULTRA_FAST=1` *(또는 `G4_FAST_WMMA_SKIP_LO=3`)* | 1-pass `hi` Dense + MoE (`BN=64`, 8 KB LDS) + FP16 WMMA Global/Local Attention. |
| **0-Bit 정확 모드 (`MODE=0`)** | `G4_FP16_PREFILL_FAST_WMMA=0` | 독립 FP16-KV 오라클과 비트 단위 일치하는 FP32 정렬 Dense/MoE 및 FP32 어텐션 경로 (`local_fp16_cache` 회귀 검증용). |

---

## 벤치마크 및 측정 조건

### 하드웨어 및 실행 조건
- **GPU**: 단독 AMD Radeon RX 7900 XTX (`gfx1100`, RDNA3, wave32, 24 GB VRAM)
- **툴체인**: 격리 ROCm `10.2.0a20261022` (`source /opt/gemma4-rocm10.2/env.sh`, 런처 `/opt/gemma4-rocm10.2/run-7900xtx`)
- **체크포인트**: `gemma-4-26B-A4B-it-qat-heretic-UD-Q4_K_XL.gguf` (SHA-256 `2f18525262c8c914cefffa79a0418188167daf9e841a5a315af4361e9e81f7fd`, `Q4_0` 266개 + `F32` 392개, MTP 0개)
- **공통 플래그**: `--kv-format f16 --backend packed4 --prefill-backend wmma --native-prefill-chunk 1024 --prefill-chunk 1024 --fast-attention --tiled-prefill-attention --decode-graph --execution batched_decode --local-attention-splits 32 --global-attention-splits 32`

### 1. 실제 EN→KO P=10,000 / G=64 5회 반복 벤치마크 (`B=1, 2, 4`)
- **워크로드**: 10,000토큰 영한 번역 문서 4종 (`tools/fixtures/translation_en_ko_p10k/`, `--chat-user`), `--context 16384`, `--warmup 1 --repetitions 5`.

#### 기본값 (`skip0`, 환경변수 없음)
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

### 2. 프롬프트 길이별 TTFT 곡선 (`B=1`, `G=1`, `--context 12000`, 5회 중앙값)

| 프롬프트 길이 | 기본값 (`skip0`) Cold / Warm | 초고속 (`G4_ULTRA_FAST=1`) Cold / Warm |
|---:|---:|---:|
| 128 tok | 66.6 ms / **56.0 ms** (2,286 tok/s) | 49.7 ms / **40.2 ms** (3,186 tok/s) |
| 512 tok | 132.9 ms / **125.4 ms** (4,083 tok/s) | 88.0 ms / **80.1 ms** (6,389 tok/s) |
| 1,024 tok | 223.3 ms / **219.9 ms** (4,657 tok/s) | 141.3 ms / **136.3 ms** (7,515 tok/s) |
| 5,000 tok | 1,148.8 ms / **1,149.5 ms** (4,350 tok/s) | 723.9 ms / **725.8 ms** (6,889 tok/s) |
| 10,000 tok | 2,330.0 ms / **2,332.8 ms** (4,287 tok/s) | 1,507.4 ms / **1,506.3 ms** (6,639 tok/s) |

### 3. 5,000토큰 EN→KO 정밀도 및 속도 비교 vs `llama.cpp` (`B=1`, 동일 5,000 토큰 ID)
- **프롬프트**: `01_tls_networking.txt` 앞 5,000 `chat_user` 토큰 (`--context 8192`).
- **정밀도 기준**: 네이티브 `MODE=0` (`G4_FP16_PREFILL_FAST_WMMA=0`, 2/8토큰 독립 FP16-KV 오라클 대비 0-bit 일치 검증).

| 엔진 / 모드 | 5k Cold (tok/s / ms) | 5k Warm (tok/s / ms) | B=1 디코드 (tok/s) | Softcap `max_abs` | Softcap `RMSE` | Top-1 | Top-10 | 65토큰 일치 |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| `llama.cpp` + ROCm (`FA=on`, `n_batch=1024`) | 3,939.4 (1,269 ms) | 4,543.8 (1,100 ms) | 83.4 | 3.289 | 0.930 | 일치 | 9/10 | 65/65 |
| Native `MODE=0` (`G4_FP16_PREFILL_FAST_WMMA=0`) | 1,966.5 (2,543 ms) | 1,953.8 (2,559 ms) | 222.7 | 0.000 | 0.000 | 일치 | 10/10 | 65/65 |
| **Native 기본값 (`skip0`)** | **4,352.3 (1,149 ms)** | **4,349.8 (1,150 ms)** | **222.7** | **0.702** | **0.139** | **일치** | **10/10** | **65/65** |
| **Native 초고속 (`G4_ULTRA_FAST=1`)** | **6,907.0 (724 ms)** | **6,888.6 (726 ms)** | **223.1** | **1.795** | **0.332** | **일치** | **10/10** | **65/65** |

### 테스트 및 미실행 항목
- `ctest --test-dir build --output-on-failure`: **25/25 PASS** (`#3 memory`는 체크포인트 인자 미전달 시 Skipped; `local_memory`, `blas_local_attention`, `blas_attention`, `local_fp16_cache`, `blas` 전부 PASS).
- 미실행 게이트 (`NOT_RUN`): P=10,000/G=5,000 장문 생성 게이트, 4개 동시 200k 컨텍스트 세션 상주 게이트, 4종 문서 전체 `skip3` 10k 출력 일치 비교.

---

## 빌드 및 실행

### 빌드
```bash
source /opt/gemma4-rocm10.2/env.sh
./tools/build.sh

# 전체 테스트 실행
/opt/gemma4-rocm10.2/run-7900xtx ctest --test-dir build --output-on-failure
```

### 추론 (`g4_infer`)
```bash
# 기본 모드 (skip0, 고정밀)
/opt/gemma4-rocm10.2/run-7900xtx build/g4_infer \
  --model /path/to/gemma-4-26B-A4B-it-qat-heretic-UD-Q4_K_XL.gguf \
  --sessions 1 --context 16384 --diagnostic run \
  --kv-format f16 --backend packed4 --prefill-backend wmma --prefill-chunk 1024 \
  --fast-attention --tiled-prefill-attention --decode-graph \
  --chat --max-output 256 \
  --text 'Translate into Korean: The meeting starts at nine tomorrow morning.'

# 초고속 모드 (skip3): 앞에 G4_ULTRA_FAST=1 추가
# 0-bit 정확 모드 (MODE=0): 앞에 G4_FP16_PREFILL_FAST_WMMA=0 추가
```

### 벤치마크 (`g4_engine_bench`)
```bash
/opt/gemma4-rocm10.2/run-7900xtx build/g4_engine_bench \
  --model /path/to/gemma-4-26B-A4B-it-qat-heretic-UD-Q4_K_XL.gguf \
  --concurrency 1 --context 16384 --kv-format f16 --backend packed4 \
  --prefill-backend wmma --native-prefill-chunk 1024 --prefill-chunk 1024 \
  --fast-attention --tiled-prefill-attention --decode-graph --execution batched_decode \
  --local-attention-splits 32 --global-attention-splits 32 \
  --prompt-dir tools/fixtures/translation_en_ko_p10k --chat-user \
  --prompt-tokens 10000 --generated-tokens 64 --warmup 1 --repetitions 5 \
  --diagnostic bench_p10k
```

> **Windows 사용자**: 네이티브 Windows x64 HIP 빌드 및 포터블 ZIP 패키저는 [`gemma4-26b-a4b-windows`](https://github.com/ALV0118/Fail-Not/tree/gemma4-26b-a4b-windows) 브랜치를 참고하세요.
