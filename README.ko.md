# Gemma 4 26B-A4B 네이티브 HIP/ROCm 엔진 (Linux)

**언어**: [English](README.md) | **한국어** | [日本語](README.ja.md) | [简体中文](README.zh-CN.md)

**AMD Radeon RX 7900 XTX (`gfx1100`, RDNA3, 24 GB VRAM)** 및 ROCm 10.2 환경에 최적화된 **Gemma 4 26B-A4B** (`Q4_0` GGUF, 공식 Unsloth **`gemma-4-26B-A4B-it-qat-UD-Q4_K_XL.gguf`** 기준 실측) 네이티브 C++20/HIP 추론 엔진입니다.

- **드래프팅 / 투기적 디코딩 미사용**: 모든 속도 수치는 MTP·드래프팅 없는 순수 자기회귀 디코딩 결과입니다(`draft_enabled: false`, MTP 텐서 `0`개).
- **원본 모델 구조 완전 보존**: 전체 30개 레이어(로컬 1024 슬라이딩 윈도우 링 캐시 25층 + 글로벌 풀 어텐션 5층), 128개 라우팅 전문가(`top-8`), 원본 `Q4_0` 양자화, 기본 FP16 KV 캐시(선택형 K/V 독립 KV 캐시 양자화 `f16`/`q8_0`/`q4_0` 지원), FP32 잔차/정규화/RoPE/소프트맥스/누적/라우터 연산을 유지합니다. CPU 오프로드, 추가 가중치 양자화, 컨텍스트 절단이 없습니다.
- **표준 `Q4_0` 및 공식 채팅 템플릿 지원**: 표준 FP16 스케일 `Q4_0` 체크포인트(`unsloth/gemma-4-26B-A4B-it-qat-GGUF` 및 호환 `Q4_0` 변형 모델 포함) 전체에서 벡터화 FP16 WMMA 프리필과 공식 Gemma 4 non-thinking 채팅 템플릿을 지원합니다.
- **제로-오버헤드 GPU 샘플러 (논그리디 기본값)**: 100% GPU 측 2-pass top-K / min-P / top-P / temperature 샘플러(`--decode-graph` 캡처 호환, 추가 VRAM `0 B`, 스텝당 `0.4%` 오버헤드)를 기본 적용하며, 결정론적 `--greedy` 옵션을 선택할 수 있습니다.
- **K/V 독립 KV 캐시 양자화 및 256K 컨텍스트**: `--kv-k-format` / `--kv-v-format` (`f16`, `q8_0`, `q4_0`, 기본값 `f16/f16`) 독립 설정과 제로배리어 wave32 split-K 디코드 및 WMMA 타일 프리필을 지원해, 단일 24 GB GPU에서 `B=1 × 256K`(`f16/f16`), `B=2 × 256K`(`f16/q8_0` 또는 `q8_0/q8_0`), `B=4 × 200K`(`q8_0/q8_0`, `508.5 tok/s`), `B=4 × 256K`(`q8_0/q4_0` 또는 `q4_0/q4_0`)까지 수용합니다.

---

## 실행 및 샘플링 모드

### 프리필 실행 모드
| 모드 | 환경변수 | 설명 |
|---|---|---|
| **기본값 (`skip0`)** | *(설정 불필요)* | Full 2-pass (`hi + lo/256`) Dense + MoE (`BN=64`, Fused GELU→FP16 분할) + FP16 WMMA Global/Local Attention (`hipBLASLt` `1982`/`1969`, FP32 소프트맥스 및 누적). |
| **초고속 모드 (`skip3`)** | `G4_ULTRA_FAST=1` *(또는 `G4_FAST_WMMA_SKIP_LO=3`)* | 1-pass `hi` Dense + MoE (`BN=64`, 8 KB LDS) + FP16 WMMA Global/Local Attention. |
| **0-Bit 정확 모드 (`MODE=0`)** | `G4_FP16_PREFILL_FAST_WMMA=0` | 독립 FP16-KV 오라클과 비트 단위 일치하는 FP32 정렬 Dense/MoE 및 FP32 어텐션 경로 (`local_fp16_cache` 회귀 검증용). |

### 디코드 / 샘플링 모드 (`g4_infer`, `g4_engine_bench`)
| 모드 | CLI 플래그 | 설명 |
|---|---|---|
| **기본값 (논그리디)** | *(기본: `--temp 0.3 --top-k 64 --top-p 0.95 --min-p 0.05 --seed 42`)* | `(seed, session, position)` 기반 SplitMix64 RNG를 사용하는 GPU 측 top-K / min-P / top-P / temperature 샘플러. 번역 및 자연스러운 장문 생성에 적합합니다. |
| **그리디 (선택 옵션)** | `--greedy` *(또는 `--temp 0`)* | Softcap 로짓(`30.0 * tanh(x / 30.0)`) 기준 결정론적 argmax 디코딩. 정밀 회귀 테스트 및 결정론적 벤치마크에 사용합니다. |

### K/V 독립 KV 캐시 양자화 및 싱글카드(24 GB) 배치별 권장 설정
- **CLI 플래그**: `--kv-format <f16|q8_0|q4_0|f32>`로 K/V 동시 설정(기본값 `f16`), `--kv-k-format <fmt>` 및 `--kv-v-format <fmt>`로 Key/Value를 각각 독립 설정합니다(예: `--kv-k-format f16 --kv-v-format q8_0`).
- **컨텍스트 범위**: 세션당 최대 `262,144` (256K) 토큰. 데스크톱 컴포지터·브라우저와 GPU를 함께 사용하는 경우 여유 VRAM을 최소 `3~4 GiB` 이상 남겨두는 프리셋을 권장합니다.

| 배치 | 세션당 컨텍스트 | 권장 KV (`K / V`) | 실측 VRAM 사용 / 여유 | 비고 |
|---:|---:|---|---:|---|
| **B=1** | 최대 **256K** (`262,144`) | **`f16 / f16`** *(기본값)* | `19,462 / 5,098 MiB` | 무손실 FP16 정밀도 + 최고 디코드 속도 (`227.8 tok/s`). |
| **B=2** | 최대 **256K** (`262,144`) | **`q8_0 / q8_0`** *(데스크톱 안전)* / **`f16 / q8_0`** *(최고 품질)* | `19,802 / 4,758 MiB` / `22,342 / 2,218 MiB` | `f16/q8_0`은 10k EN→KO `65/65` 완전 일치; `q8_0/q8_0`은 `4.7 GiB` 여유 확보. |
| **B=4** | 최대 **64K** (`65,536`) | **`f16 / f16`** *(기본값)* | `20,384 / 4,176 MiB` | 무손실 FP16 정밀도, `4.1 GiB` 여유. |
| **B=4** | **200K** (`200,000`) | **`q8_0 / q4_0`** *(데스크톱 안전)* / **`q8_0 / q8_0`** *(단독 GPU)* | `20,892 / 3,668 MiB` / `22,994 / 1,566 MiB` | 싱글카드 `4 × 200K` 수용; `q8_0/q8_0` 합산 디코드 `508.5 tok/s`. |
| **B=4** | **256K** (`262,144`) | **`q4_0 / q4_0`** *(데스크톱 안전)* / **`q8_0 / q4_0`** *(단독 GPU)* | `20,154 / 4,406 MiB` / `22,864 / 1,696 MiB` | 단일 24 GB 카드에 총 `1,048,576` 컨텍스트 토큰 수용 (`491.1` / `475.8 tok/s`). |

---

## 벤치마크 및 측정 조건

### 하드웨어 및 실행 조건
- **GPU**: 단독 AMD Radeon RX 7900 XTX (`gfx1100`, RDNA3, wave32, `24,560 MiB` VRAM)
- **툴체인**: 격리 ROCm `10.2.0a20261022` (`source /opt/gemma4-rocm10.2/env.sh`, 런처 `/opt/gemma4-rocm10.2/run-7900xtx`)
- **체크포인트**: Unsloth `gemma-4-26B-A4B-it-qat-UD-Q4_K_XL.gguf` (SHA-256 `a7c5bc715f5ff8e99a3e8901ce7d2b42b402c669bf24f7c5250747633d0f5891`, `Q4_0` 266개 + `F32` 392개, MTP 0개)
- **공통 플래그**: `--kv-format f16 --backend packed4 --prefill-backend wmma --native-prefill-chunk 1024 --prefill-chunk 1024 --fast-attention --tiled-prefill-attention --decode-graph --execution batched_decode --local-attention-splits 32 --global-attention-splits 32`

### 1. 실제 EN→KO P=10,000 / G=64 5회 반복 벤치마크 (`B=1, 2, 4`)
- **워크로드**: 10,000토큰 영한 번역 문서 4종 (`tools/fixtures/translation_en_ko_p10k/`, `--chat-user`), `--context 16384`, `--warmup 1 --repetitions 5`, `--greedy`, 열평형 연속 측정.

#### 기본값 (`skip0`, 환경변수 없음)
| 동시 세션 | Cold 프리필 (tok/s / ms) | Warm 프리필 중앙값 (최소–최대, tok/s / ms) | Warm 디코드 중앙값 (tok/s) | VRAM 사용 / 여유 |
|---:|---:|---:|---:|---:|
| B=1 | 4,151.0 (2,409.0 ms) | 4,131.7 (4,130.2–4,137.1 / 2,420.3 ms) | **214.4** | 14,662 / 9,898 MiB |
| B=2 | 4,135.2 (4,836.5 ms) | 4,111.2 (4,104.6–4,127.4 / 4,864.8 ms) | **324.9** | 15,288 / 9,272 MiB |
| B=4 | 4,114.0 (9,723.0 ms) | 4,084.7 (4,073.8–4,100.1 / 9,792.7 ms) | **434.9** | 16,542 / 8,018 MiB |

#### 초고속 모드 (`G4_ULTRA_FAST=1` / `skip3`)
| 동시 세션 | Cold 프리필 (tok/s / ms) | Warm 프리필 중앙값 (최소–최대, tok/s / ms) | Warm 디코드 중앙값 (tok/s) | VRAM 사용 / 여유 |
|---:|---:|---:|---:|---:|
| B=1 | 6,332.4 (1,579.2 ms) | 6,298.0 (6,291.6–6,313.3 / 1,587.8 ms) | **214.8** | 14,662 / 9,898 MiB |
| B=2 | 6,329.7 (3,159.7 ms) | 6,298.6 (6,289.2–6,313.2 / 3,175.3 ms) | **325.1** | 15,288 / 9,272 MiB |
| B=4 | 6,315.5 (6,333.6 ms) | 6,280.5 (6,268.4–6,294.3 / 6,368.9 ms) | **435.1** | 16,542 / 8,018 MiB |

### 2. 128K 장문 프리필 및 디코드 (`P=131,072`, `G=64`, `B=1`)
- **측정 조건**: `--concurrency 1 --context 131200 --prompt-tokens 131072 --generated-tokens 64 --ignore-eos --warmup 1 --repetitions 1 --greedy`, 합성 자연어 토큰 픽스처.

| 모드 | Cold 프리필 (tok/s / 초) | Warm 프리필 (tok/s / 초) | 128K 깊이 디코드 (tok/s) | VRAM 사용 / 여유 |
|---|---:|---:|---:|---:|
| **기본값 (`skip0`)** | **2,400.6** (54.60 s) | **2,389.4** (54.86 s) | **130.0** | 16,906 / 7,654 MiB |
| **초고속 (`G4_ULTRA_FAST=1`)** | **2,997.0** (43.73 s) | **2,987.9** (43.87 s) | **130.4** | 16,906 / 7,654 MiB |

### 3. 20K 장문 디코드 (`기본값 skip0`)
- **측정 조건**: `--ignore-eos --warmup 0 --repetitions 1 --greedy`, `P=1,024`, 합성 자연어 토큰 픽스처.

| 구성 | 총 생성 토큰 | 프리필 (tok/s / 초) | 합산 디코드 (tok/s / 소요 시간) | VRAM 사용 / 여유 |
|---|---:|---:|---:|---:|
| `B=1`, `G=20,000`, `--context 24576` | 20,000 tok | 4,502.0 (0.23 s) | **211.5 tok/s** (94.54 s) | 14,830 / 9,730 MiB |
| `B=4`, `G=5,000 × 4`, `--context 8192` | 20,000 tok | 4,526.1 (0.90 s) | **503.4 tok/s** (39.73 s) | 15,918 / 8,642 MiB |

### 4. 논그리디 기본값 vs 그리디 디코드 오버헤드 (`B=1`, `P=1,024`, `G=128`)
- **측정 조건**: `--context 4096 --ignore-eos --warmup 1 --repetitions 5`, `--decode-graph`, 기본값 `skip0`.

| 샘플링 모드 | Warm 디코드 중앙값 (tok/s) | VRAM 사용 (`hipMemGetInfo`) | 추가 VRAM |
|---|---:|---:|---:|
| **기본 논그리디** (`temp=0.3, top_k=64, top_p=0.95, min_p=0.05`) | **223.0** | 14,422 MiB | **0 MiB** |
| **그리디 (`--greedy`)** | **223.9** | 14,422 MiB | — |

### 5. VRAM 점유량 및 컨텍스트 수용량 (`24,560 MiB` RX 7900 XTX)
- `hipMemGetInfo` 엔드포인트 샘플(`device_used_max_endpoint_sample_bytes`) 기준. 네이티브 슬라이딩 윈도우 링 캐시로 로컬 25개 레이어는 세션당 1,024토큰만 유지하고 글로벌 5개 레이어만 전체 컨텍스트를 저장합니다.

| 구성 | VRAM 사용 | VRAM 여유 | 최적화 전 대비 절감 |
|---|---:|---:|---:|
| `B=1`, `C=16,384` | **14,662 MiB** | 9,898 MiB | -1,024 MiB |
| `B=2`, `C=16,384` | **15,288 MiB** | 9,272 MiB | -1,034 MiB |
| `B=4`, `C=16,384` | **16,542 MiB** | 8,018 MiB | -1,050 MiB |
| `B=1`, `C=131,200` (128K) | **16,906 MiB** | 7,654 MiB | — |
| `B=4`, `C=65,536` | **20,384 MiB** | 4,176 MiB | -1,048 MiB |
| `B=4`, `C=118,528` (단일 24 GB 최대 수용) | **24,384 MiB** | 176 MiB | 세션당 +7,680 ctx |

### 6. 프롬프트 길이별 TTFT 곡선 (`B=1`, `G=1`, `--context 12000`, 5회 중앙값)

| 프롬프트 길이 | 기본값 (`skip0`) Cold / Warm | 초고속 (`G4_ULTRA_FAST=1`) Cold / Warm |
|---:|---:|---:|
| 128 tok | 63.5 ms / **56.1 ms** (2,280 tok/s) | 45.8 ms / **38.1 ms** (3,358 tok/s) |
| 512 tok | 130.4 ms / **126.0 ms** (4,065 tok/s) | 84.6 ms / **79.7 ms** (6,426 tok/s) |
| 1,024 tok | 223.7 ms / **223.7 ms** (4,578 tok/s) | 139.0 ms / **136.9 ms** (7,479 tok/s) |
| 5,000 tok | 1,162.8 ms / **1,165.7 ms** (4,289 tok/s) | 727.9 ms / **732.4 ms** (6,827 tok/s) |
| 10,000 tok | 2,361.2 ms / **2,373.0 ms** (4,214 tok/s) | 1,516.8 ms / **1,525.5 ms** (6,555 tok/s) |

### 7. 10,000토큰 EN→KO 모드별 정밀도 및 속도 비교 (`B=1`, `--greedy`, `01_tls_networking.txt`)
- **측정 조건**: `--context 16384 --chat-user --prompt-tokens 10000 --generated-tokens 64 --warmup 1 --repetitions 1 --greedy`.
- **정밀도 기준**: 네이티브 `MODE=0` (`G4_FP16_PREFILL_FAST_WMMA=0`, 정밀 2-half FP16-KV 경로).

| 모드 | 10k Cold (tok/s / ms) | 10k Warm (tok/s / ms) | B=1 디코드 (tok/s) | `MODE=0` 대비 65토큰 일치 |
|---|---:|---:|---:|---:|
| Native `MODE=0` (`G4_FP16_PREFILL_FAST_WMMA=0`) | 1,884.9 (5,305 ms) | 1,882.3 (5,313 ms) | 213.3 | 기준 (65/65) |
| **Native 기본값 (`skip0`)** | **4,153.4 (2,408 ms)** | **4,146.7 (2,412 ms)** | **215.2** | **65/65 (완전 일치)** |
| **Native 초고속 (`G4_ULTRA_FAST=1`)** | **6,424.5 (1,557 ms)** | **6,399.7 (1,563 ms)** | **216.7** | **54/65** |

### 8. K/V 독립 KV 캐시 양자화 벤치마크 (`기본값 skip0`, `--greedy`)
- **10k EN→KO 정밀도 및 속도 (`B=1`, `P=10,000`, `G=64`, `C=16,384`, `01_tls_networking.txt`)**:

| KV 포맷 (`K / V`) | Warm 프리필 (tok/s) | Warm 디코드 (tok/s) | VRAM 사용 / 여유 | `f16/f16` 대비 65토큰 일치 |
|---|---:|---:|---:|---:|
| **`f16 / f16`** *(기본값)* | 4,144.4 | **216.9** | 14,662 / 9,898 MiB | 기준 (65/65) |
| **`f16 / q8_0`** | 4,131.8 | **175.3** | 14,512 / 10,048 MiB | **65/65 (완전 일치)** |
| **`q8_0 / q8_0`** | 4,150.2 | **174.8** | 14,366 / 10,194 MiB | 54/65 |
| **`q8_0 / q4_0`** | 4,136.6 | **169.8** | 14,288 / 10,272 MiB | 53/65 |
| **`q4_0 / q4_0`** | 4,138.5 | **170.9** | 14,212 / 10,348 MiB | 53/65 |

- **싱글카드 24 GB 대용량 컨텍스트 수용량 및 128K 깊이 (`--ignore-eos`, `--warmup 1 --repetitions 1`, `--greedy`)**:

| 구성 | 프롬프트 / 생성 | Warm 프리필 (tok/s) | Warm 디코드 (tok/s) | VRAM 사용 / 여유 |
|---|---|---:|---:|---:|
| `B=1`, `C=262,144` (256K), `f16 / f16` | `P=1,024 / G=64` | 4,648.8 | **227.8** | **19,462 / 5,098 MiB** |
| `B=2`, `C=262,144` (256K), `f16 / q8_0` | `P=1,024 / G=64` | 4,634.2 | **313.1** | **22,342 / 2,218 MiB** |
| `B=2`, `C=262,144` (256K), `q8_0 / q8_0` | `P=1,024 / G=64` | 4,631.4 | **331.7** | **19,802 / 4,758 MiB** |
| `B=4`, `C=200,000` (200K), `q8_0 / q8_0` | `P=1,024 / G=64` | 4,626.2 | **508.5** | **22,994 / 1,566 MiB** |
| `B=4`, `C=200,000` (200K), `q8_0 / q4_0` | `P=1,024 / G=64` | 4,622.9 | **476.4** | **20,892 / 3,668 MiB** |
| `B=4`, `C=262,144` (256K), `q8_0 / q4_0` | `P=1,024 / G=64` | 4,625.6 | **475.8** | **22,864 / 1,696 MiB** |
| `B=4`, `C=262,144` (256K), `q4_0 / q4_0` | `P=1,024 / G=64` | 4,613.9 | **491.1** | **20,154 / 4,406 MiB** |
| `B=1`, `C=131,200` (128K), `f16 / q8_0` | `P=131,072 / G=64` | 2,408.2 | **82.1** | **16,228 / 8,332 MiB** |
| `B=1`, `C=131,200` (128K), `q8_0 / q8_0` | `P=131,072 / G=64` | 2,402.2 | **79.9** | **15,558 / 9,002 MiB** |

### 테스트 스위트 검증
- `ctest --test-dir build --output-on-failure`: **26/26 PASS** (`#3 memory`는 체크포인트 인자 미전달 시 Skipped; 9개 `{f16,q8_0,q4_0}` K/V 조합 + `B=4` + HIP-Graph + WMMA 프리필을 검증하는 `#17 kv_quant`, `local_memory`, `blas_local_attention`, `blas_attention`, `fast_misc` GPU 샘플링 테스트, `local_fp16_cache`, `blas` 전부 PASS).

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
# 기본 모드 (skip0 + 논그리디 GPU 샘플링: temp=0.3, top_k=64, top_p=0.95, min_p=0.05)
/opt/gemma4-rocm10.2/run-7900xtx build/g4_infer \
  --model /path/to/gemma-4-26B-A4B-it-qat-UD-Q4_K_XL.gguf \
  --sessions 1 --context 16384 --diagnostic run \
  --kv-format f16 --backend packed4 --prefill-backend wmma --prefill-chunk 1024 \
  --fast-attention --tiled-prefill-attention --decode-graph \
  --chat --max-output 256 \
  --text 'Translate into Korean: The meeting starts at nine tomorrow morning.'

# K/V 독립 KV 캐시 양자화 (기본값: --kv-format f16):
#   --kv-k-format f16 --kv-v-format q8_0    (10k 무손실 일치, B=2 256K)
#   --kv-k-format q8_0 --kv-v-format q8_0   (B=2 256K 데스크톱 안전 / B=4 200K 단독 GPU)
#   --kv-k-format q8_0 --kv-v-format q4_0   (B=4 200K 데스크톱 안전 / B=4 256K 단독 GPU)
#   --kv-k-format q4_0 --kv-v-format q4_0   (B=4 256K 데스크톱 안전)
# 논그리디 파라미터 커스터마이즈:
#   --temp 0.6 --top-k 64 --top-p 0.95 --min-p 0.05 --seed 123
# 결정론적 그리디 모드:
#   --greedy   (또는 --temp 0)
# 초고속 프리필 모드 (skip3): 앞에 G4_ULTRA_FAST=1 추가
# 0-bit 정확 프리필 모드 (MODE=0): 앞에 G4_FP16_PREFILL_FAST_WMMA=0 추가
```

### 벤치마크 (`g4_engine_bench`)
```bash
/opt/gemma4-rocm10.2/run-7900xtx build/g4_engine_bench \
  --model /path/to/gemma-4-26B-A4B-it-qat-UD-Q4_K_XL.gguf \
  --concurrency 1 --context 16384 --kv-format f16 --backend packed4 \
  --prefill-backend wmma --native-prefill-chunk 1024 --prefill-chunk 1024 \
  --fast-attention --tiled-prefill-attention --decode-graph --execution batched_decode \
  --local-attention-splits 32 --global-attention-splits 32 \
  --prompt-dir tools/fixtures/translation_en_ko_p10k --chat-user \
  --prompt-tokens 10000 --generated-tokens 64 --warmup 1 --repetitions 5 \
  --greedy --diagnostic bench_p10k
```

> **Windows 사용자**: 네이티브 Windows x64 HIP 빌드 및 포터블 ZIP 패키저는 [`gemma4-26b-a4b-windows`](https://github.com/ALV0118/Fail-Not/tree/gemma4-26b-a4b-windows) 브랜치를 참고하세요.
