<div align="center">

# FailNot

**AMD RDNA3 (`gfx1100`) 전용 Gemma 4 26B-A4B 네이티브 C++20/HIP 추론 엔진**

[![Platform](https://img.shields.io/badge/Platform-Linux%20x64-2ea44f?style=flat-square)](#요구-사항)
[![GPU](https://img.shields.io/badge/GPU-AMD%20RDNA3%20gfx1100-ed1c24?style=flat-square)](#요구-사항)
[![Model](https://img.shields.io/badge/Model-Gemma%204%2026B--A4B%20Q4__0-4285f4?style=flat-square)](#빠른-시작)
[![License](https://img.shields.io/badge/License-MIT-blue?style=flat-square)](LICENSE)

[English](README.md) · **한국어** · [日本語](README.ja.md) · [简体中文](README.zh-CN.md)

[빠른 시작](#빠른-시작) · [권장 설정](#권장-설정-싱글카드-24-gb-기준) · [CLI 옵션 및 환경변수](docs/CLI_OPTIONS.md) · [벤치마크](docs/BENCHMARKS.md)

</div>

---

**FailNot**은 **AMD RDNA3 (`gfx1100`, wave32)** GPU에서 **Gemma 4 26B-A4B** (`Q4_0` GGUF)를 드래프팅 없이(`0` MTP 텐서) 전체 30층(로컬 1024 슬라이딩 윈도우 링 25층 + 글로벌 풀 어텐션 5층), 128개 라우팅 전문가(`top-8`), FP32 정규화/RoPE/소프트맥스/누적 그대로 실행하는 네이티브 추론 엔진입니다.

- **OpenAI 호환 HTTP/SSE 서버 (`failnot-server`)**: `/v1/chat/completions`, `/v1/completions`, `/v1/models`, `/health`(200/503), 4세션 연속 배칭, Thinking ON/OFF 및 `--thinking-budget`, Gemma 4 Tool Calling, 프리픽스 캐시 재사용을 지원합니다.
- **동적 Elastic VMM 및 무손실 하이브리드 오프로드**: 최악값 VRAM이 여유 메모리를 초과하면 `32 MiB` ROCm 하드웨어 VMM 슬랩을 글로벌 KV와 MoE 전문가가 동적 공유합니다(평상시 `0/128` 상주, KV 증가 시 축출, 유휴 시 자동 회수). CPU 측 MoE는 무손실 FP32 AVX-512/AVX2로 동작합니다.
- **선택형 병렬 네이티브 비전 (`--mmproj`)**: 27층 Gemma 4 ViT(`70`/`140`/`280`/`560`/`1120` 티어), 병렬 CPU 디코드(256 MiB 인플라이트 상한), Varlen Packed ViT 배칭, 제로카피 디바이스 핸드오프, 멀티모달 KV 프리픽스 캐시를 지원합니다(`--mmproj` 생략 시 `+0 B` VRAM).
- **Paged 글로벌 KV 및 K/V 독립 양자화**: 64토큰 공유 Paged 글로벌 KV 풀(`--paged-kv`, `--kv-pool-tokens <N|auto>`)과 `--kv-k-format` / `--kv-v-format`(`f16`, `q8_0`, `q4_0`)으로 최대 **256K** 컨텍스트를 지원합니다.

> **상세 문서**
> - 전체 CLI 플래그·옵션 및 `G4_*` 환경변수 레퍼런스: **[docs/CLI_OPTIONS.md](docs/CLI_OPTIONS.md)**
> - RX 7900 XTX 전체 실측 벤치마크 (GPU 상주, Elastic VMM, CPU-GPU 오프로드, 비전): **[docs/BENCHMARKS.md](docs/BENCHMARKS.md)**

---

## 요구 사항

- **GPU**: AMD RDNA3 `gfx1100` (wave32, 예: Radeon RX 7900 XTX 24 GB)
- **모델**: 호환 Gemma 4 26B-A4B `Q4_0` GGUF 체크포인트 (비전 사용 시 `mmproj` GGUF 추가)
- **Linux 포터블 릴리즈**: `amdgpu` 커널 드라이버(`/dev/kfd`)가 동작하는 Linux x86_64 — **ROCm 별도 설치 불필요**
- **소스 직접 빌드**: 표준 Linux ROCm/HIP SDK (`clang++` 또는 `hipcc`, `ld.lld`, `rocBLAS`, `hipBLASLt`), CMake >= 3.25, Ninja, Python 3

---

## 빠른 시작

### 방법 A: 컴파일 완료 포터블 실행 ([GitHub Releases](https://github.com/SLL410/FailNot/releases))

```bash
tar -xzf gemma4-26b-a4b-linux-x64-portable.tar.gz
cd gemma4-26b-a4b-linux-x64-portable

# OpenAI 호환 HTTP/SSE 서버 실행 (http://127.0.0.1:8080, 4세션 Paged KV)
./serve_gemma4.sh /path/to/model.gguf \
  --host 127.0.0.1 --port 8080 --sessions 4 --context 262144 \
  --paged-kv --kv-pool-tokens 262144

# 단발 CLI 추론
./run_gemma4.sh /path/to/model.gguf \
  --sessions 1 --context 16384 --chat --max-output 256 \
  --text 'Translate into Korean: The meeting starts at nine tomorrow morning.'
```

### 방법 B: 소스 빌드

```bash
# ROCM_PATH / ROCM_HOME / hipcc / /opt/rocm 자동 탐지 (기본 HIP_ARCH=gfx1100)
./tools/build.sh
ctest --test-dir build --output-on-failure

# 독립 실행형 Linux 포터블 아카이브 생성
./tools/package_linux_portable.sh
```

---

## 권장 설정 (싱글카드 24 GB 기준)

> [!TIP]
> 모니터·컴포지터·브라우저와 GPU를 함께 쓰는 경우 `--vram-reserve-mib 2048` (또는 `3072`~`4096`)을 지정해 데스크톱용 여유 VRAM을 확보하는 것을 권장합니다.

| 용도 | 배치 / 컨텍스트 | 권장 플래그 | 비고 |
|---|---|---|---|
| **단독 사용자 최고 속도** | `B=1`, 최대 **256K** | `--sessions 1 --context 262144 --kv-format f16` | 무손실 FP16, 약 5 GiB 여유 VRAM |
| **데스크톱 4세션 기본 서버** | `B=4`, 혼합 **256K** | `--sessions 4 --context 262144 --paged-kv --kv-pool-tokens 262144` | 무손실 FP16 동적 공유 (약 4.1 GiB 여유 VRAM) |
| **고용량 데스크톱 서버** | `B=4`, 혼합 **256K** | `--sessions 4 --context 262144 --kv-format q8_0 --paged-kv --kv-pool-tokens 524288` | 512K 공유 Q8_0 풀 (약 4.4 GiB 여유 VRAM) |
| **전체 `4 × 200K` (100% GPU)** | `B=4`, **4 × 200K** | `--sessions 4 --context 200000 --kv-k-format q8_0 --kv-v-format q4_0` *(데스크톱)*<br>`--sessions 4 --context 200000 --kv-format q8_0` *(단독 GPU)* | 4세션 전체 100% GPU 상주 |
| **전체 `4 × 200K` 무손실 FP16 KV** | `B=4`, **4 × 200K** | `--sessions 4 --context 200000 --kv-format f16 --paged-kv` *(Elastic VMM 자동)* | 시작 시 `0/128` 상주, 필요 시 `32 MiB` VMM 슬랩 동적 공유 |
| **멀티모달 비전 서버** | `B=4`, 텍스트 + 이미지 | `--mmproj /path/to/mmproj.gguf --vision-max-tokens 280 --vision-batch-tokens auto` 추가 | 병렬 CPU 디코드(256 MiB 상한) + Varlen Packed ViT |
| **1.5배 고속 프리필** | 전체 | 실행 시 `G4_ULTRA_FAST=1` 환경변수 지정 | 저바이트 WMMA 보정 패스 생략 (`skip3`) |

전체 플래그 및 `G4_*` 환경변수는 **[docs/CLI_OPTIONS.md](docs/CLI_OPTIONS.md)**, 상세 실측 수치는 **[docs/BENCHMARKS.md](docs/BENCHMARKS.md)** 를 참고하세요.

---

> **Windows 사용자**: [`gemma4-26b-a4b-windows`](https://github.com/SLL410/FailNot/tree/gemma4-26b-a4b-windows) 브랜치를 참고하세요.

## 라이선스

FailNot의 원본 코드는 [MIT License](LICENSE)로 배포됩니다.

- 내장 어셈블리 커널, stb_image 및 ggml에서 차용한 코드는 각 업스트림 고지를 유지합니다: [Assembly kernel](src/blas_local_pv/LICENSE) · [stb_image](third_party/stb/LICENSE) · [ggml](third_party/ggml/LICENSE)
- 포터블 번들에 포함된 ROCm 구성요소는 각 라이선스를 따릅니다: [AMD ROCm licensing](https://rocm.docs.amd.com/en/docs-10.2.0/about/license.html)
- Gemma 4 모델 가중치와 비전 프로젝터는 별도 약관으로 배포됩니다: [Google's Gemma 4 license](https://gemma.ai/resources/apache-2/)
