<div align="center">

# FailNot

**AMD RDNA3/RDNA4 (Linux · Windows)용 Gemma 4 (`26B-A4B` & `31B`) · Qwen4 (`35B-A3B`) 네이티브 C++20/HIP 추론 엔진**

[![Platform](https://img.shields.io/badge/Platform-Linux%20%7C%20Windows%20x64-2ea44f?style=flat-square)](#요구-사항)
[![GPU](https://img.shields.io/badge/GPU-AMD%20RDNA3%2F4%20gfx1100%20%C2%B7%20gfx1201-ed1c24?style=flat-square)](#요구-사항)
[![Model](https://img.shields.io/badge/Models-Gemma%204%20%26%20Qwen4--35B--A3B-4285f4?style=flat-square)](#빠른-시작)
[![License](https://img.shields.io/badge/License-MIT-blue?style=flat-square)](LICENSE)

[English](README.md) · **한국어** · [日本語](README.ja.md) · [简体中文](README.zh-CN.md)

[빠른 시작](#빠른-시작) · [권장 설정](#권장-설정-싱글카드-24-gb-기준) · [CLI 옵션 및 환경변수](docs/CLI_OPTIONS.md) · [Gemma 4 벤치마크](docs/BENCHMARKS_GEMMA4.md) · [Qwen4 벤치마크](docs/BENCHMARKS_QWEN4.md)

</div>

---

**FailNot**은 AMD RDNA3 (`gfx1100`) 및 RDNA4 (`gfx1201`, 오프라인 검증) GPU에서 **Gemma 4 26B-A4B MoE**(30층: 로컬 1024 슬라이딩 윈도우 링 25층 + 글로벌 5층, 128개 라우팅 전문가 `top-8`), **Gemma 4 31B Dense**(60층), **Qwen4-35B-A3B MoE**(트렁크 40층: GDN 순환 30층 + QSA 희소 어텐션 10층, 256개 라우팅 전문가, 분할 GGUF, Layer-1 PLE NVMe/RAM 스트리밍, D5 `f16_fdot2` 디코드, 선택형 GGUF LoRA)를 FP32 정규화/RoPE/소프트맥스/누적으로 네이티브 실행하는 추론 엔진입니다. 전용 MTP 드래프팅(`--mtp-model auto`, Gemma 4)은 선택 기능이며 미지정 시 VRAM `+0 B`입니다.

- **Linux · Windows 단일 통합 코드베이스 및 포터블 릴리즈**: 단일 `gemma4` 브랜치에서 **Linux x64** (`gfx1100;gfx1201`, `.tar.gz`)와 **Windows x64** (`gfx1100`, `.zip`) 독립 실행형 [GitHub Releases](https://github.com/SLL410/FailNot/releases)를 모두 제공합니다(ROCm 10.2 런타임 내장).
- **OpenAI 호환 HTTP/SSE 서버 (`failnot-server`)**: `/v1/chat/completions`, `/v1/completions`, `/v1/models`, `/health`(200/503), 4세션 연속 배칭, 통합 `--fast`, Thinking ON/OFF 및 `--thinking-budget`, Gemma 4 · Qwen4 Tool Calling, 프리픽스 캐시 재사용을 지원하며, Linux(`/sys/class/kfd`)와 Windows(HIP) 모두에서 APU iGPU를 자동 제외하는 GPU 선택(`--gpu`, `--devices`, `--list-gpus`)을 제공합니다.
- **동적 Elastic VMM 및 하이브리드 오프로드**: 최악값 VRAM이 여유 메모리를 초과하면 ROCm 하드웨어 VMM 슬랩을 글로벌 KV와 MoE 전문가가 동적 공유합니다(Windows WDDM에서는 정적 Paged KV / DMA 오프로드와 staged/prefix HIP Graph로 안전 폴백). CPU 측 MoE는 AVX-512 VNNI/AVX-512/AVX2로 동작합니다.
- **선택형 병렬 네이티브 비전 (`--mmproj`, `--vision resident|dynamic`)**: Gemma 4 (`gemma4v`, `70`/`140`/`280`/`560`/`1120`)와 Qwen4 (`qwen3vl_merger`, `16..4096`, 기본 `576`) 정지 이미지 27층 ViT, 병렬 CPU 디코드(256 MiB 상한), Varlen Packed ViT 배칭, 제로카피 디바이스 핸드오프, 멀티모달 KV 프리픽스 캐시를 지원합니다(`--mmproj` 생략 시 `+0 B` VRAM). `--vision dynamic`은 가중치를 Pinned RAM에 상주시키고 인코딩 시에만 GPU에 적재합니다(Qwen4-35B는 최대 `1,588 MiB` MoE Expert 캐시 VMM 대여 지원, Gemma 4·비-VMM 드라이버는 여유 VRAM `hipMalloc`).
- **Paged 글로벌 KV 및 K/V 독립 양자화**: 64토큰 공유 Paged 글로벌 KV 풀(`--paged-kv`, `--kv-pool-tokens <N|auto>`), `--kv-k-format` / `--kv-v-format`(`f16`, `q8_0`, `q4_0`), Qwen4 선택형 `--kv-transform`(`hadamard`, `bms`, `hadamard_bms`)으로 최대 **256K** 컨텍스트를 지원합니다.

> **상세 문서**
> - 전체 CLI 플래그·옵션 및 `G4_*` 환경변수 레퍼런스: **[docs/CLI_OPTIONS.md](docs/CLI_OPTIONS.md)**
> - Gemma 4 (`26B-A4B` · `31B`) RX 7900 XTX 속도·정밀도 벤치마크: **[docs/BENCHMARKS_GEMMA4.md](docs/BENCHMARKS_GEMMA4.md)**
> - Qwen4 (`35B-A3B`) RX 7900 XTX 속도·FP64 KLD·오프로드·동적 비전 벤치마크: **[docs/BENCHMARKS_QWEN4.md](docs/BENCHMARKS_QWEN4.md)**

---

## 요구 사항

- **GPU**: AMD RDNA3 `gfx1100` (예: Radeon RX 7900 XTX 24 GB; Linux/Windows 실기 검증 완료) 또는 RDNA4 `gfx1201` (오프라인 검증 완료, 실기 런타임 `NOT_RUN`)
- **모델**: 호환 Gemma 4 (`26B-A4B` / `31B` `Q4_0`) 또는 Qwen4 (`35B-A3B`, 분할 GGUF 샤드 전체를 같은 폴더에 배치) 체크포인트 (선택: 정지 이미지용 `mmproj` GGUF, Gemma 4 `--mtp-model` GGUF, Qwen4 `--lora` GGUF)
- **포터블 릴리즈 ([GitHub Releases](https://github.com/SLL410/FailNot/releases))** — **ROCm 별도 설치 불필요**:
  - **Linux x64**: `amdgpu` 커널 드라이버(`/dev/kfd`) 환경, `failnot-gemma4-all-gfx1100-gfx1201-linux-x64-portable.tar.gz`
  - **Windows x64**: AMD Adrenalin / HIP GPU 드라이버 환경, `failnot-gemma4-all-gfx1100-win64-portable.zip`
- **소스 직접 빌드**:
  - **Linux**: ROCm/HIP SDK (`clang++` 또는 `hipcc`, `ld.lld`, `rocBLAS`, `hipBLASLt`), CMake >= 3.25, Ninja, Python 3
  - **Windows**: ROCm 10.2+ Windows HIP SDK (`clang++`, `ld.lld.exe`, `rocBLAS`, `hipBLASLt`), Visual Studio 2022 Build Tools (`vcvars64.bat`), CMake >= 3.25, Ninja, Python 3

---

## 빠른 시작

### 방법 A: 컴파일 완료 포터블 실행 ([GitHub Releases](https://github.com/SLL410/FailNot/releases))

`.gguf` 모델을 `model/` 폴더에(비전 프로젝터는 `mmproj/` 폴더에) 넣어두면 인자 없이 자동 탐색되며, 파일 경로를 직접 전달할 수도 있습니다.

#### Linux x64

```bash
tar -xzf failnot-gemma4-all-gfx1100-gfx1201-linux-x64-portable.tar.gz
cd failnot-gemma4-all-gfx1100-gfx1201-linux-x64-portable

# 감지된 AMD GPU 확인
./serve_gemma4.sh --list-gpus

# OpenAI 호환 HTTP/SSE 서버 실행 (http://127.0.0.1:8080, 4세션 Paged KV)
./serve_gemma4.sh /path/to/model.gguf \
  --host 127.0.0.1 --port 8080 --sessions 4 --context 262144 \
  --paged-kv --kv-pool-tokens 262144

# 단발 CLI 추론
./run_gemma4.sh /path/to/model.gguf \
  --sessions 1 --context 16384 --chat --max-output 256 \
  --text 'Translate into Korean: The meeting starts at nine tomorrow morning.'
```

#### Windows x64

```cmd
:: failnot-gemma4-all-gfx1100-win64-portable.zip 압축 해제 후 해당 폴더에서 실행

:: 감지된 AMD GPU 확인
serve_gemma4.bat --list-gpus

:: OpenAI 호환 HTTP/SSE 서버 실행 (http://127.0.0.1:8080)
serve_gemma4.bat C:\path\to\model.gguf ^
  --host 127.0.0.1 --port 8080 --sessions 4 --context 262144 ^
  --paged-kv --kv-pool-tokens 262144

:: 단발 CLI 추론
run_gemma4.bat C:\path\to\model.gguf ^
  --sessions 1 --context 16384 --chat --max-output 256 ^
  --text "Translate into Korean: The meeting starts at nine tomorrow morning."

:: 포터블 프리필/디코드 벤치마크
bench_gemma4.bat C:\path\to\model.gguf --prompt-tokens 15000 --generated-tokens 64 --greedy
```

### 방법 B: 소스 빌드

#### Linux

```bash
# ROCM_PATH / ROCM_HOME / hipcc / /opt/rocm 자동 탐지 (기본 HIP_ARCH=gfx1100)
./tools/build.sh
ctest --test-dir build --output-on-failure

# 독립 실행형 Linux 포터블 아카이브 생성
./tools/package_linux_portable.sh
```

#### Windows (PowerShell)

```powershell
# 실행파일 빌드 및 dist\failnot-gemma4-all-gfx1100-win64-portable.zip (+ .sha256) 패키징
.\tools\package_windows_portable.ps1 -HipPath "C:\path\to\rocm-10.2.0" -Models all -HipArch gfx1100
```

---

## 권장 설정 (싱글카드 24 GB 기준)

> [!TIP]
> 모니터·컴포지터·브라우저와 GPU를 함께 쓰는 경우 `--vram-reserve-mib 2048` (또는 `3072`~`4096`)을 지정해 데스크톱용 여유 VRAM을 확보하는 것을 권장합니다.

| 용도 | 배치 / 컨텍스트 | 권장 플래그 | 비고 |
|---|---|---|---|
| **단독 사용자 최고 속도** | `B=1`, 최대 **256K** | `--sessions 1 --context 262144 --kv-format f16` | 무손실 FP16, 약 5 GiB 여유 VRAM (`26B-A4B`) |
| **데스크톱 4세션 기본 서버** | `B=4`, 혼합 **256K** | `--sessions 4 --context 262144 --paged-kv --kv-pool-tokens 262144` | 무손실 FP16 동적 공유 (약 4.1 GiB 여유 VRAM) |
| **고용량 데스크톱 서버** | `B=4`, 혼합 **256K** | `--sessions 4 --context 262144 --kv-format q8_0 --paged-kv --kv-pool-tokens 524288` | 512K 공유 Q8_0 풀 (약 4.4 GiB 여유 VRAM) |
| **전체 `4 × 200K` (100% GPU)** | `B=4`, **4 × 200K** | `--sessions 4 --context 200000 --kv-k-format q8_0 --kv-v-format q4_0` *(데스크톱)*<br>`--sessions 4 --context 200000 --kv-format q8_0` *(단독 GPU)* | 4세션 전체 100% GPU 상주 |
| **전체 `4 × 200K` 무손실 FP16 KV** | `B=4`, **4 × 200K** | `--sessions 4 --context 200000 --kv-format f16 --paged-kv` *(Elastic VMM 자동)* | Linux에서 `32 MiB` VMM 슬랩 동적 공유 (Windows WDDM은 정적 Paged KV / DMA 폴백) |
| **멀티모달 비전 서버** | `B=4`, 텍스트 + 이미지 | `--mmproj auto --vision resident` *(또는 `--vision dynamic`)* 추가 | 기본 `280` tok (Gemma 4) / `576` tok (Qwen4); `dynamic`은 유휴 VRAM 절약 (VMM Expert 대여는 Qwen4-35B 전용, Gemma 4는 여유 VRAM `hipMalloc`) |
| **Qwen4 `4 × 200K` + 동적 비전** | `B=4`, **4 × 200K** | `--sessions 4 --context 200000 --kv-k-format q8_0 --kv-v-format q4_0 --kv-transform hadamard --paged-kv --mmproj auto --vision dynamic` | 유휴 시 `0/256` 상주 유지, 이미지 인코딩 시에만 VMM Expert 슬랩 대여 |
| **통합 고속 / MTP 모드** | 전체 | `--fast` (선택: `--mtp-model auto`) 추가 | Gemma 4 모델별 최적 프로파일 적용, MTP 미지정 시 `+0 B` VRAM |
| **1.5배 고속 프리필** | 전체 | `G4_ULTRA_FAST=1` 환경변수 지정 | 저바이트 WMMA 보정 패스 생략 (`skip3`, Gemma 4) |

전체 플래그 및 `G4_*` 환경변수는 **[docs/CLI_OPTIONS.md](docs/CLI_OPTIONS.md)**, Gemma 4 상세 실측은 **[docs/BENCHMARKS_GEMMA4.md](docs/BENCHMARKS_GEMMA4.md)**, Qwen4-35B-A3B 상세 실측은 **[docs/BENCHMARKS_QWEN4.md](docs/BENCHMARKS_QWEN4.md)** 를 참고하세요.

---

## 라이선스

FailNot의 원본 코드는 [MIT License](LICENSE)로 배포됩니다.

- 내장 어셈블리 커널, stb_image 및 ggml에서 차용한 코드는 각 업스트림 고지를 유지합니다: [Assembly kernel](src/blas_local_pv/LICENSE) · [stb_image](third_party/stb/LICENSE) · [ggml](third_party/ggml/LICENSE)
- 포터블 번들에 포함된 ROCm 구성요소는 각 라이선스를 따릅니다: [AMD ROCm licensing](https://rocm.docs.amd.com/en/docs-10.2.0/about/license.html)
- Gemma 4 및 Qwen4 모델 가중치와 비전 프로젝터는 각 별도 약관으로 배포됩니다: [Google's Gemma 4 license](https://gemma.ai/resources/apache-2/) · Qwen4 Apache-2.0 체크포인트 약관
