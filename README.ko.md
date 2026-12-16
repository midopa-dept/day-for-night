[English](README.md)

# day-for-night

<!-- 프로젝트 이름은 이 제목에만 나온다(패키지 메타데이터를 더하면 거기에도). -->

현장 기록이다. 12 GB AMD 카드 한 장(Vulkan, 제3자 엔진 하나는 HIP)으로 큰 MoE(전문가 혼합) 모델을 돌리는 방법들을
재고, 이 기계에서 이기는 것을 남기고, 숫자를 업스트림에 돌려준다.

**지금까지의 최선:** Qwen3.6-35B-A3B(Unsloth UD-Q6_K), 160K 토큰 창, 추론(thinking) 켬, greedy 조건이다. 2K 토큰 편집
프롬프트와 40 토큰 자유 프롬프트의 생성 tok/s 를 잰다. 칸마다 서버를 새로 띄우고 교대 쌍으로 쟀다.

| 구성 | 편집 | 자유 | 고정 기준 대비 | 품질 | 상태 |
|---|---|---|---|---|---|
| llama.cpp b12556, `--n-cpu-moe 30`(고정 기준) | 14.30–14.68 | 14.43–14.90 | 1.00× | — | 기준 |
| + 모델의 MTP 머리를 초안으로(`--spec-type draft-mtp`), `--n-cpu-moe 36` | 24.94–24.97 | 23.74–23.86 | 1.59–1.75× | 21문항 중 18 대 17(약 3문항 손실까지만 볼 수 있음). KLD 0.0061 대 잡음 바닥 0.0061(안쪽. 같은 placement 바닥 0.00035 의 17배). greedy 출력: 512 토큰에서 8개 프롬프트 중 0개가 같음(처음 갈라지는 0부터 센 토큰 위치 중앙값 70, 최소 20), 바닥은 8/8 | 채택 |
| llama.cpp PR #30594 `--moe-cache-hybrid`, `--n-cpu-moe 40` + 5632 MiB 적응 캐시(MTP 없음) | 22.87–23.17 | 25.48–25.73 | 1.51–1.69× | KLD 0.0044 대 바닥 0.0061(안쪽. 같은 placement 바닥의 13배). greedy 출력이 요청마다 바뀜 | 속도 확인 |
| llama.cpp `--moe-cache-mib`(b12556, 4K 창, 그것 없는 같은 `--n-cpu-moe` 대비) | | | 0.48–0.76× | — | 이 기계에서 버림 |

비율은 각 차례 안에서 구했다. 같은 차례에서 잰 기준값은 MTP 차례가 14.30–14.68 / 14.43–14.90, 하이브리드 캐시 차례가
15.13–15.14 / 15.22–15.30 이다. 그래서 이 표의 두 행을 나눈 값과는 다르다.

아래 [n-gram 표 측정](results/2026-12-14-ple-direct.md)은 다른 모델(Qwen4-35B-A3B), 다른 엔진(PolyStrata), 다른 백엔드
(HIP)를 쓴다. 그 tok/s 는 이 표와 견줄 수 없다. 이 측정의 해설은 [블로그 글](https://midopa-dept.github.io/posts/ple-direct-12gb-vram/)에 정리해 두었다.

**최악의 경우:** 103K 토큰 프롬프트에서는 첫 토큰이 862초(기준) / 725초(MTP) 뒤에 나오고, 생성은 13.8 / 16.7 tok/s
(1.21×, 각각 한 번)이다.

**주장하지 않는 것:**
- 우리 엔진은 없다. 두 속도 향상은 모두 업스트림 llama.cpp 기능(릴리스에 든 MTP 초안, 열린 PR 의
  `--moe-cache-hybrid`)을 이 기계에서 잰 것이다. 우리 패치([`patches/0001`](patches/), GPU 가 호스트 램의 전문가를
  제자리에서 읽음)는 확인 차례에서 1.09–1.14× 로 1.2× 규칙에 못 미쳤다. 확인되지 않았다.
- 무손실이 아니다. 가중치를 고치지 않았고 전문가를 버리지 않았으며 추론도 켠 채지만, greedy 출력은 기준과 다를 수
  있다. MTP 에서는 시험 프롬프트 8개가 모두 512 토큰 안에서 갈라진다. 앞서 중단된 실행에서는 그중 3개가 같은 출력
  해시를 냈고, 기준은 8개를 모두 재현했다. 하이브리드 캐시에서는 요청마다 바뀐다.
  품질은 따로 확인한다. 기준 대비 KL 발산은 MTP 0.0061(MTP placement 와 검증 폭에서의 본 모델 logits, 초안 자체는 들지
  않음), 하이브리드 0.0044 이고, 각각 자기 빌드로 쟀다. 둘 다 배치 크기 바닥(빌드마다 0.0061) 안쪽이지만 0 은 아니다.
  placement 만 바꾼 바닥은 0.00035 / 0.00034 이고, MTP 는 그 17배, 하이브리드는 13배다([결과](results/2026-12-11-kld.md)).
- 숫자는 이 기계에만 해당한다. NVIDIA 숫자는 없다.
- PolyStrata 는 제3자 엔진(수정하지 않은 공개 릴리스)이다. `--ple-direct` 는 그 엔진의 깃발이지 우리 것이 아니다.
  n-gram 표 결과는 고정 입력에서 순차 한 차례로 얻은 후보이고(4K · 16K 읽기는 재지 않음), 채택한 구성이 아니다
  ([한계](results/2026-12-14-ple-direct.md#limits)).

모든 숫자에는 정확한 명령, 엔진 릴리스 태그(또는 PR 커밋), 모델 sha256, 하드웨어 행이 붙고, 최악의 경우를 최선의
경우 옆에 적는다.

## 목차
1. [하드웨어](#하드웨어)
2. [지금 생성이 느린 까닭](#지금-생성이-느린-까닭)
3. [측정](#측정)
4. [시험](#시험)
5. [앞선 작업](#앞선-작업)
6. [도구](#도구)
7. [재현](#재현)
8. [라이선스](#라이선스)

## 하드웨어
| 부품 | 값 |
|---|---|
| GPU | AMD Radeon RX 6700 XT 12 GB(RDNA2, 384 GB/s), Mesa RADV Vulkan |
| CPU | Intel Core i3-12100(P 코어 4개, AVX2, AVX-512 없음) |
| 램 | 32 GB DDR4-2400, 2채널(최대 38.4 GB/s) |
| GPU 연결 | PCIe 4.0 x16(한 방향 최대 31.5 GB/s) |
| SSD | PCIe 3.0 x4 NVMe(O_DIRECT 로 잰 3.0 GB/s) |
| 드라이버 | Mesa 25.0.7 RADV(NAVI22, driverVersion 0x6400007, Vulkan 1.4.305) |
| OS | Linux 6.12.117(Debian 13) |
| GPU 스택, HIP 실행 | PolyStrata 릴리스 파일 안에 든 ROCm 10.2.0a20260930 런타임(시스템 ROCm 없음), Mesa RADV 안 씀 |

모델 파일(Unsloth `Qwen3.6-35B-A3B-GGUF`):

| 파일 | 바이트 | sha256 |
|---|---|---|
| `Qwen3.6-35B-A3B-UD-Q6_K.gguf` | 29,308,320,736 | `4fe53b148b46f9b88830e2a3055c5b15c3a4d1e3ddc9a1384a108d8b9d59f043` |
| `mtp-Qwen3.6-35B-A3B-Q8_0.gguf`(MTP 초안 머리) | 1,990,649,920 | `8c59eac56ba630eeba657700fc7c4d252a8c9eea8dd4eb793e46558c14762ed0` |

## 지금 생성이 느린 까닭
배치 1 MoE 생성은 연산(FLOP) 문제가 아니라 바이트를 옮기는 문제다. Qwen3.6-35B-A3B 토큰 하나는 약 6 GFLOP(GPU 연산
1 ms 미만)이 들지만 가중치를 약 3 GB 읽는다. 배치 1 측정은 `--n-cpu-moe 28` 에서 토큰당 약 55 ms 가 어디에 쓰이는지
쟀다. 약 26 ms 는 전문가 바이트이고(CPU 가 자기 몫을 약 23 GB/s 로 읽음), 약 29 ms 는 바이트와 무관하다. 후자는 CPU 쪽
전문가 일이 있는 층마다 약 0.7 ms 다. 그래서 바이트만 줄이면 약 34 tok/s 에서 막히고, 층마다 드는 고정 비용도 줄여야
한다. 전문가 인기는 크게 치우쳐 있다(층마다 상위 30 % 전문가가 선택의 약 79 % 를 받음). placement 기반 설계가 쓸 수 있는
성질이다.

## 측정
결과는 묶음마다 한 파일로 [`results/`](results/)에 쌓인다: [묶음 1](results/2026-11-20-batch1.md),
[KL 발산](results/2026-12-11-kld.md), [n-gram 표: BF16 대 IQ4_NL, mmap 대 `--ple-direct`](results/2026-12-14-ple-direct.md).
질문은 다음과 같다.

| id | 질문 | 방법 |
|---|---|---|
| B0 | 새 llama.cpp 릴리스가 기준을 바꾸는가? | `llama-bench`, 같은 줄, 태그 둘 |
| K1 | 넘김 비용 대 CPU 커널 처리량 | 스레드 훑기, `-ot` 로 거의 0 바이트를 옮기는 넘김 더하기 |
| K5 | prefill 중 pinned 대 mmap 호스트→GPU 복사 | `llama-bench -lm mmap,none`, t(n) 의 절편 |
| K5b | GPU 가 호스트 램의 전문가를 바로 읽을 수 있는가, 얼마나 빠른가? | [`bench/vkbw`](bench/vkbw/) |
| K8 | 전문가 인기는 얼마나 치우쳤고, 글이 바뀌어도 유지되는가? | `llama-imatrix` 전문가별 셈, [`tools/expert_counts.py`](tools/expert_counts.py) |
| Q1 | MTP 가 다음 토큰 분포를 잡음 바닥 너머로 움직이는가? | 배치 크기 · placement 바닥 옆의 `llama-perplexity` KL 발산 |
| P1 | PolyStrata(HIP)의 Qwen4-35B-A3B: n-gram(PLE) 표를 mmap 대신 O_DIRECT 로 읽으면 속도나 다음 토큰 분포가 바뀌는가, BF16 표는 무엇을 바꾸는가? | 칸 4개, 새 서버에서 각 3회, 같은 설정 바닥 옆의 teacher forcing 상위 8 KL([결과](results/2026-12-14-ple-direct.md)) |

## 시험
우리가 해 보는 방법(추측 초안, 전문가 캐시, 다른 엔진과 모델)은 하나씩 [`trials/`](trials/)의 한 쪽이 된다. 쪽은 정해진
틀로 쓰고, 판정 규칙을 숫자보다 먼저 적는다. 그 쪽에는 GPU 시험을 돌리는 차례도 있다. 채택한 시험만 다음 고정 구성에
들어간다.

## 앞선 작업
VRAM 을 넘는 MoE 모델의 전문가 배치는 새롭지 않다. 이 저장소가 더하는 것은 숫자를 찾지 못한 조합(AMD RDNA2, Linux
RADV Vulkan, 4코어 CPU, DDR4-2400)에서의 측정이다.

| 작업 | 하는 일 | 백엔드 |
|---|---|---|
| [moex](https://github.com/AtanielSegundo/moe-checkpoint) | 자체 엔진: 전문가별 VRAM 캐시, 놓친 전문가는 CPU 가 동시에 계산, MTP | CUDA |
| [llama.cpp PR #30594](https://github.com/ggml-org/llama.cpp/pull/30594) | `--moe-cache-hybrid`: 인기 프로필로 뜨거운 전문가는 VRAM 에, 나머지는 CPU 가 병렬로 계산 | CUDA 먼저, Vulkan 에서도 빌드되고 돎(위 표의 행) |
| [Colibri](https://github.com/JustVugg/colibri) | 자체 C 엔진: 전문가별 Vulkan 층, 상주 전문가는 GPU 에서, 나머지는 CPU 가 | CPU, Vulkan, CUDA, Metal |
| [KTransformers](https://github.com/kvcache-ai/ktransformers) | GPU 에 상주하는 뜨거운 전문가, CPU 전문가를 GPU attention 과 겹침 | CUDA, CPU |
| [PolyStrata](https://github.com/simplexai-labs/PolyStrata) | VRAM 보다 큰 MoE 모델용 자체 엔진: 전문가를 VRAM 과 호스트 램에 나눔. Qwen4 의 n-gram(PLE) 표는 디스크에서 mmap 으로, 또는 행 캐시를 둔 O_DIRECT 로(`--ple-direct`) 읽음 | HIP, CUDA |

우리 것: 위와 [`results/`](results/)의 측정, 그리고 지금까지 결과가 "이득 없음"인 패치 하나([`patches/0001`](patches/)).
우리 것이 아닌 것: 전문가 캐시, CPU/GPU 겹치기, 인기 기반 배치, MTP 초안, 그리고 우리가 부딪힌 알려진 문제(추측 생성
아래 greedy 출력 변화, 하이브리드 모델의 ngram 초안 비용). 이것들은 발견이 아니라 기존 스레드의 데이터로 업스트림에
알렸다.

## 도구
- [`bench/vkbw`](bench/vkbw/) — Vulkan 측정기: VRAM / 호스트 write-combined / 호스트 cached / 가져온 호스트 메모리에서 읽는 대역폭, 전문가 크기 gather, 층별 dispatch 사슬, 호스트→VRAM 복사, submit/fence 왕복.
- [`tools/expert_counts.py`](tools/expert_counts.py) — `llama-imatrix` GGUF 출력에서 층별 전문가 셈, 상위 f 슬롯 표의 자기 적중 · 교차 적중, 층별 Zipf 지수.
- [`bench/profiles`](bench/profiles/) — 정확한 `llama-bench` 인자 줄.
- [`tools/ple_tally.py`](tools/ple_tally.py) — n-gram 표 결과의 데이터 파일 세 개로 속도 중앙값 · 표본 수 · 입력 길이 · S1 / S2 · teacher forcing 요약 기반 판정을 다시 계산하고, 서빙 단계 자원 행을 옮긴다(행 캐시 집계와 행동 칸은 다루지 않음).

## 재현
모든 결과 파일에 명령, 엔진 태그(llama.cpp 는 `llama-bench` 의 `build:` 줄), 위 하드웨어 행이 있다. 모델은 공개 GGUF
파일이다. `Qwen3.6-35B-A3B`(Unsloth UD-Q6_K)이고, n-gram 표 측정에는 `Qwen4-35B-A3B`(Unsloth `UD-Q4_K_XL/` 조각과 BF16 표
`engram/Qwen4-35B-A3B-engram-BF16.gguf_file`)를 쓴다. sha256 값은 각 결과 파일에 있다.

## 라이선스
MIT(`LICENSE` 참고).
