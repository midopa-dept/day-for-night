[한국어 (Korean)](README.ko.md)

# day-for-night

<!-- The project name appears only in this heading (and in package metadata, if one is added). -->

A field log: we measure ways of running large mixture-of-experts models on one 12 GB AMD card (Vulkan; HIP for one third-party
engine), keep what wins on this machine, and give the numbers back upstream.

**Best so far** — Qwen3.6-35B-A3B (Unsloth UD-Q6_K), 160K-token window, thinking on, greedy; decode tok/s on a
2K-token edit prompt / a 40-token free prompt, alternating pairs with a fresh server per cell:

| configuration | edit | free | vs. pinned baseline | quality | status |
|---|---|---|---|---|---|
| llama.cpp b12556, `--n-cpu-moe 30` (pinned baseline) | 14.30–14.68 | 14.43–14.90 | 1.00× | — | baseline |
| + the model's MTP head as draft (`--spec-type draft-mtp`), `--n-cpu-moe 36` | 24.94–24.97 | 23.74–23.86 | 1.59–1.75× | 18 vs 17 of 21 questions (can only see a loss of about 3); KLD 0.0061 vs noise floor 0.0061 (inside; 17× the same-placement floor 0.00035); greedy output: 0/8 prompts identical at 512 tokens (first divergence at zero-based token index median 70, min 20), floor 8/8 | adopted |
| llama.cpp PR #30594 `--moe-cache-hybrid`, `--n-cpu-moe 40` + 5632 MiB adaptive cache (no MTP) | 22.87–23.17 | 25.48–25.73 | 1.51–1.69× | KLD 0.0044 vs floor 0.0061 (inside; 13× the same-placement floor); greedy output changes from request to request | speed confirmed |
| llama.cpp `--moe-cache-mib` (b12556, 4K window, vs. the same `--n-cpu-moe` without it) | | | 0.48–0.76× | — | dropped on this machine |

Ratios are taken inside each round (the baseline measured in the same round: 14.30–14.68 / 14.43–14.90 for MTP,
15.13–15.14 / 15.22–15.30 for the hybrid cache), so they are not the quotient of two rows of this table.

The [n-gram table measurement](results/2026-12-14-ple-direct.md) below uses a different model (Qwen4-35B-A3B), engine
(PolyStrata) and backend (HIP); its tok/s are not comparable with this table. For a Korean walkthrough (with an English
summary) of that run, see the [companion blog post](https://midopa-dept.github.io/posts/ple-direct-12gb-vram/).

**Worst case:** with a 103K-token prompt the first token comes after 862 s (baseline) / 725 s (MTP), and decode is
13.8 / 16.7 tok/s (1.21×, one run each).

**Not claimed:**
- No engine of our own. Both speed-ups are upstream llama.cpp features (MTP drafting in a release, `--moe-cache-hybrid`
  in an open PR) measured on this machine. Our own patch ([`patches/0001`](patches/), the GPU reads experts in host
  RAM in place) reached 1.09–1.14× in its confirmation round, under its 1.2× rule: not confirmed.
- Not lossless. Weights are not modified, no experts are dropped and reasoning stays on, but greedy outputs can
  differ from the baseline (with MTP all 8 test prompts diverge within 512 tokens; 3 of them gave the same output
  hash in an earlier, interrupted run, while the baseline reproduced all 8; with the hybrid cache it changes per
  request).
  Quality is checked separately. KL divergence against the baseline: MTP 0.0061 (main-model logits at the MTP
  placement and verify width; the draft itself is not in it) and hybrid 0.0044, each measured with its own build.
  Both are inside the batch-size floor (0.0061 for each build), but not zero: the placement-only floor is
  0.00035 / 0.00034, which MTP exceeds 17× and hybrid 13× ([results](results/2026-12-11-kld.md)).
- Numbers hold for this machine only. No NVIDIA numbers.
- PolyStrata is a third-party engine (an unmodified public release); `--ple-direct` is its flag, not ours. The
  n-gram table result is a candidate from one sequential round on fixed inputs (4K and 16K reads not measured), not an
  adopted configuration ([limits](results/2026-12-14-ple-direct.md#limits)).

Every number comes with the exact command, the engine release tag (or PR commit), the model sha256 and the
hardware row, and the worst case is reported next to the best case.

## Contents
1. [Hardware](#hardware)
2. [Why decode is slow today](#why-decode-is-slow-today)
3. [Measurements](#measurements)
4. [Trials](#trials)
5. [Prior art](#prior-art)
6. [Tools](#tools)
7. [Reproducing](#reproducing)
8. [License](#license)

## Hardware
| part | value |
|---|---|
| GPU | AMD Radeon RX 6700 XT 12 GB (RDNA2, 384 GB/s), Mesa RADV Vulkan |
| CPU | Intel Core i3-12100 (4 P-cores, AVX2, no AVX-512) |
| RAM | 32 GB DDR4-2400, 2 channels (38.4 GB/s peak) |
| GPU link | PCIe 4.0 x16 (31.5 GB/s peak per direction) |
| SSD | NVMe on PCIe 3.0 x4 (3.0 GB/s measured with O_DIRECT) |
| driver | Mesa 25.0.7 RADV (NAVI22, driverVersion 0x6400007, Vulkan 1.4.305) |
| OS | Linux 6.12.117 (Debian 13) |
| GPU stack, HIP runs | ROCm 10.2.0a20260930 runtime shipped inside the PolyStrata release asset (no system ROCm); Mesa RADV is not used |

Model files (Unsloth `Qwen3.6-35B-A3B-GGUF`):

| file | bytes | sha256 |
|---|---|---|
| `Qwen3.6-35B-A3B-UD-Q6_K.gguf` | 29,308,320,736 | `4fe53b148b46f9b88830e2a3055c5b15c3a4d1e3ddc9a1384a108d8b9d59f043` |
| `mtp-Qwen3.6-35B-A3B-Q8_0.gguf` (MTP draft head) | 1,990,649,920 | `8c59eac56ba630eeba657700fc7c4d252a8c9eea8dd4eb793e46558c14762ed0` |

## Why decode is slow today
Batch-1 MoE decode is a byte-moving problem, not a FLOP problem: one token of
Qwen3.6-35B-A3B needs ~6 GFLOP (under 1 ms of GPU compute) but reads ~3 GB of
weights. Batch 1 measured where the ~55 ms/token goes with `--n-cpu-moe 28`:
about 26 ms are expert bytes (the CPU streams its share at ~23 GB/s) and about
29 ms do not depend on bytes at all, roughly 0.7 ms for every layer that has
CPU-side expert work. So cutting bytes alone caps out near 34 tok/s; the
per-layer fixed cost has to go too. Expert popularity is strongly skewed (the
top 30 % of experts per layer take ~79 % of selections), which is what a
placement-based design can use.

## Measurements
Results land in [`results/`](results/) with one file per batch: [batch 1](results/2026-11-20-batch1.md),
[KL divergence](results/2026-12-11-kld.md), [n-gram table: BF16 vs IQ4_NL, mmap vs `--ple-direct`](results/2026-12-14-ple-direct.md).
The questions:

| id | question | method |
|---|---|---|
| B0 | does a newer llama.cpp release change the baseline? | `llama-bench`, same line, two tags |
| K1 | hand-off cost vs CPU kernel throughput | thread sweep; add hand-offs that move ~0 bytes with `-ot` |
| K5 | pinned vs mmap host->GPU copy during prefill | `llama-bench -lm mmap,none`, intercept of t(n) |
| K5b | can the GPU read experts in host RAM directly, and how fast? | [`bench/vkbw`](bench/vkbw/) |
| K8 | how skewed is expert popularity, and is it stable across texts? | `llama-imatrix` per-expert counts, [`tools/expert_counts.py`](tools/expert_counts.py) |
| Q1 | does MTP move the next-token distribution beyond the noise floor? | `llama-perplexity` KL divergence next to batch-size and placement floors |
| P1 | Qwen4-35B-A3B on PolyStrata (HIP): does reading the n-gram (PLE) table with O_DIRECT instead of mmap change speed or the next-token distribution, and does a BF16 table change anything? | 4 cells, 3 repeats each on a fresh server; teacher-forced top-8 KL next to a same-setting floor ([results](results/2026-12-14-ple-direct.md)) |

## Trials
Each method we try (speculative drafts, expert caches, other engines and models) is one page in
[`trials/`](trials/), written from a fixed template whose decision rule comes before the numbers. The page also
holds the order in which GPU trials run. Only adopted trials enter the next pinned configuration.

## Prior art
Expert placement for MoE models past VRAM is not new; what this repository adds is measurements on a combination we
did not find numbers for (AMD RDNA2, Linux RADV Vulkan, 4-core CPU, DDR4-2400).

| work | what it does | backend |
|---|---|---|
| [moex](https://github.com/AtanielSegundo/moe-checkpoint) | own engine: per-expert VRAM cache, missed experts computed on the CPU at the same time, MTP | CUDA |
| [llama.cpp PR #30594](https://github.com/ggml-org/llama.cpp/pull/30594) | `--moe-cache-hybrid`: hot experts in VRAM by a popularity profile, the rest computed on the CPU in parallel | CUDA first; builds and runs on Vulkan (row above) |
| [Colibri](https://github.com/JustVugg/colibri) | own C engine: per-expert Vulkan tier, resident experts on the GPU with the CPU doing the rest | CPU, Vulkan, CUDA, Metal |
| [KTransformers](https://github.com/kvcache-ai/ktransformers) | GPU-resident hot experts, CPU experts overlapped with GPU attention | CUDA, CPU |
| [PolyStrata](https://github.com/simplexai-labs/PolyStrata) | own engine for MoE models larger than VRAM: experts split between VRAM and host RAM; for Qwen4 the n-gram (PLE) table is read from disk, by mmap or by O_DIRECT with a row cache (`--ple-direct`) | HIP, CUDA |

Ours: the measurements above and in [`results/`](results/), and one patch whose result so far is "no gain"
([`patches/0001`](patches/)). Not ours: the expert cache, the CPU/GPU overlap, popularity-based placement, MTP
drafting, and the known issues we hit (greedy output changes under speculation, ngram drafting cost on hybrid
models) — those are reported upstream as data points on existing threads, not as findings.

## Tools
- [`bench/vkbw`](bench/vkbw/) — Vulkan probe: read bandwidth from VRAM / host write-combined / host cached / imported host memory, expert-sized gathers, per-layer dispatch chains, host->VRAM copies, submit/fence round trips.
- [`tools/expert_counts.py`](tools/expert_counts.py) — per-layer expert counts from `llama-imatrix` GGUF output; self-hit and cross-hit of a top-f slot table; Zipf exponent per layer.
- [`bench/profiles`](bench/profiles/) — the exact `llama-bench` argument lines.
- [`tools/ple_tally.py`](tools/ple_tally.py) — from the three data files of the n-gram table results: speed medians, sample counts, prompt lengths, S1 / S2, the checks based on the teacher-forcing summary, and the serving-phase resource rows (not the row cache counts or the behaviour cells).

## Reproducing
Every result file lists the command, the engine tag (for llama.cpp the `build:` line of
`llama-bench`) and the hardware row above. The models are public GGUF files: `Qwen3.6-35B-A3B`
(Unsloth UD-Q6_K) and, for the n-gram table measurement, `Qwen4-35B-A3B` (Unsloth `UD-Q4_K_XL/` shards plus the BF16 table
`engram/Qwen4-35B-A3B-engram-BF16.gguf_file`), with sha256 values in each result file.

## License
MIT (see `LICENSE`).
