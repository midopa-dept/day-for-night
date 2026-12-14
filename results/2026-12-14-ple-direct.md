# n-gram (PLE) table: BF16 vs IQ4_NL, mmap vs `--ple-direct` — 2026-12-14

Question: Qwen4-35B-A3B carries a large per-token n-gram embedding table (PLE) next to its experts. On this card
the table is read from disk. Does reading it with O_DIRECT and a row cache (`--ple-direct`) instead of mmap
change decode speed or the next-token distribution? And does the full-precision BF16 table (41 GB) change
anything compared with the IQ4_NL table that ships in the quantized model (11.5 GB)?

The decision rule below was written down, and its file hashed, before the first run. Numbers that changed after
review are given with their raw values; the rounding rule is stated once in [Next-token distribution](#next-token-distribution).

**In short:** reading the table with `--ple-direct` decoded 69.4 tok/s against 52.45 for the shipped mmap path
(×1.323, one round, fixed inputs). During the serving phase the engine process read 21.0–29.1 GiB from disk with
mmap and 2.05–2.99 GiB with `--ple-direct` (all engine reads, not only the table).
The BF16 table ran at the same speed as the IQ4_NL table. Its effect on the next-token distribution was above the
same-setting noise floor (1.293× the floor) but below the threshold fixed in advance, so this run cannot say that
BF16 is better. Recommendation for this machine and these inputs: keep the IQ4_NL table and add `--ple-direct`.
Trial page: [`trials/20261214-ple-direct`](../trials/20261214-ple-direct/README.md) (status: candidate).

## Contents
1. [Setup](#setup)
2. [Cells](#cells)
3. [Decision rule (fixed before the run)](#decision-rule-fixed-before-the-run)
4. [CPU check of the two tables](#cpu-check-of-the-two-tables)
5. [Speed](#speed)
6. [Disk and memory](#disk-and-memory)
7. [Next-token distribution](#next-token-distribution)
8. [Behaviour cells](#behaviour-cells)
9. [Decision](#decision)
10. [Limits](#limits)
11. [Reproducing](#reproducing)

## Setup
- Hardware: the [README](../README.md#hardware) table (RX 6700 XT 12 GB, i3-12100, 32 GB DDR4-2400, NVMe on PCIe
  3.0 x4, ext4). All three model files were on the NVMe drive during the run.
- Engine: [PolyStrata](https://github.com/simplexai-labs/PolyStrata) v0.2.20-poly.12
  (commit `461eeedf3863208539302fe731624cfc2dbfd16e`), the upstream release asset
  `strata-poly-linux-x64-hip-rdna2-12b1aa6eb62bc3af.tar.gz` (178,996,373 bytes, sha256
  `c4e6cb0dc7e1299363eb6684ae94b6c97f4314582d3a23b48e7796541e8ef332`), unmodified. It is a HIP build; the ROCm
  runtime (10.2.0a20260930) comes inside the asset. **This run uses HIP, not Mesa RADV Vulkan.** The numbers are
  not comparable with the llama.cpp Vulkan rows in the README (different engine, backend, model and quantization).
- Model: [unsloth/Qwen4-35B-A3B-GGUF](https://huggingface.co/unsloth/Qwen4-35B-A3B-GGUF) at revision
  `3260a77d6f04ad2a5b227b1915b6a1d148140fad`:

  | path in the repository at that revision | local name in this run | bytes | sha256 |
  |---|---|---|---|
  | `UD-Q4_K_XL/Qwen4-35B-A3B-UD-Q4_K_XL-00001-of-00002.gguf` (weights) | same file name | 24,719,106,144 | `c70ce391c1a6bb464837e52c5c5648292cb48b7ab38fb01b2238ed0676b97cb8` |
  | `UD-Q4_K_XL/Qwen4-35B-A3B-UD-Q4_K_XL-00002-of-00002.gguf` (n-gram table, IQ4_NL) | same file name | 11,520,258,240 | `419b93856e79a6f2338160d98d3b6b75042c57786af92c3010405b7b808dc4b4` |
  | `engram/Qwen4-35B-A3B-engram-BF16.gguf_file` (n-gram table, BF16) | `Qwen4-35B-A3B-engram-BF16.gguf` | 40,960,917,696 | `a58ad32bc6398722fb79ea3a67f3cce6ac43888cec3842aefd0e10d52016a68f` |

  The model repository stores the standalone tables with a `.gguf_file` ending so that tools do not load them as
  models; we saved the BF16 table under the local name above. The sha256 is that of the downloaded bytes, which the
  renaming does not change.

- Server: the release's OpenAI-compatible server in front of the engine, one fresh server per cell. Engine line
  (`<shard 1>` is the first file above, or the BF16 pair below):

  ```
  strata-poly --serve --model <shard 1> --max-context 163840 --tail-skip 0 --vram-reserve-mib 1024 [--ple-direct]
  ```

  Speed requests ([Speed](#speed)): temperature 0, thinking off (`enable_thinking: false`), no prompt cache hits
  (`cached_tokens` 0 in every response). Speculative decoding was the engine default (on); each speed response
  reports drafts proposed and accepted. The behaviour cells used other request settings, listed in
  [Behaviour cells](#behaviour-cells).
- BF16 cell: a folder with two links, `…-00001-of-00002.gguf` → the weights file and `…-00002-of-00002.gguf` →
  the local `Qwen4-35B-A3B-engram-BF16.gguf`. This release loads the second shard by name and does not check its split number, so no file was
  edited or converted.

## Cells
Run once each, in this order, each on a fresh server:

| cell | n-gram table | read path | added flag |
|---|---|---|---|
| C | BF16 (`engram/…-BF16.gguf_file`, linked as shard 2) | O_DIRECT + row cache | `--ple-direct` (BF16 needs it) |
| A | IQ4_NL (as shipped) | mmap (engine default) | — |
| B | IQ4_NL (as shipped) | O_DIRECT + row cache | `--ple-direct` |
| A2 | IQ4_NL (as shipped) | mmap | — (A again, after B: the noise floor) |

`A_pool` is A and A2 together (6 values per prompt instead of 3).

## Decision rule (fixed before the run)
| check | rule |
|---|---|
| S1: direct read is not slower | B / A_pool ≥ 0.97 for chat decode and ≥ 0.85 for the long-read prefill |
| S2: BF16 runs at the same speed | C / B ≥ 0.98 for chat decode and ≥ 0.95 for the long-read prefill |
| Table effect | mean KL8 of (C vs A, C vs A2) > 2 × floor + 0.001 **and** their mean top-1 ≤ C-vs-C top-1 − 1 point; floor = KL8(A vs A2) |
| Read path neutral | KL8(A vs B) ≤ 2 × floor + 0.001 |
| Stray ideographs | C differs only if it is outside the floor \|A − A2\| from all of A, A2, B |
| Agent coding regression | C passes fewer than min(A, A2, B) − 1 |

Outcome map: S1 fails → keep A. Otherwise, C regresses in a behaviour cell → switch to B. Otherwise, S2 holds and
(table effect or C better on stray ideographs) → switch to C. Otherwise → switch to B.

## CPU check of the two tables
Before any GPU time, on the CPU only:
- Headers: BF16 type 30, IQ4_NL type 20, both [128, 160,003,584]; 256 and 72 bytes per row.
- 3,000 random rows: relative RMSE of IQ4_NL against BF16, median 0.075705 (gate [0.06, 0.09]), p99 0.088884,
  largest 0.097679. The model card gives 0.0758.
- 64 rows dequantized with ggml's `dequantize_row_iq4_nl` and with our reader: largest difference 0.0.
- The 64,723 distinct rows that the evaluation prompts touch: median 0.075713, p99 0.088132, largest 0.099664. These
  summary values are close to those of the random rows; we compared only these summaries, not the distributions.
- Row reuse: in the six long agent contexts (123,828 tokens) 1,981,248 rows are requested and 14,879 are distinct, so
  99.2 % of requests repeat an earlier row; in the short prompts 24–46 %. That is what a row cache can use.

## Speed
Three requests per cell and prompt. Chat: "Explain how a hash map handles collisions, with an example in plain
English. Variant <cell>-<repeat>.", up to 512 tokens. Long reads: a generated service log of 160 or 640 lines with
the question "which status code appears least often?", up to 128 tokens. Prompt sizes came out at 9,031 and
36,311 tokens (see [Limits](#limits) for the design's 4K / 16K names). Every repeat
([`data/…/speed.jsonl`](data/2026-12-14-ple-direct/speed.jsonl)):

| cell | prompt | tokens | prefill tok/s (3 repeats) | decode tok/s (3 repeats) | drafts accepted / proposed |
|---|---|---|---|---|---|
| C | chat | 44 | 83.3 · 111.5 · 112.7 | 62.8 · 68.2 · 74.5 | 250/331 · 259/341 · 269/333 |
| C | 9K read | 9,031 | 1060.9 · 1094.1 · 1096.4 | 52.3 · 63.0 · 71.0 | 27/39 · 27/35 · 73/79 |
| C | 36K read | 36,311 | 1211.2 · 1216.8 · 1218.9 | 67.5 · 69.2 · 69.8 | 67/85 · 72/83 · 31/40 |
| A | chat | 44 | 75.4 · 115.7 · 113.5 | 40.3 · 50.5 · 54.4 | 241/344 · 244/341 · 284/375 |
| A | 9K read | 9,031 | 874.8 · 1091.7 · 1094.6 | 44.7 · 65.4 · 65.0 | 23/26 · 26/29 · 27/34 |
| A | 36K read | 36,311 | 1201.9 · 1215.4 · 1215.2 | 49.6 · 56.1 · 57.6 | 34/42 · 71/91 · 73/97 |
| B | chat | 44 | 82.8 · 108.4 · 112.7 | 61.3 · 69.4 · 71.7 | 256/318 · 269/388 · 275/381 |
| B | 9K read | 9,031 | 1035.6 · 1090.6 · 1094.6 | 44.8 · 65.1 · 66.0 | 24/41 · 28/36 · 27/40 |
| B | 36K read | 36,311 | 1207.8 · 1208.1 · 1210.4 | 66.5 · 68.7 · 67.1 | 71/88 · 32/40 · 69/94 |
| A2 | chat | 45 | 78.4 · 112.1 · 108.9 | 49.7 · 58.8 · 60.1 | 250/325 · 262/329 · 267/346 |
| A2 | 9K read | 9,032 | 917.5 · 1095.1 · 1091.2 | 49.9 · 54.4 · 59.5 | 31/37 · 32/42 · 28/39 |
| A2 | 36K read | 36,312 | 1179.1 · 1204.3 · 1193.4 | 56.2 · 51.9 · 53.7 | 30/43 · 82/93 · 69/100 |

Medians of the three repeats:

| cell | table · read | chat decode | 9K read prefill | 36K read prefill | decode after the 36K read |
|---|---|---|---|---|---|
| C | BF16 · direct | 68.2 | 1094.1 | 1216.8 | 69.2 |
| A | IQ4_NL · mmap | 50.5 | 1091.7 | 1215.2 | 56.1 |
| B | IQ4_NL · direct | 69.4 | 1090.6 | 1208.1 | 67.1 |
| A2 | IQ4_NL · mmap | 58.8 | 1091.2 | 1193.4 | 53.7 |
| A_pool | IQ4_NL · mmap | 52.45 | | 1203.1 | |

- S1: B / A_pool = 1.323164919 (decode), 1.004155931 (36K prefill) → **holds**. B decodes 32.316 % faster than
  A_pool; A_pool is 24.424 % slower than B (the same gap seen from both ends).
- S2: C / B = 0.982708934 (decode), 1.007201391 (36K prefill) → **holds**.
- Prefill barely moves between cells: the 36K medians span 1193.4–1216.8 (1.961 %), the 9K medians 1090.6–1094.1
  (0.321 %).
- Decode range of the single repeats. Chat and 36K read (12 per read path): mmap (A, A2) 40.3–60.1 tok/s,
  `--ple-direct` (C, B) 61.3–74.5. With the 9K read included (18 per read path): mmap 40.3–65.4, `--ple-direct`
  44.8–74.5, so the two ranges overlap on that prompt.

## Disk and memory
Sampled every 10 s during each cell's serving phase, for the engine process
([`data/…/resources.tsv`](data/2026-12-14-ple-direct/resources.tsv)):

| cell | engine read from disk (all files) | same in GiB | major page faults | MemAvailable median | page cache median |
|---|---|---|---|---|---|
| C | 2,099.4 MiB | 2.05 | 938 | 28,207.5 MiB | 25,608.5 MiB |
| A | 29,808.9 MiB | 29.11 | 335,801 | 29,057 MiB | 29,219 MiB |
| B | 3,063.1 MiB | 2.99 | 16,267 | 28,753 MiB | 28,453 MiB |
| A2 | 21,525.4 MiB | 21.02 | 256,960 | 29,121 MiB | 29,250 MiB |

The engine's read counter covers every file the process reads (weights and table). The table alone is counted
only on the `--ple-direct` path, by the row cache:

Row cache count at engine exit (`--ple-direct` cells, table reads only):

| cell | rows asked | from the row cache | SSD reads | bytes read | time waiting |
|---|---|---|---|---|---|
| C | 5,205,616 | 4,693,204 | 481,983 | 2,096,209,920 (1.95 GiB) | 8,646.2 ms |
| B | 5,264,224 | 4,763,822 | 469,383 | 1,952,038,912 (1.82 GiB) | 8,383.7 ms |

What was observed together: in the mmap cells the engine read 7–14 times as much from disk and had 16–358 times as
many major page faults as in the `--ple-direct` cells, and chat decode was slower. **Hypothesis, not measured:** with
mmap the 11.5 GB table and the 24.7 GB weights file compete for 32 GB of page cache, so pages are evicted and read
again during serving, while the row cache keeps the rows it reuses. We did not measure eviction, re-reads per row
or per-row history, so this run does not show that mechanism.

## Next-token distribution
Teacher forcing with the engine's command-line mode. First, cell C generated greedy answers (up to 256 tokens) to
four prompts: "Explain how a hash map handles collisions, with an example in plain English.", "Write a short project
status update for a team that finished a database migration this week.", "Write a Python function that parses an
ISO 8601 date string and returns the weekday name. Include docstring and tests." and a short C function with an
off-by-one loop to review. The answers had 221, 256, 256 and 256 tokens: 989 positions. Every cell then read the
same prompts and answers (`--follow <answer> --top-probs 8`). At each position we compare the top-8 probabilities.

KL8 is an approximation of KL(reference ‖ cell) from the top 8 entries plus one bucket for the rest. A token that
is missing from the cell's top 8 gets the cell's 8th probability. Top-1 is the share of positions where the cell's
first choice is the reference answer token. Raw values are in [`data/…/tf-summary.tsv`](data/2026-12-14-ple-direct/tf-summary.tsv).
Rounding: shown values are rounded half up from the raw value at the digits shown.

| comparison | top-1 (of 989) | KL8 |
|---|---|---|
| C vs C (same cell, two paths) | 975 (98.584 %) | 0 |
| C vs A | 962 (97.270 %) | 0.0112038869 |
| C vs B | 962 (97.270 %) | 0.0107374726 |
| C vs A2 | 964 (97.472 %) | 0.0126496256 |
| A vs A2 (same setting twice: floor) | 964 (97.472 %) | 0.0092264812 |
| A vs B (read path only) | 962 (97.270 %) | 0.0080565086 |

- Table effect: the IQ4_NL mean KL8 is 0.0119267563, 1.293× the floor of 0.0092264812, and below the threshold of
  0.0194529625. The top-1 part holds (97.371 % ≤ 98.584 % − 1 point); both parts are needed, so **no table effect
  under the rule**. This is "above the floor, below the threshold", not "no difference".
- Read path: KL8(A vs B) 0.0080565086 ≤ 0.0194529625 → **neutral**. Of the six rows, C vs C and A vs B are below the
  floor; leaving out the self-comparison, only A vs B is.
- C vs C is 975 of 989, not 989: the greedy generation and the teacher-forced read of the same cell disagree at 14
  positions. We did not test why.

## Behaviour cells
Small cells that look for a visible regression; their prompts are our own and are not published. Their request
settings differ from the speed requests:

| cell | temperature | thinking | other |
|---|---|---|---|
| stray CJK ideographs | 0 | per prompt: off for 36, on for 18 of the 54 | up to 400 tokens for short prompts |
| agent coding tasks | 0.2 | on (reasoning budget 512 tokens) | fixed seed per task and run, the same in every cell |
| Lean 4 proof task | 0.6 | on (reasoning budget 2,048 tokens) | seeds 0–3 of a fixed base, the same in every cell |

| cell | stray CJK ideographs in Korean answers (54 prompts) | agent coding tasks (4 tasks × 3 runs) | Lean 4 proof task (4 runs, recorded only) |
|---|---|---|---|
| C | 41 | 11 / 12 | 2 / 4 |
| A | 70 | 10 / 12 | 0 / 4 |
| B | 33 | 10 / 12 | 2 / 4 |
| A2 | 28 | 9 / 12 | 0 / 4 |

- Stray ideographs: A and A2 (the same setting) differ by 42, so this cell cannot separate the cells → **same**.
  All 54 requests per cell returned 200.
- Agent coding: C 11 is not below min(10, 9, 10) − 1 → **no regression**. The 8 failures: tests failing 5, lint 3.
- The Lean task is outside the rule (n = 4). With the same seed, answers can differ between cells; of the 16
  answers, three had identical text (cell A seeds 0 and 1, cell B seed 0), the rest all differ.

## Decision
| check | value | rule | result |
|---|---|---|---|
| S1 | 1.3232 · 1.0042 | ≥ 0.97 · ≥ 0.85 | holds |
| S2 | 0.9827 · 1.0072 | ≥ 0.98 · ≥ 0.95 | holds |
| Table effect | KL8 0.0119267563 vs threshold 0.0194529625; top-1 97.371 vs 97.584 | both | no |
| Read path | 0.0080565086 ≤ 0.0194529625 | | neutral |
| Stray ideographs | floor 42 | | same |
| Agent coding | C 11 vs min 9 − 1 | | no regression |

By the outcome map: **switch to B (IQ4_NL table + `--ple-direct`)**, for this machine and these inputs. The BF16
table is not used. In this repository's trial terms the status is **candidate**: one round with the cells in
sequence, not alternating pairs ([trial page](../trials/20261214-ple-direct/README.md)).

## Limits
1. Fixed inputs only. The prompts were 44–45 tokens (chat), 9,031–9,032 and 36,311–36,312 tokens (long reads).
   The design named the long reads "4K" and "16K"; reads of 4K and 16K tokens were **not** measured, and nothing
   here speaks for those lengths. S1 and S2 were read on the 36K read.
2. Cell A2 received prompts one token longer than the other cells (45 / 9,032 / 36,312). The long prompts also
   carry a first line that names the cell and repeat ("Session <cell>-<repeat>-…"), and the chat prompt a
   "Variant" label. We did not show that this has no effect.
3. One round, cells in sequence C → A → B → A2 on fresh servers, not alternating pairs. Single-repeat decode on
   the chat and 36K prompts ranged 40.3–60.1 tok/s with mmap and 61.3–74.5 with `--ple-direct` (12 each); with the
   9K prompt included the ranges overlap (40.3–65.4 and 44.8–74.5, 18 each). The cause of the mmap spread was not
   measured.
4. In the speed requests speculative decoding was the engine default (on) and thinking was off. Decode tok/s
   include draft acceptance, and the long-read decode covers 50–128 tokens. The behaviour cells used other settings
   (see [Behaviour cells](#behaviour-cells)).
5. KL8 is an approximation over the top 8 probabilities from teacher forcing on 989 positions. The floor is one
   pair (A vs A2). There is no confidence interval and no equivalence test; "below the threshold" does not mean
   "no effect".
6. The reference cell's self top-1 is 975/989. We did not determine why it is not 989.
7. Behaviour cells are small (54 prompts, 12 runs, 4 runs). They can only show a large regression.
8. Only v0.2.20-poly.12 was measured. The pre-prefill stall reported upstream for `--ple-direct` in poly.13/14
   (issue #685) does not apply to this release and was not tested here.
9. The recommendation (IQ4_NL table + `--ple-direct`) holds for this machine and these inputs only.

## Reproducing
What is published lets you check the numbers above and set up a comparable run; it does not replay the run
request for request. The log text of the long reads and the fourth teacher-forcing prompt are described here, not
published in full, and the behaviour prompts and the engine logs stay private.

1. Download the release asset and the three model files above (paths in [Setup](#setup)); check the sha256 values.
2. For each cell, start the release server with the engine line from [Setup](#setup) and send chat and long-read
   requests like those in [Speed](#speed) (3 repeats, temperature 0, thinking off). Use a fresh server per cell.
3. Teacher forcing: generate the reference answers with cell C (`--max-new 256`), then for each cell run the
   engine with `--tokens <prompt> --follow <answer> --top-probs 8 --max-new <answer length> --max-context 40960
   --tail-skip 0 --vram-reserve-mib 1024` and the cell's flags.
4. From the three data files only:

   ```
   PYTHONHASHSEED=0 python3 -s -B tools/ple_tally.py results/data/2026-12-14-ple-direct
   ```

   [`tools/ple_tally.py`](../tools/ple_tally.py) recomputes from `speed.jsonl` the per-cell medians, sample counts
   and prompt lengths, the A_pool medians and the S1 / S2 ratios and checks; from `tf-summary.tsv` the top-1
   percentages and the table-effect and read-path checks (it does not recompute KL8 from probabilities: the file
   holds the KL8 values); and it copies the serving-phase rows of `resources.tsv`. The single repeats are read
   directly from `speed.jsonl`. It does not cover the row cache counts, the CPU check, the behaviour cells or the
   final choice of cell. Its output matched the analysis script fixed before the run at every digit that script
   prints, and two runs gave the same bytes.
