# 20261214-ple-direct — does reading Qwen4's n-gram table with O_DIRECT beat mmap, and does a BF16 table help?

**Status:** candidate
**Engine:** PolyStrata v0.2.20-poly.12 @ `461eeedf3863208539302fe731624cfc2dbfd16e` (upstream HIP release asset, unmodified)  ·  **Model:** unsloth/Qwen4-35B-A3B-GGUF @ `3260a77d6f04ad2a5b227b1915b6a1d148140fad`, `UD-Q4_K_XL/` two shards + `engram/Qwen4-35B-A3B-engram-BF16.gguf_file`, saved locally as `Qwen4-35B-A3B-engram-BF16.gguf` (sha256 values in the [results](../../results/2026-12-14-ple-direct.md#setup))  ·  **Hardware:** see [README](../../README.md#hardware)

Sections 1–4 were fixed in a design file before the first measurement and its hash was recorded then. This page is
their English translation, written after the run. Where the run departed from the design or from the
[trial rules](../README.md#rules), section 4 says so.

## 1. Question
Qwen4-35B-A3B has a per-token n-gram embedding table (PLE, [128, 160,003,584]) as its second shard: 11.5 GB in
IQ4_NL, 41 GB in BF16. On a 12 GB card with 32 GB of RAM the table stays on disk. Does reading it with O_DIRECT and a
row cache (`--ple-direct`) instead of mmap change decode speed or the next-token distribution, and does the BF16
table change anything compared with IQ4_NL?

## 2. Hypothesis and decision rule (written before any result)
- Hypothesis: the design stated none beyond the two questions; it fixed the comparisons and thresholds below.
- Comparison: four cells on one engine build and one weights file — C (BF16, `--ple-direct`), A (IQ4_NL, mmap),
  B (IQ4_NL, `--ple-direct`), A2 (A again, after B). A and A2 together are `A_pool`. Order fixed in the design:
  C → A → B → A2, a fresh engine per cell.
- Measurements: chat and two long-read prompts, 3 repeats each per cell, median; teacher forcing on 4 prompts
  against cell C's greedy answers, top-8 approximate KL (KL8) and top-1; three small behaviour cells.
- Rule:
  - S1 (direct is not slower): B / A_pool ≥ 0.97 decode and ≥ 0.85 long-read prefill.
  - S2 (BF16 same speed): C / B ≥ 0.98 decode and ≥ 0.95 long-read prefill.
  - Table effect: mean KL8 of (C vs A, C vs A2) > 2 × KL8(A vs A2) + 0.001 and their mean top-1 ≤ C self top-1 − 1.
  - Read path neutral: KL8(A vs B) ≤ 2 × KL8(A vs A2) + 0.001.
  - Outcome: S1 fails → keep A. Otherwise, C regresses in a behaviour cell → B. Otherwise, S2 and (table effect or
    C better on stray ideographs) → C. Otherwise → B.
- Quality cell: the teacher-forcing comparison above; behaviour cells only look for a regression (stray CJK
  ideographs in Korean answers: C differs only outside the floor \|A − A2\|; agent coding: C < min(A, A2, B) − 1).

## 3. Before renting or downloading
- Hardware: the reference machine only, no rented hardware, no cost.
- Downloads: the BF16 table `engram/Qwen4-35B-A3B-engram-BF16.gguf_file` (40,960,917,696 bytes) from the model
  repository at the pinned revision, checked against its sha256 and saved locally as `Qwen4-35B-A3B-engram-BF16.gguf`.
- Stop conditions: a CPU check first — the BF16 file's sha256 and header, the IQ4_NL table's relative error
  against BF16 within [0.06, 0.09] on 3,000 random rows, and ggml's IQ4_NL dequantization matching our reader.
  If any of these failed, no GPU time. A 4-hour cap on the GPU run.

## 4. Setup and versions
- Engine: the release asset `strata-poly-linux-x64-hip-rdna2-12b1aa6eb62bc3af.tar.gz` (sha256
  `c4e6cb0dc7e1299363eb6684ae94b6c97f4314582d3a23b48e7796541e8ef332`), ROCm runtime inside the asset. HIP, not Vulkan.
- Server line per cell: `strata-poly --serve --model <shard 1> --max-context 163840 --tail-skip 0 --vram-reserve-mib 1024 [--ple-direct]`,
  behind the release's OpenAI-compatible server, a fresh server per cell. The BF16 cell uses a folder of two links
  (shard 1 → weights, shard 2 → the local `Qwen4-35B-A3B-engram-BF16.gguf`).
- Teacher forcing: the engine's command-line mode, `--follow <answer> --top-probs 8`.
- Scripts: [`tools/ple_tally.py`](../../tools/ple_tally.py) recomputes, from the three files in
  [`results/data/2026-12-14-ple-direct/`](../../results/data/2026-12-14-ple-direct/), the speed medians, sample
  counts and prompt lengths, S1 / S2, the checks that use the teacher-forcing summary, and copies the serving-phase
  resource rows. It does not cover the row cache counts, the CPU check or the behaviour cells
  ([details](../../results/2026-12-14-ple-direct.md#reproducing)).

**Deviations from the trial rules and the design** (kept, not hidden):
- Reference machine: the [rules](../README.md#rules) name the card on Vulkan. This trial runs the same card through
  HIP (see the 2026-12-14 note there).
- Speed measurements: the rules ask for `llama-bench` pp512 / tg128 at depths 0–64K and decode on a 2K edit prompt
  and a 40-token free prompt with thinking on. This engine has no `llama-bench`. The trial used its own prompts
  (44-token chat, 9,031- and 36,311-token reads) with temperature 0, thinking off and the engine's default
  speculative decoding. The behaviour cells used other settings (temperature 0.2 and 0.6 with thinking on for the
  coding and Lean cells; see the [results](../../results/2026-12-14-ple-direct.md#behaviour-cells)).
- Quality: the rules ask for `llama-perplexity` KL divergence against an upstream build. Here the quality cell is a
  top-8 approximate KL from teacher forcing against the same engine's own cell C, with a one-pair floor (A vs A2).
- Order: cells ran once each in sequence (C, A, B, A2), not in alternating pairs. That is why the status is
  candidate, not adopted.
- Prompt lengths: the design called the long reads 4K and 16K; they came out at 9,031 and 36,311 tokens. 4K and 16K
  were not measured. Cell A2 got prompts one token longer (45 / 9,032 / 36,312), and the long prompts name the cell
  and repeat in their first line.

## 5. Results
All numbers, every repeat, and the limits: [results/2026-12-14-ple-direct.md](../../results/2026-12-14-ple-direct.md).
Raw files published: [`speed.jsonl`](../../results/data/2026-12-14-ple-direct/speed.jsonl) (36 responses),
[`tf-summary.tsv`](../../results/data/2026-12-14-ple-direct/tf-summary.tsv),
[`resources.tsv`](../../results/data/2026-12-14-ple-direct/resources.tsv). Engine logs and the behaviour prompts stay
private (they name machine paths and our own task sets).

| check | value | rule | result |
|---|---|---|---|
| S1 | B / A_pool 1.3232 decode · 1.0042 36K prefill | ≥ 0.97 · ≥ 0.85 | holds |
| S2 | C / B 0.9827 · 1.0072 | ≥ 0.98 · ≥ 0.95 | holds |
| Table effect | IQ4_NL mean KL8 0.0119267563 = 1.293× floor 0.0092264812; threshold 0.0194529625 | KL and top-1 | no (above floor, below threshold) |
| Read path | KL8(A vs B) 0.0080565086 | ≤ 0.0194529625 | neutral |
| Stray ideographs | C 41 · A 70 · B 33 · A2 28, floor 42 | outside floor | same |
| Agent coding | C 11/12 · A 10 · B 10 · A2 9 | C < min − 1 | no regression |

Chat decode medians: C 68.2, A 50.5, B 69.4, A2 58.8 tok/s; A_pool 52.45. Engine reads from disk during serving
(all files the process read): A 29.11 GiB, A2 21.02 GiB, B 2.99 GiB, C 2.05 GiB. Table-only reads of the row cache:
C 1.95 GiB, B 1.82 GiB. Why mmap read more is a hypothesis (page-cache competition), not measured here.

## 6. Decision
**Candidate: B (IQ4_NL table + `--ple-direct`).** The outcome map gives B: S1 holds, C does not regress, and there
is no table effect under the rule. The BF16 table is not used. This is decided for these fixed inputs only.

Open facts, not folded into the decision: C's self top-1 is 975/989 (cause not tested). The prompt differences
between cells are not shown to be harmless. The floor is one pair, with no confidence interval.

## 7. Next
- A confirmation round in alternating pairs (A, B, A, B, …), fresh server per cell, the same thresholds, with
  prompts identical across cells — needed before **adopted**.
- 4K and 16K reads, if those lengths matter, under a new rule fixed in advance.
- poly.13 / poly.14 are not measured; upstream issue #685 reports a pre-prefill stall with `--ple-direct` there.
