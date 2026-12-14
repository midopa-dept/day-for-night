# Trials

**In short:** every method we try for serving a large model on one 12 GB consumer GPU (ours: RX 6700 XT, Vulkan) gets
one folder here, `trials/<YYYYMMDD>-<name>/README.md`, written from [`TEMPLATE.md`](TEMPLATE.md). The decision rule is
written before the first number. Only an **adopted** trial moves into the main runtime's next pinned configuration,
and a pinned configuration is not changed once it is fixed.

## Contents
1. [What a trial page holds](#what-a-trial-page-holds)
2. [Rules](#rules)
3. [Order](#order)
4. [Done and running](#done-and-running)

## What a trial page holds
Seven sections, in this order (see [`TEMPLATE.md`](TEMPLATE.md)):

1. Question
2. Hypothesis and decision rule — written before any result
3. Before renting or downloading — hardware, cost cap, downloads, stop conditions
4. Setup and versions — engine commit, model sha256, exact commands
5. Results — every repeat, with where the raw files are
6. Decision — adopted / parked / dropped
7. Next

## Rules
- **Rule first, numbers second.** Sections 1–4 are fixed before measuring. A choice made while looking at numbers
  (a cache size, a layer split) is a candidate; it is adopted only after a separate confirmation round, run in
  alternating pairs (base, trial, base, trial, …) with a fresh server per cell and the same threshold.
- **Speed, then quality.** When a method can change the output (speculation, a new kernel, a quantized model, a cache
  that moves experts between devices), it also needs a quality cell against the same baseline before it is adopted.
- **Same machine, one at a time.** GPU trials run one after another in the order below, never next to another
  measurement on the same card. Every server or benchmark we start has a time limit and is stopped and checked
  (VRAM back to idle) at the end.
- **Speed trials report** `llama-bench` pp512 and tg128 at context depths 0 to 64K, plus decode on real prompts
  (a 2K-token edit task and a 40-token free task, thinking on, greedy) and, for engine changes, KL divergence against
  the upstream build on the same model **next to its noise floor**: the same upstream build run twice, and once with
  only `-ub` changed. A KLD is read only against that floor. When a change acts only on the generation path
  (for example a cache that is used for ubatches of a few tokens), the KLD is taken with one token per ubatch
  (`-ub 1`), or it does not measure the change.
- **Small quality cells say what they can see.** A 21-question cell can only show a loss of about 3 questions
  (≈ 14 points); it is a smoke test that tool calls still work, and KLD is the main quality evidence.
- **Pinned configurations stay pinned.** A trial never edits the configuration that a running measurement uses; it
  proposes the next one.
- **Only decided trials are published.** A trial page goes public once section 6 says adopted, parked or dropped;
  planned and running trials are one line in the order table below.
- **Only what runs on the reference machine is a trial.** The reference machine is the 12 GB AMD card on Vulkan in
  the [README](../README.md#hardware). A method that needs other hardware is parked until it runs here; a number from
  rented hardware is at most one line in an appendix, not a row of the order table.
  *2026-12-14:* the same card driven through HIP (ROCm) also counts as the reference machine, so the HIP work
  noted under the order table on 2026-11-22 can come back as trial pages. A HIP trial states its backend on its page
  and is not compared with Vulkan rows of the README.
- **Engine changes are patches pinned to a tag, not a maintained fork.** A change lives as
  [`patches/<NNNN>-*.patch`](../patches/) against a release tag (or a short-lived fork branch while an upstream PR is
  open). When upstream merges or replaces it, the trial page says "superseded by upstream bNNNN" and the patch is
  frozen, not rebased.
- **One trial at a time; one in means one out.** At most one GPU trial is running and one approved trial is waiting.
  A new trial enters the order only by parking one that is already there (the change note says which).
- **A new public repository needs an adopted trial and code of its own.** Until a trial is adopted and has runtime
  code that does not fit in `patches/` and `tools/`, it stays one folder under `trials/`.
- **What stays private** (rented-hardware vendors, home network details, anything personal) is not written in a trial
  page; where a run depended on it, the page says so in one line.

## Order
GPU trials, in the order we intend to run them. The order can change when a result changes what is worth doing next;
when it does, the change is noted here with the date.

| # | trial | question | what it needs first | status |
|---|---|---|---|---|
| 0 | agent end-to-end (2×3) | for coding agents on 24 Terminal-Bench tasks, what wall-clock time and how many time-limit hits do the engines before and after the change give? | — | running |
| 1 | `moe-cache-hybrid` quality | llama.cpp PR #30594 (`--moe-cache-hybrid`) is 1.5–1.7× faster at a 160K window on this card; does it keep answer quality? KLD against the same build without the cache, next to its noise floor; a `-ub 512` check of whether the per-request output change is batching/numerics; the 21-question smoke cell. | an eval route to the trial server; a GPU window outside the agent nights | waiting |
| — | Kintsugi-27B | how does the Kintsugi engine (MIT) with its 27B model compare with a standard IQ2 GGUF of Qwen3.8-27B? | it runs on CUDA only: parked until its op runs on Vulkan here (a CPU version exists) | parked |

The 2×3 trial publishes facts only: for one local coding agent, wall-clock time and time-limit hits with the
engine before and after the change, with n. The agent is our own; that is stated next to the numbers. With 24 tasks run once and few passes, the run cannot rank agents, and no ranking of agents is
published.

Changes to the order:
- 2026-11-22: Kintsugi-27B parked (needs CUDA; the reference-machine rule above). The 2×3 question narrowed to the
  facts it can show (wall-clock and time-limit hits, see below the table). The hybrid quality cell gains KLD with its
  noise floor and a `-ub 512` determinism check.
- 2026-11-22: the hybrid quality cell moved from last to first among GPU trials — the speed is already confirmed, it
  needs no download or new build, and it is the nearest candidate for the next pinned configuration.
- 2026-11-22: the three Inkling-2-Mini trials (upstream baseline, the `inkling2-speed` model-side commits, its fused
  kernels on HIP) are worked on outside this order; each comes back here as one trial page once it is decided.
- 2026-12-14: `20261214-ple-direct` (Qwen4-35B-A3B on PolyStrata, HIP) decided as a candidate; it ran outside this
  order, as one GPU run on the same card, and is listed below. The reference-machine rule now includes HIP on this card.

## Done and running
Pages for these follow the template; until they are written here, the numbers are summarised in the results files.

| trial | decision | short result |
|---|---|---|
| `20261121-mtp-draft` | adopted (pinned configuration 2, engine side) | the model's MTP head as draft (`--spec-type draft-mtp`, default draft length) at a 160K window: decode 1.59–1.75× in two alternating pairs; the 21-question quality cell (run at a 32K window) showed no loss it could detect (18 vs 17 for the baseline); KL divergence 0.0061, inside its noise floor of 0.0061 ([results](../results/2026-12-11-kld.md)). |
| `20261121-moe-cache-hybrid` | speed confirmed, quality pending (trial 1 above) | PR #30594 built for Vulkan without changes: 160K window, `--n-cpu-moe 40` + 5632 MiB adaptive cache → 1.51–1.71× over both the same build without cache and the pinned baseline. Greedy output changes from request to request (reproducible on a fresh server) — a defect candidate until the quality cell. |
| [`20261214-ple-direct`](20261214-ple-direct/README.md) | candidate (one sequential round; alternating pairs next) | Qwen4-35B-A3B on PolyStrata v0.2.20-poly.12 (HIP): the n-gram table read with `--ple-direct` decoded 69.4 vs 52.45 tok/s for mmap (×1.323, fixed inputs) while the engine read 2.05–2.99 GiB from disk per serving phase instead of 21.0–29.1 GiB; the BF16 table ran at the same speed and its next-token effect stayed below the pre-set threshold (1.293× the floor) ([results](../results/2026-12-14-ple-direct.md)). |
