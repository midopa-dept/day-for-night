# <YYYYMMDD>-<name> — <one-line question>

<!-- Copy this file to trials/<YYYYMMDD>-<name>/README.md. Fill sections 1–4 before the first measurement
     and do not change them after numbers come in; if they must change, add a dated note under them that says
     what changed and why, and treat the earlier runs as development data. -->

**Status:** planned | running | adopted | parked | dropped
**Engine:** <upstream tag or fork branch @ commit>  ·  **Model:** <repo / file, sha256>  ·  **Hardware:** see [README](../../README.md#hardware)

## 1. Question
What this trial tries to find out, in one or two sentences, and why it matters for batch-1 decode on a 12 GB card.

## 2. Hypothesis and decision rule (written before any result)
- Hypothesis: …
- Comparison: what is measured against what (same build? same `--n-cpu-moe`? same context?).
- Measurements: which prompts, how many tokens, how many repeats, which statistic (median of N after one warm-up).
- Rule: the exact thresholds that make it **adopted**, **parked** or **dropped** (for example "all ratios ≥ 1.3 in three
  alternating pairs"). A choice made while looking at data is a candidate only; it needs a separate confirmation round
  with the same threshold.
- Quality cell (when the output can change): which eval, which baseline, what drop counts as a loss.

## 3. Before renting or downloading
- Hardware: the home machine only, or rented hardware (type, hours, cost cap).
- Downloads: what, size, source.
- Stop conditions: what makes us stop early (for example the build fails, the model does not fit, the first 10 minutes
  show no gain).

## 4. Setup and versions
- Engine: repository, branch, commit; build flags.
- Model: file name, source, sha256.
- Exact command lines (server or `llama-bench`), one per cell.
- Scripts: which files in [`tools/`](../../tools/) and with which arguments.

## 5. Results
Tables with every repeat, not only the median. Each table says the date, the engine commit and the command it came from.
Raw files: where they are (inside this folder, or a note that they stay private and why).

## 6. Decision
adopted / parked / dropped, with the rule from section 2 quoted next to the numbers that decided it. Anything the rule
did not cover is listed as an open fact, not folded into the decision.

## 7. Next
What follows from this result: the next trial, a question for upstream, or nothing.
