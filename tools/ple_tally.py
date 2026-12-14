#!/usr/bin/env python3
"""Recompute part of results/2026-12-14-ple-direct.md from the three files of its data folder.

    PYTHONHASHSEED=0 python3 -s -B tools/ple_tally.py results/data/2026-12-14-ple-direct

Reads speed.jsonl, tf-summary.tsv and resources.tsv and prints one JSON object (sorted keys) with:
- from speed.jsonl: per-cell medians of 3 repeats (chat decode, 9K-read prefill, 36K-read prefill, decode after
  the 36K read), the number of responses and the prompt lengths per cell, the A_pool medians (A and A2 together,
  6 values) and the S1 / S2 ratios with their fixed thresholds;
- from tf-summary.tsv: top-1 agreement in %, the KL8 values as given (not recomputed from probabilities), the
  A-vs-A2 floor, the "table effect" threshold (2 x floor + 0.001) and check, the read-path check and the rows below
  the floor;
- from resources.tsv: the serving-phase rows, copied.
Not covered: the row cache counts, the CPU check of the tables, the behaviour cells and the final choice of cell.

Cells: C = BF16 table + --ple-direct, A = IQ4_NL table + mmap, B = IQ4_NL table + --ple-direct,
A2 = A run again (same setting, later). Standard library only.
"""
import csv
import json
import statistics
import sys
from pathlib import Path

CELLS = ("C", "A", "B", "A2")


def med(values):
    values = [v for v in values if v is not None]
    return round(statistics.median(values), 3) if values else None


def main():
    if len(sys.argv) != 2:
        print(__doc__)
        sys.exit(64)
    data = Path(sys.argv[1])
    rows = [json.loads(line) for line in open(data / "speed.jsonl", encoding="utf-8")]

    def timing(cell, kind, key):
        return [(r.get("timings") or {}).get(key) for r in rows if r["arm"] == cell and r["kind"] == kind and r["status"] == 200]

    speed = {}
    for c in CELLS:
        speed[c] = {
            "chat_decode": med(timing(c, "chat", "predicted_per_second")),
            "read9k_prefill": med(timing(c, "p4k", "prompt_per_second")),
            "read36k_prefill": med(timing(c, "p16k", "prompt_per_second")),
            "read36k_decode": med(timing(c, "p16k", "predicted_per_second")),
            "prompt_tokens": sorted({n for k in ("chat", "p4k", "p16k") for n in timing(c, k, "prompt_n")}),
            "n": sum(1 for r in rows if r["arm"] == c and r["status"] == 200),
        }
    speed["A_pool"] = {
        "chat_decode": med(timing("A", "chat", "predicted_per_second") + timing("A2", "chat", "predicted_per_second")),
        "read36k_prefill": med(timing("A", "p16k", "prompt_per_second") + timing("A2", "p16k", "prompt_per_second")),
    }
    b_over_pool = (speed["B"]["chat_decode"] / speed["A_pool"]["chat_decode"],
                   speed["B"]["read36k_prefill"] / speed["A_pool"]["read36k_prefill"])
    c_over_b = (speed["C"]["chat_decode"] / speed["B"]["chat_decode"],
                speed["C"]["read36k_prefill"] / speed["B"]["read36k_prefill"])
    s1 = {"rule": "B/A_pool decode >= 0.97 and 36K read >= 0.85", "ratios": list(b_over_pool),
          "pass": b_over_pool[0] >= 0.97 and b_over_pool[1] >= 0.85}
    s2 = {"rule": "C/B decode >= 0.98 and 36K read >= 0.95", "ratios": list(c_over_b),
          "pass": c_over_b[0] >= 0.98 and c_over_b[1] >= 0.95}

    tf = {}
    with open(data / "tf-summary.tsv", encoding="utf-8") as fh:
        for r in csv.DictReader(fh, delimiter="\t"):
            n, agree, kl = int(r["positions"]), int(r["top1_agree"]), float(r["kl8_top8_mean"])
            tf[r["comparison"]] = {"positions": n, "top1_agree": agree, "top1_pct": round(100 * agree / n, 3), "kl8": kl}
    floor = tf["A_vs_A2"]["kl8"]
    threshold = 2 * floor + 0.001
    iq4_kl = (tf["C_vs_A"]["kl8"] + tf["C_vs_A2"]["kl8"]) / 2
    iq4_top1 = (tf["C_vs_A"]["top1_pct"] + tf["C_vs_A2"]["top1_pct"]) / 2
    effect = {
        "rule": "IQ4 mean KL8 > 2 x floor + 0.001 and IQ4 mean top-1 <= C self top-1 - 1 point",
        "iq4_mean_kl8": iq4_kl, "floor_kl8": floor, "threshold_kl8": threshold, "iq4_over_floor": iq4_kl / floor,
        "iq4_mean_top1_pct": round(iq4_top1, 3), "c_self_top1_pct": tf["C_vs_C"]["top1_pct"],
        "kl_condition": iq4_kl > threshold, "top1_condition": iq4_top1 <= tf["C_vs_C"]["top1_pct"] - 1.0,
    }
    effect["effect"] = effect["kl_condition"] and effect["top1_condition"]
    read_path = {"rule": "KL8(A vs B) <= 2 x floor + 0.001", "kl8": tf["A_vs_B"]["kl8"],
                 "neutral": tf["A_vs_B"]["kl8"] <= threshold}
    below_floor = [k for k, v in tf.items() if v["kl8"] < floor]

    resources = {}
    with open(data / "resources.tsv", encoding="utf-8") as fh:
        for r in csv.DictReader(fh, delimiter="\t"):
            cell = r.pop("cell")
            resources[cell] = {k: float(v) for k, v in r.items()}

    out = {"speed": speed, "S1_direct_not_slower": s1, "S2_bf16_same_speed": s2, "tf": tf,
           "table_effect": effect, "read_path": read_path, "tf_below_floor": below_floor, "resources_serve": resources}
    print(json.dumps(out, indent=1, sort_keys=True))


if __name__ == "__main__":
    main()
