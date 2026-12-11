#!/usr/bin/env python3
"""Decode speed from a running llama-server via /completion timings (stdlib only).

Sends the same prompt N times with greedy sampling and ignore_eos, and prints
predicted_per_second (decode tok/s) and prompt_per_second for each run plus the
median. Use it for settings llama-bench cannot express (e.g. --override-kv,
--moe-cache-mib, --spec-type).

With --chat the prompt file is sent as one user message through the server's
/apply-template, so the model's own chat template (reasoning on by default) is
used. Each run also prints the draft acceptance reported by the server and a
short hash of the generated text: with greedy sampling, speculative decoding
must give the same hash as the run without it (same quantized model).

Usage: tg_probe.py http://HOST:PORT [--n 256] [--reps 5] [--prompt-file FILE]
                   [--chat] [--json OUT.json] [--tag NAME]
"""
import argparse
import hashlib
import json
import statistics
import urllib.request

DEFAULT_PROMPT = (
    "Write a detailed, step-by-step explanation of how a hash map handles collisions, "
    "with a short Python example and a discussion of load factor and resizing.\n\n"
)


def post(url, body, timeout=900):
    req = urllib.request.Request(url, data=json.dumps(body).encode(),
                                 headers={"Content-Type": "application/json"})
    with urllib.request.urlopen(req, timeout=timeout) as r:
        return json.load(r)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("url")
    ap.add_argument("--n", type=int, default=256)
    ap.add_argument("--reps", type=int, default=5)
    ap.add_argument("--prompt-file")
    ap.add_argument("--chat", action="store_true")
    ap.add_argument("--json")
    ap.add_argument("--tag", default="")
    a = ap.parse_args()
    base = a.url.rstrip("/")
    text = open(a.prompt_file, encoding="utf-8").read() if a.prompt_file else DEFAULT_PROMPT
    prompt = text
    if a.chat:
        prompt = post(base + "/apply-template", {"messages": [{"role": "user", "content": text}]})["prompt"]
    runs = []
    for i in range(a.reps + 1):  # first run warms up
        body = {"prompt": prompt, "n_predict": a.n, "temperature": 0, "top_k": 1, "ignore_eos": True,
                "cache_prompt": False, "stream": False}
        out = post(base + "/completion", body)
        t = out["timings"]
        h = hashlib.sha256(out.get("content", "").encode()).hexdigest()[:12]
        dn, da = t.get("draft_n", 0), t.get("draft_n_accepted", 0)
        acc = f" draft {da}/{dn}" if dn else ""
        print(f"run {i}: predicted_n={t['predicted_n']} tg={t['predicted_per_second']:.2f} "
              f"prompt_n={t['prompt_n']} pp={t['prompt_per_second']:.1f}{acc} out={h}"
              + (" (warm-up)" if i == 0 else ""), flush=True)
        runs.append({"tg": t["predicted_per_second"], "pp": t["prompt_per_second"], "prompt_n": t["prompt_n"],
                     "predicted_n": t["predicted_n"], "draft_n": dn, "draft_n_accepted": da, "out": h})
    m = runs[1:]
    tg = [r["tg"] for r in m]
    pp = [r["pp"] for r in m]
    outs = sorted({r["out"] for r in runs})
    print(f"median tg {statistics.median(tg):.2f} tok/s (min {min(tg):.2f}, max {max(tg):.2f}); "
          f"median pp {statistics.median(pp):.1f}; outputs {','.join(outs)}")
    if a.json:
        with open(a.json, "w", encoding="utf-8") as f:
            json.dump({"tag": a.tag, "n": a.n, "chat": a.chat, "prompt_file": a.prompt_file, "runs": runs,
                       "median_tg": statistics.median(tg), "median_pp": statistics.median(pp)}, f, indent=1)


if __name__ == "__main__":
    main()
