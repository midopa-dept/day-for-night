#!/usr/bin/env python3
"""Expert popularity from llama-imatrix GGUF output (stdlib only).

llama-imatrix (GGUF output) stores, for every MUL_MAT_ID weight, a tensor
``<weight>.counts`` with one value per expert: how many token rows were routed
to that expert. This script reads those vectors per layer and answers the
placement questions of a static expert tier:

* hit(f): if a slot table holds the top ``f`` share of experts of each layer,
  ranked on one text set (``--dev``), what share of the routed selections of
  another set (``--conf``) land in the table? (self-hit uses the same set)
* a per-layer Zipf exponent fitted to the dev counts (rank-frequency, least
  squares on log-log over the top half), for the cost model's h(f) curve.

Usage:
  expert_counts.py dump  imatrix.gguf  > counts.json
  expert_counts.py cross dev.json conf.json [--f 0.1,0.2,0.3,0.5]  > cross.md
"""
import json
import math
import struct
import sys

GGUF_T = {0: 1, 1: 1, 2: 2, 3: 2, 4: 4, 5: 4, 6: 4, 7: 1, 10: 8, 11: 8, 12: 8}
TYPE_SIZE = {0: 4, 1: 2}  # F32, F16 (counts are F32)


def _str(f):
    (n,) = struct.unpack("<Q", f.read(8))
    return f.read(n).decode("utf-8", "replace")


def _val(f, t):
    if t == 8:
        return _str(f)
    if t == 9:
        (et, n) = struct.unpack("<IQ", f.read(12))
        return [_val(f, et) for _ in range(n)]
    fmt = {0: "B", 1: "b", 2: "H", 3: "h", 4: "I", 5: "i", 6: "f", 7: "?", 10: "Q", 11: "q", 12: "d"}[t]
    return struct.unpack("<" + fmt, f.read(GGUF_T[t]))[0]


def read_counts(path):
    with open(path, "rb") as f:
        if f.read(4) != b"GGUF":
            raise SystemExit("not a GGUF file")
        (ver, nt, nkv) = struct.unpack("<IQQ", f.read(20))
        kv = {}
        for _ in range(nkv):
            k = _str(f)
            (t,) = struct.unpack("<I", f.read(4))
            kv[k] = _val(f, t)
        tensors = []
        for _ in range(nt):
            name = _str(f)
            (nd,) = struct.unpack("<I", f.read(4))
            dims = struct.unpack("<%dQ" % nd, f.read(8 * nd))
            (tt, off) = struct.unpack("<IQ", f.read(12))
            tensors.append((name, dims, tt, off))
        align = kv.get("general.alignment", 32)
        base = (f.tell() + align - 1) // align * align
        out = {}
        for name, dims, tt, off in tensors:
            if not name.endswith(".counts"):
                continue
            n = 1
            for d in dims:
                n *= d
            if tt != 0:
                raise SystemExit(f"{name}: type {tt}, expected F32")
            f.seek(base + off)
            out[name[: -len(".counts")]] = list(struct.unpack("<%df" % n, f.read(4 * n)))
    meta = {k: v for k, v in kv.items() if isinstance(v, (int, float, str)) and not k.startswith("tokenizer")}
    return meta, out


def layers_of(counts, pick="ffn_up_exps"):
    """{layer: counts vector} from one expert weight kind (gate/up/down see the same routing)."""
    res = {}
    for name, v in counts.items():
        if pick in name and name.startswith("blk."):
            res[int(name.split(".")[1])] = v
    return dict(sorted(res.items()))


def zipf_s(v):
    xs = sorted(v, reverse=True)
    xs = [x for x in xs[: max(4, len(xs) // 2)] if x > 0]
    if len(xs) < 4:
        return float("nan")
    lx = [math.log(i + 1) for i in range(len(xs))]
    ly = [math.log(x) for x in xs]
    mx, my = sum(lx) / len(lx), sum(ly) / len(ly)
    num = sum((a - mx) * (b - my) for a, b in zip(lx, ly))
    den = sum((a - mx) ** 2 for a in lx)
    return -num / den


def hit(rank_src, eval_src, f):
    n = len(rank_src)
    m = max(1, round(f * n))
    top = sorted(range(n), key=lambda i: -rank_src[i])[:m]
    tot = sum(eval_src)
    return sum(eval_src[i] for i in top) / tot if tot else float("nan")


def cmd_dump(path):
    meta, counts = read_counts(path)
    L = layers_of(counts)
    json.dump({"meta": meta, "layers": {str(k): v for k, v in L.items()}}, sys.stdout)


def cmd_cross(dev_p, conf_p, fs):
    dev = {int(k): v for k, v in json.load(open(dev_p))["layers"].items()}
    conf = {int(k): v for k, v in json.load(open(conf_p))["layers"].items()}
    layers = sorted(set(dev) & set(conf))
    print("| f | self-hit(dev) | cross-hit(dev->conf) | self-hit(conf) | cross-hit(conf->dev) | min layer cross |")
    print("|---:|---:|---:|---:|---:|---:|")
    summary = {}
    for f in fs:
        sd = [hit(dev[l], dev[l], f) for l in layers]
        x1 = [hit(dev[l], conf[l], f) for l in layers]
        sc = [hit(conf[l], conf[l], f) for l in layers]
        x2 = [hit(conf[l], dev[l], f) for l in layers]
        avg = lambda a: sum(a) / len(a)
        summary[f] = avg(x1)
        print(f"| {f:.2f} | {avg(sd):.3f} | {avg(x1):.3f} | {avg(sc):.3f} | {avg(x2):.3f} | {min(x1):.3f} |")
    print()
    print("| layer | tokens(dev) | zipf s(dev) | zipf s(conf) | cross-hit f=0.30 | never used(dev) |")
    print("|---:|---:|---:|---:|---:|---:|")
    for l in layers:
        print(f"| {l} | {sum(dev[l]):.0f} | {zipf_s(dev[l]):.3f} | {zipf_s(conf[l]):.3f} | {hit(dev[l], conf[l], 0.30):.3f} | {sum(1 for x in dev[l] if x == 0)} |")
    sd_all = [zipf_s(dev[l]) for l in layers]
    print()
    print(f"mean zipf s(dev) = {sum(sd_all)/len(sd_all):.3f}; cross-hit at f=0.30 = {summary.get(0.3, float('nan')):.3f}")


def main():
    a = sys.argv[1:]
    if a[:1] == ["dump"] and len(a) == 2:
        cmd_dump(a[1])
    elif a[:1] == ["cross"] and len(a) >= 3:
        fs = [0.1, 0.2, 0.3, 0.5, 0.7]
        if "--f" in a:
            fs = [float(x) for x in a[a.index("--f") + 1].split(",")]
        cmd_cross(a[1], a[2], fs)
    else:
        print(__doc__)
        sys.exit(64)


if __name__ == "__main__":
    main()
