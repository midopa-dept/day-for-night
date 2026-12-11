#!/usr/bin/env python3
"""Parse llama-bench markdown output (-o md) into JSON rows (stdlib only).

Each table row becomes a dict keyed by the header names, with the "t/s" cell
split into ``ts`` (mean) and ``sd``. The ``build:`` line is kept as ``build``.

Usage:
  bench_md.py bench.md [more.md ...]          # JSON list on stdout
  bench_md.py --table bench.md [...]          # compact markdown table
"""
import json
import re
import sys


def parse(path):
    rows, header, build = [], None, None
    for line in open(path, encoding="utf-8", errors="replace"):
        line = line.rstrip("\n")
        m = re.match(r"^build:\s*(.+)$", line.strip())
        if m:
            build = m.group(1)
            continue
        if not line.startswith("|"):
            continue
        cells = [c.strip() for c in line.strip().strip("|").split("|")]
        if header is None:
            header = cells
            continue
        if all(set(c) <= set("-: ") for c in cells):
            continue
        if cells == header:
            continue
        r = dict(zip(header, cells))
        ts = r.get("t/s", "")
        m = re.match(r"^([\d.]+)\s*±\s*([\d.]+)$", ts)
        if m:
            r["ts"], r["sd"] = float(m.group(1)), float(m.group(2))
        rows.append(r)
    for r in rows:
        r["build"] = build
        r["file"] = path
    return rows


def main():
    a = sys.argv[1:]
    table = False
    if a[:1] == ["--table"]:
        table, a = True, a[1:]
    if not a:
        print(__doc__)
        sys.exit(64)
    rows = [r for p in a for r in parse(p)]
    if not table:
        json.dump(rows, sys.stdout, ensure_ascii=False, indent=1)
        return
    skip = {"model", "size", "params", "backend", "dev", "t/s", "ts", "sd", "file"}
    keys = [k for k in rows[0] if k not in skip] if rows else []
    print("| " + " | ".join(keys + ["t/s", "sd"]) + " |")
    print("|" + "---|" * (len(keys) + 2))
    for r in rows:
        print("| " + " | ".join(str(r.get(k, "")) for k in keys) + f" | {r.get('ts', '')} | {r.get('sd', '')} |")


if __name__ == "__main__":
    main()
