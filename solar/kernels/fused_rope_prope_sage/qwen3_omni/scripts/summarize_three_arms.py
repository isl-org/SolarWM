"""Summarise a three-arm run (baseline vs SYCL Sage vs OpenCL Sage) for Qwen3-Omni or Qwen3-VL.

    python3 scripts/summarize_three_arms.py omni logs/ruler_ocl_e2e.jsonl [more.jsonl ...]
    python3 scripts/summarize_three_arms.py vl   logs/ruler_vl_ocl_rvl64k.jsonl ...
    python3 scripts/summarize_three_arms.py ramp logs/vl_ramp_ocl.jsonl

Per length, over prompts that ran in all three arms: RULER score per task and arm, paired score
differences with a 95% CI (1.96 * stdev / sqrt(n)), median timings and median per-prompt speedups
(baseline / arm, and SYCL / OpenCL), peak VRAM.
"""
import collections, json, math, statistics as st, sys

ARMS = {"omni": ("sdpa", "sage", "sage_ocl"), "vl": ("flash", "sage", "sage_ocl"), "ramp": ("flash", "sage", "sage_ocl")}
LABEL = {"sdpa": "SDPA", "flash": "flash", "sage": "Sage SYCL", "sage_ocl": "Sage OpenCL"}


def paired(d):
    m = 100 * st.mean(d)
    ci = 100 * 1.96 * st.stdev(d) / math.sqrt(len(d)) if len(d) > 1 else float("nan")
    return f"{m:+.1f} ± {ci:.1f}"


def ramp(rows):
    base, sy, oc = ARMS["ramp"]
    print("| context | arm | TTFT s | prefill attention s | peak VRAM alloc / reserved GiB | decode ms/token | needle |")
    print("|---|---|---|---|---|---|---|")
    for L in sorted({r["length"] for r in rows}):
        by = {r["arm"]: r for r in rows if r["length"] == L and "error" not in r}
        for a in (base, sy, oc):
            if a in by:
                r = by[a]
                print(f"| {L // 1024}K | {LABEL[a]} | {r['ttft_s']:.1f} | {r['attn_s']:.1f} | "
                      f"{r['peak_prefill_gib']:.1f} / {r['peak_reserved_gib']:.1f} | {r['tpot_ms']:.0f} | "
                      f"{'found' if r['correct'] else 'missed'} |")
    print("\n| context | attention speedup SYCL / OpenCL vs flash | OpenCL vs SYCL | TTFT speedup SYCL / OpenCL | OpenCL vs SYCL |")
    print("|---|---|---|---|---|")
    for L in sorted({r["length"] for r in rows}):
        by = {r["arm"]: r for r in rows if r["length"] == L and "error" not in r}
        if all(a in by for a in (base, sy, oc)):
            f = lambda k, a, b: by[a][k] / by[b][k]
            print(f"| {L // 1024}K | {f('attn_s', base, sy):.3f}x / {f('attn_s', base, oc):.3f}x | {f('attn_s', sy, oc):.3f}x "
                  f"| {f('ttft_s', base, sy):.3f}x / {f('ttft_s', base, oc):.3f}x | {f('ttft_s', sy, oc):.3f}x |")


def ruler(kind, rows):
    base, sy, oc = ARMS[kind]
    attn = ("attn_ms", 1e-3) if kind == "omni" else ("attn_s", 1.0)
    for L in sorted({r["length"] for r in rows}):
        by = collections.defaultdict(dict)
        for r in rows:
            if r["length"] == L:
                by[(r["task"], r["index"])][r["arm"]] = r
        keys = sorted(k for k in by if all(a in by[k] for a in (base, sy, oc)))
        if not keys:
            continue
        toks = [by[k][base]["tokens"] for k in keys]
        print(f"\n## L={L} ({len(keys)} prompts in all three arms, {min(toks)}–{max(toks)} tokens)\n")
        print(f"| task | n | {LABEL[base]} | {LABEL[sy]} | {LABEL[oc]} | SYCL − base | OpenCL − base | OpenCL − SYCL |")
        print("|---|---|---|---|---|---|---|---|")
        groups = [(t, [k for k in keys if k[0] == t]) for t in sorted({k[0] for k in keys})] + [("**all**", keys)]
        for t, ks in groups:
            s = {a: [by[k][a]["score"] for k in ks] for a in (base, sy, oc)}
            d = lambda a, b: paired([x - y for x, y in zip(s[a], s[b])])
            print(f"| {t} | {len(ks)} | {100 * st.mean(s[base]):.1f} | {100 * st.mean(s[sy]):.1f} | "
                  f"{100 * st.mean(s[oc]):.1f} | {d(sy, base)} | {d(oc, base)} | {d(oc, sy)} |")
        print(f"\n| metric | {LABEL[base]} | {LABEL[sy]} | {LABEL[oc]} | speedup SYCL | speedup OpenCL | OpenCL vs SYCL |")
        print("|---|---|---|---|---|---|---|")
        for name, f, scale in (("TTFT s", "ttft_s", 1.0), ("prefill attention s", attn[0], attn[1]), ("E2E s", "e2e_s", 1.0)):
            v = {a: [by[k][a][f] * scale for k in keys] for a in (base, sy, oc)}
            sp = lambda a, b: st.median(x / y for x, y in zip(v[a], v[b]))
            print(f"| {name} | {st.median(v[base]):.2f} | {st.median(v[sy]):.2f} | {st.median(v[oc]):.2f} | "
                  f"{sp(base, sy):.3f}x | {sp(base, oc):.3f}x | {sp(sy, oc):.3f}x |")
        pk = {a: max(by[k][a]["peak_prefill_gib"] for k in keys) for a in (base, sy, oc)}
        print(f"| peak prefill VRAM GiB | {pk[base]:.2f} | {pk[sy]:.2f} | {pk[oc]:.2f} | | | |")
        same = sum(by[k][sy]["pred"] == by[k][oc]["pred"] for k in keys)
        print(f"\nIdentical generated answers SYCL vs OpenCL: {same}/{len(keys)}")


def main():
    kind, files = sys.argv[1], sys.argv[2:]
    rows = [json.loads(l) for f in files for l in open(f) if l.strip()]
    ramp(rows) if kind == "ramp" else ruler(kind, rows)


if __name__ == "__main__":
    main()
