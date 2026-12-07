"""Tune sage_attention.cl build options for LTX-2.3 attention shapes (interleaved, one process per variant).

Each variant is a set of OpenCL build macros (passed through SAGE_OCL_OPTIONS to sage_causal_ocl). A
worker process builds it and times sage_causal_ocl.forward (full call incl. quantisation, non-causal)
on:
  real6k     captured LTX-2.3 video self-attention, 6,144 tokens (several blocks/steps, B=1), median
  real6k_b2  two captures stacked to B=2 (the CFG cond/uncond pass)
  self13k    synthetic 13,376-token self-attention (1216x704x121)
  self33k    synthetic 32,640-token self-attention (1920x1088x121)
  cross13k   text cross-attention, 13,376 x 1,024 keys
Variants are run round-robin with rotating order; the result per (variant, shape) is the median over
rounds. Optionally (--acc) it scores each variant against exact fp32 on the captures.

    ./env.sh python ltx/tune_ocl_ltx.py --variants base="" k8p1="-DSAGE_K8_PREFETCH=1" ...
"""
import argparse, glob, json, os, statistics as st, subprocess, sys, time

CAP = "/home/gta/omni_bench/act_capture_ltx/cat_768x512"
REAL = ["step15_block24", "step15_block47", "step29_block40", "step07_block08"]


def worker(opts, shapes, iters, warm_s, acc):
    os.environ["SAGE_OCL_OPTIONS"] = opts
    import torch
    import torch.nn.functional as F
    sys.path.insert(0, "/home/gta/omni_bench/kernel/build_ocl")
    import sage_causal_ocl as K
    torch.xpu.set_per_process_memory_fraction(0.9)
    caps = {n: torch.load(f"{CAP}/{n}.pt") for n in REAL}
    to = lambda d: [d[x][None].to("xpu").contiguous() for x in ("q", "k", "v")]
    g = torch.Generator(device="xpu").manual_seed(0)
    rnd = lambda sq, skv: [torch.randn(1, s, 32, 128, device="xpu", dtype=torch.bfloat16, generator=g)
                           for s in (sq, skv, skv)]
    inputs = {}
    if "real6k" in shapes:
        inputs["real6k"] = [to(c) for c in caps.values()]
    if "real6k_b2" in shapes:
        a, b = to(caps[REAL[0]]), to(caps[REAL[1]])
        inputs["real6k_b2"] = [[torch.cat([x, y]).contiguous() for x, y in zip(a, b)]]
    if "self13k" in shapes:
        inputs["self13k"] = [rnd(13376, 13376)]
    if "self33k" in shapes:
        inputs["self33k"] = [rnd(32640, 32640)]
    if "cross13k" in shapes:
        inputs["cross13k"] = [rnd(13376, 1024)]
    out = {}
    for name, sets in inputs.items():
        fn = lambda s: K.forward(*s, False)
        t = time.time()
        while time.time() - t < warm_s:
            for s in sets:
                fn(s)
            torch.xpu.synchronize()
        e0, e1 = torch.xpu.Event(enable_timing=True), torch.xpu.Event(enable_timing=True)
        per = []
        n = iters if name not in ("self33k",) else max(2, iters // 4)
        for s in sets:
            ts = []
            for _ in range(n):
                e0.record(); fn(s); e1.record(); torch.xpu.synchronize()
                ts.append(e0.elapsed_time(e1))
            per.append(st.median(ts))
        out[name] = st.median(per) if name == "real6k" else per[0]
    if acc:
        errs = []
        for c in caps.values():
            q, k, v = to(c)
            ref = torch.cat([F.scaled_dot_product_attention(q[:, :, h:h + 4].float().transpose(1, 2),
                                                            k[:, :, h:h + 4].float().transpose(1, 2),
                                                            v[:, :, h:h + 4].float().transpose(1, 2)).transpose(1, 2)
                             for h in range(0, 32, 4)], 2)
            o = K.forward(q, k, v, False).float()
            errs.append(((o - ref).norm() / ref.norm()).item())
        out["acc_relL2"] = max(errs)
    print("RESULT " + json.dumps(out), flush=True)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--variants", nargs="+", default=[], help='NAME="-DOPT=.. ..."')
    ap.add_argument("--shapes", nargs="+", default=["real6k", "real6k_b2", "self13k", "self33k", "cross13k"])
    ap.add_argument("--rounds", type=int, default=3)
    ap.add_argument("--iters", type=int, default=12)
    ap.add_argument("--warm-s", type=float, default=2.0)
    ap.add_argument("--acc", action="store_true")
    ap.add_argument("--json")
    ap.add_argument("--worker", help=argparse.SUPPRESS)
    a = ap.parse_args()
    if a.worker is not None:
        worker(a.worker, a.shapes, a.iters, a.warm_s, a.acc)
        return
    variants = [v.split("=", 1) for v in a.variants]
    res = {n: {s: [] for s in a.shapes} for n, _ in variants}
    accs = {}
    for r in range(a.rounds):
        order = variants[r % len(variants):] + variants[:r % len(variants)]
        for n, opts in order:
            cmd = [sys.executable, __file__, f"--worker={opts}", "--shapes", *a.shapes, "--iters", str(a.iters),
                   "--warm-s", str(a.warm_s)] + (["--acc"] if a.acc and r == 0 else [])
            p = subprocess.run(cmd, capture_output=True, text=True)
            line = [l for l in p.stdout.splitlines() if l.startswith("RESULT ")]
            if not line:
                print(f"variant {n} failed:\n{p.stderr[-1500:]}", flush=True)
                for s in a.shapes:
                    res[n][s].append(float("nan"))
                continue
            d = json.loads(line[0][7:])
            if "acc_relL2" in d:
                accs[n] = d.pop("acc_relL2")
            for s in a.shapes:
                res[n][s].append(d[s])
        print(f"round {r + 1}/{a.rounds} done", flush=True)
    base = variants[0][0]
    med = {n: {s: st.median(v) for s, v in res[n].items()} for n in res}
    print("\nms (median over rounds); ratio = base / variant (>1 is faster)")
    print(f"{'variant':16s} " + " ".join(f"{s:>16s}" for s in a.shapes) + ("  acc relL2" if accs else ""))
    for n, opts in variants:
        cells = " ".join(f"{med[n][s]:8.3f} {med[base][s] / med[n][s]:6.3f}x" for s in a.shapes)
        print(f"{n:16s} {cells}" + (f"  {accs.get(n, float('nan')):.5f}" if accs else "") + f"   [{opts}]")
    if a.json:
        json.dump(dict(variants=dict(variants), rounds=res, median=med, acc=accs), open(a.json, "w"), indent=1)


if __name__ == "__main__":
    main()
