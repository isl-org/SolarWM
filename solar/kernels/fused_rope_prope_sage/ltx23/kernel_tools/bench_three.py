"""Standalone attention timing: baseline vs SYCL Sage (sage_causal) vs OpenCL Sage (sage_causal_ocl).

Shapes (bf16, D=128, causal, full call including quantisation, inputs laid out as HF hands them over):
  omni  Qwen3-Omni thinker prefill, Hq=32 / Hkv=4, Sq = Skv = S;  baseline torch SDPA (enable_gqa)
  vl    Qwen3-VL chunked prefill, Hq=32 / Hkv=8, one 4,096-token chunk against Skv keys
        (the last chunk of an Skv-token prompt); baseline flash_causal (bf16 sycl-tla)
Variants are interleaved per round (rotating order) after a long warm-up, because the B70 clock
needs >= 100 short calls to settle. Reports the median over rounds of per-round medians and the
extra peak VRAM per call.

    ./env.sh python kernel/bench_three.py --json logs/bench_three.json
"""
import argparse, json, os, statistics, sys, time
import torch
import torch.nn.functional as F

KDIR = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.environ.get("SAGE_BUILD_DIR", f"{KDIR}/build"))
sys.path.insert(0, os.environ.get("OCL_BUILD_DIR", f"{KDIR}/build_ocl"))
sys.path.insert(0, os.environ.get("FLASH_BUILD_DIR", f"{KDIR}/build_flash"))
import sage_causal, sage_causal_ocl, flash_causal  # noqa: E402,E401

D = 128


def median_ms(fn, iters):
    ts = []
    for _ in range(iters):
        t = time.perf_counter()
        fn()
        torch.xpu.synchronize()
        ts.append((time.perf_counter() - t) * 1e3)
    return statistics.median(ts)


def peak_extra_mib(fn):
    torch.xpu.synchronize(); torch.xpu.empty_cache()
    base = torch.xpu.memory_allocated(); torch.xpu.reset_peak_memory_stats()
    out = fn(); torch.xpu.synchronize()
    extra = torch.xpu.max_memory_allocated() - base
    del out
    return extra / 2**20


def run_case(name, sq, skv, hq, hkv, rounds, iters, warm_s):
    g = torch.Generator(device="xpu").manual_seed(0)
    q = torch.randn(1, sq, hq, D, device="xpu", dtype=torch.bfloat16, generator=g)
    k = torch.randn(1, skv, hkv, D, device="xpu", dtype=torch.bfloat16, generator=g)
    v = torch.randn(1, skv, hkv, D, device="xpu", dtype=torch.bfloat16, generator=g)
    if name == "omni":
        qh, kh, vh = q.transpose(1, 2), k.transpose(1, 2), v.transpose(1, 2)
        base = ("sdpa", lambda: F.scaled_dot_product_attention(qh, kh, vh, is_causal=True, enable_gqa=True))
    else:
        base = ("flash", lambda: flash_causal.forward(q, k, v, True))
    variants = [base, ("sage_sycl", lambda: sage_causal.forward(q, k, v, True)),
                ("sage_ocl", lambda: sage_causal_ocl.forward(q, k, v, True))]
    for _, f in variants:               # warm-up: JIT/first launch, then clock settle
        t = time.perf_counter()
        while time.perf_counter() - t < warm_s:
            f(); torch.xpu.synchronize()
    per = {n: [] for n, _ in variants}
    for r in range(rounds):
        for n, f in variants[r % 3:] + variants[:r % 3]:
            per[n].append(median_ms(f, iters))
    flops = 4 * hq * D * sq * (skv - sq + (sq + 1) / 2)     # causal, bottom-right aligned
    row = dict(shape=name, sq=sq, skv=skv, hq=hq, hkv=hkv, causal_flops=flops)
    for n, f in variants:
        ms = statistics.median(per[n])
        row[n] = dict(ms=ms, rounds_ms=per[n], tflops=flops / ms / 1e9, extra_mib=peak_extra_mib(f))
    b = row[base[0]]["ms"]
    print(f"{name:4s} Sq={sq:<6d} Skv={skv:<7d} | {base[0]:5s} {b:9.2f} ms | sycl {row['sage_sycl']['ms']:9.2f} ms "
          f"({b / row['sage_sycl']['ms']:.3f}x) | ocl {row['sage_ocl']['ms']:9.2f} ms ({b / row['sage_ocl']['ms']:.3f}x) "
          f"| ocl vs sycl {row['sage_sycl']['ms'] / row['sage_ocl']['ms']:.3f}x | "
          f"MiB {row[base[0]]['extra_mib']:.0f}/{row['sage_sycl']['extra_mib']:.0f}/{row['sage_ocl']['extra_mib']:.0f}",
          flush=True)
    del q, k, v
    torch.xpu.empty_cache()
    return row


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--omni-lens", type=int, nargs="*", default=[2048, 8192, 16384, 32768, 63488])
    ap.add_argument("--vl-kv", type=int, nargs="*", default=[16384, 65536, 131072, 262144])
    ap.add_argument("--rounds", type=int, default=5)
    ap.add_argument("--warm-s", type=float, default=3.0)
    ap.add_argument("--json")
    a = ap.parse_args()
    torch.xpu.set_per_process_memory_fraction(0.92)
    print(sage_causal_ocl.info())
    rows = []
    for S in a.omni_lens:
        rows.append(run_case("omni", S, S, 32, 4, a.rounds, 20 if S <= 16384 else 5, a.warm_s))
    for skv in a.vl_kv:
        rows.append(run_case("vl", 4096, skv, 32, 8, a.rounds, 10 if skv <= 65536 else 4, a.warm_s))
    if a.json:
        json.dump({"device": torch.xpu.get_device_name(0), "torch": torch.__version__,
                   "ocl": sage_causal_ocl.info(), "rows": rows}, open(a.json, "w"), indent=1)


if __name__ == "__main__":
    main()
