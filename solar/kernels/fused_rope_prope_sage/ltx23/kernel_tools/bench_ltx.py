"""Attention kernels at LTX-2.3 transformer shapes (non-causal, Hq == Hkv, bf16): speed + accuracy.

Kernels: sdpa (torch), flash (flash_causal, bf16 sycl-tla), int8_sycl (sage_causal), int8_ocl
(sage_causal_ocl), int4_tla (sycl_tla_opt: SageAttention2 INT4 Q*K^T with Q+K smoothing).

Shapes (diffusers/LTX-2.3-Diffusers transformer: 48 layers, video 32x128, audio 32x64, text 1024 tok):
  video self-attention   S = (frames/8+1) * (W/32) * (H/32): 6,144 (768x512x121), 13,376 (1216x704x121),
                         32,640 (1920x1088x121)
  text cross-attention   Sq = 13,376 video tokens, Skv = 1,024 text tokens, D = 128
  audio->video cross     Sq = 13,376, Skv = 126 audio tokens (5 s), D = 64

Accuracy against fp32 attention on 4 heads, two synthetic input distributions:
  gauss   unit Gaussian Q/K/V (near-uniform attention; flatters quantisation)
  hard    lognormal per-channel gains (outlier channels), a shared K offset, logit std ~5 (peaky)
Synthetic data is only a proxy; real LTX activations are the deciding test.

    ./env.sh python kernel/bench_ltx.py --json logs/bench_ltx.json
"""
import argparse, json, os, statistics, sys, time
import torch
import torch.nn.functional as F

KDIR = os.path.dirname(os.path.abspath(__file__))
for d in ("build", "build_ocl", "build_flash", "build_tla"):
    sys.path.insert(0, f"{KDIR}/{d}")
import sage_causal, sage_causal_ocl, flash_causal, sycl_tla_opt  # noqa: E402,E401

KERNELS = {
    "sdpa": lambda q, k, v: F.scaled_dot_product_attention(q.transpose(1, 2), k.transpose(1, 2),
                                                          v.transpose(1, 2)).transpose(1, 2),
    "flash": lambda q, k, v: flash_causal.forward(q, k, v, False),
    "int8_sycl": lambda q, k, v: sage_causal.forward(q, k, v, False),
    "int8_ocl": lambda q, k, v: sage_causal_ocl.forward(q, k, v, False),
    "int4_tla": lambda q, k, v: sycl_tla_opt.forward(q, k, v),
}


def make(sq, skv, h, d, dist, seed=0):
    g = torch.Generator(device="xpu").manual_seed(seed)
    r = lambda *s: torch.randn(*s, device="xpu", generator=g)
    q, k, v = r(1, sq, h, d), r(1, skv, h, d), r(1, skv, h, d)
    if dist == "hard":
        gq = torch.exp(0.7 * r(1, 1, h, d)); gk = torch.exp(0.7 * r(1, 1, h, d))
        q, k = q * gq, k * gk + 1.5 * r(1, 1, h, d)          # outlier channels + K offset
        # scale Q so that centred logits have std ~5 (sharp attention)
        kc = k - k.mean(1, keepdim=True)
        std = torch.einsum("bshd,bthd->bhst", q[:, :512], kc[:, :512]).std() / d ** 0.5
        q = q * (5.0 / std)
    return [x.to(torch.bfloat16).contiguous() for x in (q, k, v)]


def accuracy(fn, q, k, v, heads=4):
    qs, ks, vs = (x[:, :, :heads].contiguous() for x in (q, k, v))
    out = fn(qs, ks, vs).float()
    ref = torch.cat([F.scaled_dot_product_attention(qs[:, :, i:i + 1].float().transpose(1, 2),
                                                    ks[:, :, i:i + 1].float().transpose(1, 2),
                                                    vs[:, :, i:i + 1].float().transpose(1, 2)).transpose(1, 2)
                     for i in range(heads)], 2)
    rel = ((out - ref).norm() / ref.norm()).item()
    cos = F.cosine_similarity(out.flatten(0, 1).transpose(0, 1).reshape(heads, -1),
                              ref.flatten(0, 1).transpose(0, 1).reshape(heads, -1), dim=1)
    row_cos = F.cosine_similarity(out, ref, dim=-1).min().item()
    return dict(rel_l2=rel, cos_min_head=cos.min().item(), cos_min_row=row_cos)


def timing(fns, q, k, v, rounds, iters, warm_s):
    for f in fns.values():
        t = time.perf_counter()
        while time.perf_counter() - t < warm_s:
            f(q, k, v); torch.xpu.synchronize()
    per = {n: [] for n in fns}
    names = list(fns)
    for r in range(rounds):
        for n in names[r % len(names):] + names[:r % len(names)]:
            ts = []
            for _ in range(iters):
                t = time.perf_counter(); fns[n](q, k, v); torch.xpu.synchronize()
                ts.append((time.perf_counter() - t) * 1e3)
            per[n].append(statistics.median(ts))
    return {n: statistics.median(v) for n, v in per.items()}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--rounds", type=int, default=5)
    ap.add_argument("--warm-s", type=float, default=2.0)
    ap.add_argument("--json")
    a = ap.parse_args()
    torch.xpu.set_per_process_memory_fraction(0.92)
    cases = [("video_self_6k", 6144, 6144, 32, 128), ("video_self_13k", 13376, 13376, 32, 128),
             ("video_self_33k", 32640, 32640, 32, 128), ("text_cross", 13376, 1024, 32, 128),
             ("audio_video_cross", 13376, 126, 32, 64)]
    rows = []
    for name, sq, skv, h, d in cases:
        fns = dict(KERNELS)
        if d == 64:
            fns.pop("flash")          # flash_causal is built for D=128 tiling only in this harness
        q, k, v = make(sq, skv, h, d, "gauss")
        try:
            ms = timing(fns, q, k, v, a.rounds, 10 if sq * skv <= 13376 ** 2 else 3, a.warm_s)
        except RuntimeError as e:
            print(name, "timing failed:", str(e)[:200]); ms = {}
        flops = 4 * h * d * sq * skv
        row = dict(case=name, sq=sq, skv=skv, heads=h, head_dim=d, ms=ms,
                   tflops={n: flops / t / 1e9 for n, t in ms.items()}, acc={})
        for dist in ("gauss", "hard"):
            q, k, v = make(sq, skv, h, d, dist, seed=1)
            row["acc"][dist] = {}
            for n, f in fns.items():
                try:
                    row["acc"][dist][n] = accuracy(f, q, k, v)
                except RuntimeError as e:
                    row["acc"][dist][n] = dict(error=str(e)[:200])
        rows.append(row)
        b = ms.get("sdpa", float("nan"))
        print(f"\n## {name}  Sq={sq} Skv={skv} H={h} D={d}")
        print(f"{'kernel':10s} {'ms':>9s} {'TFLOPS':>7s} {'vs sdpa':>8s} | gauss relL2 / min-row-cos | hard relL2 / min-row-cos")
        for n in fns:
            g, hd = row["acc"]["gauss"][n], row["acc"]["hard"][n]
            fmt = lambda x: f"{x['rel_l2']:.2e} / {x['cos_min_row']:.4f}" if "rel_l2" in x else x["error"][:30]
            t = ms.get(n, float("nan"))
            print(f"{n:10s} {t:9.2f} {flops / t / 1e9:7.1f} {b / t:7.2f}x | {fmt(g):>25s} | {fmt(hd):>25s}", flush=True)
        del q, k, v; torch.xpu.empty_cache()
    if a.json:
        json.dump({"device": torch.xpu.get_device_name(0), "rows": rows}, open(a.json, "w"), indent=1)


if __name__ == "__main__":
    main()
