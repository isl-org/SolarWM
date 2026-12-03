"""Can INT4 Q*K^T be made accurate on LTX-2.3? Emulate schemes on captured video self-attention inputs.

Every scheme centres K by its sampled mean (as all our kernels do); P is rounded to bf16 before P*V. Schemes:
  int8            current INT8 kernel recipe (per-token scales)                     <- accuracy target
  int4            per-token INT4, K smoothing only
  int4_qs         + Q smoothing: Q minus its 256-row block mean, exact fp32 correction qmean.K'
                  (the SageAttention2 recipe in sycl_tla_opt.sycl)
  int4_had        Hadamard rotation of Q and K (exact for Q*K^T), per-token INT4
  int4_had_qs     Hadamard + Q smoothing
  int4_gG         per-(token, G-channel group) scales: score = sum_g sq_g sk_g (q4_g . k4_g); G = 64 or 32
  int4_had_qs_gG  Hadamard + Q smoothing + group scales
Metrics vs exact fp32 attention on 1,024 sampled rows per head (all 6,144 keys): relative L2 and the worst
per-head cosine. The real sycl_tla_opt kernel measured rel-L2 0.083 mean / worst head cos 0.927 on the same
captures; int4_qs should reproduce that.

    ./env.sh python ltx/emulate_ltx_int4.py act_capture_ltx/cat_768x512 --json logs/emulate_ltx_int4.json
"""
import argparse, glob, json, re, statistics as st, sys
import torch
import torch.nn.functional as F

sys.path.insert(0, "/home/gta/omni_bench/vl8b")
from qk_quant_lib import k_mean_sampled, hadamard  # noqa: E402

ap = argparse.ArgumentParser()
ap.add_argument("dir")
ap.add_argument("--rows", type=int, default=1024)
ap.add_argument("--json")
a = ap.parse_args()
D = 128


def quant(x, levels, group=None):
    """Symmetric quantisation per row (last dim), or per (row, group of `group` channels)."""
    if group:
        xs = x.unflatten(-1, (x.shape[-1] // group, group))
        s = xs.abs().amax(-1, keepdim=True).clamp_min(1e-12) / levels
        return (torch.round(xs / s) * s).flatten(-2)
    s = x.abs().amax(-1, keepdim=True).clamp_min(1e-12) / levels
    return torch.round(x / s) * s


def attend(scores, v):
    p = torch.exp(scores - scores.amax(-1, keepdim=True)).to(torch.bfloat16).float()
    return (p @ v) / p.sum(-1, keepdim=True)


SCHEMES = {  # name: (bits, hadamard, q_smooth, group)
    "int8": (8, False, False, None), "int4": (4, False, False, None), "int4_qs": (4, False, True, None),
    "int4_had": (4, True, False, None), "int4_had_qs": (4, True, True, None),
    "int4_g64": (4, False, False, 64), "int4_g32": (4, False, False, 32),
    "int4_qs_g32": (4, False, True, 32), "int4_had_qs_g64": (4, True, True, 64), "int4_had_qs_g32": (4, True, True, 32),
}


def run(path):
    d = torch.load(path)
    q, k, v = (d[x].to("xpu").float().transpose(0, 1) for x in ("q", "k", "v"))   # [H, S, D]
    H, S, _ = q.shape
    g = torch.Generator(device="xpu").manual_seed(0)
    rows = torch.randperm(S, device="xpu", generator=g)[:a.rows]
    qmean_blk = q.unflatten(1, (S // 256, 256)).mean(2)                            # [H, S/256, D]
    qmean = qmean_blk[:, rows // 256]                                               # [H, R, D]
    qs = q[:, rows]
    ref = attend(qs @ k.transpose(1, 2) / D ** 0.5, v)
    rot = hadamard(D, q.device)
    kc = torch.stack([k[h] - k_mean_sampled(k[h]) for h in range(H)])
    res = {}
    for name, (bits, had, qsm, grp) in SCHEMES.items():
        lv = 7 if bits == 4 else 127
        qq = qs - qmean if qsm else qs
        kk = kc
        if had:
            qq, kk = qq @ rot, kk @ rot
        s = quant(qq, lv, grp) @ quant(kk, lv, grp).transpose(1, 2)
        if qsm:
            s = s + qmean @ kc.transpose(1, 2)
        out = attend(s / D ** 0.5, v)
        rel = ((out - ref).norm() / ref.norm()).item()
        hc = F.cosine_similarity(out.flatten(1).double(), ref.flatten(1).double(), dim=1).min().item()
        res[name] = (rel, hc)
    return res


files = sorted(glob.glob(f"{a.dir}/step*_block*.pt"))
allr, per = {}, {}
for f in files:
    tag = re.findall(r"(step\d+_block\d+)", f)[0]
    r = run(f)
    per[tag] = r
    print(f"{tag}: " + "  ".join(f"{n} {x[0]:.4f}" for n, x in r.items()), flush=True)
    for n, x in r.items():
        allr.setdefault(n, []).append(x)
print("\nscheme              relL2 mean   relL2 max   worst head cos")
for n, xs in allr.items():
    print(f"  {n:16s} {st.mean(x[0] for x in xs):10.4f} {max(x[0] for x in xs):11.4f} {min(x[1] for x in xs):14.5f}")
if a.json:
    json.dump(per, open(a.json, "w"), indent=1)
