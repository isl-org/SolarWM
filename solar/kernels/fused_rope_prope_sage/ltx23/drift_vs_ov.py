"""Accuracy drift of INT8 Sage and INT4 SageAttention2 against OpenVINO's GPU SDPA, on real LTX-2.3 activations.

Captures: act_capture_ltx/sites_<res>/stepSS_blockLL[_site].pt (q, k, v [S, H, D] bf16, conditional CFG element).
All kernels get the same fp16 inputs (OpenVINO's GPU default precision). Per capture, up to 1,024 query rows
(fixed seed) are compared:
  ov     OpenVINO 2026.4 GPU, one-op SDPA model, f16                 (step 1, ov_env)
  int8   sage_causal_ocl (INT8 Q*K^T, OpenCL, -DSAGE_WG_SYNC_MIN_KV=8192), fp16  (step 2, omni_env)
  int4   sycl_tla_opt (SageAttention2 INT4 Q*K^T + Q/K smoothing), fp16
  fp32   exact attention in fp32
Drift = relative L2 of the kernel output vs OpenVINO's output over the sampled rows, plus the worst per-head
cosine; the same against fp32, so OpenVINO's own fp16 error is visible as a floor.

    ~/ov_env/bin/python ltx/drift_vs_ov.py ov    act_capture_ltx/sites_768x512 act_capture_ltx/sites_1216x704 ...
    ./env.sh python      ltx/drift_vs_ov.py ours  act_capture_ltx/sites_768x512 ... --json logs/drift_vs_ov.json
"""
import argparse, glob, json, os, re, statistics as st, sys
from collections import defaultdict

ap = argparse.ArgumentParser()
ap.add_argument("mode", choices=["ov", "ours"])
ap.add_argument("dirs", nargs="+")
ap.add_argument("--rows", type=int, default=1024)
ap.add_argument("--json")
a = ap.parse_args()


def files(d):
    return sorted(glob.glob(f"{d}/step*_block*.pt"))


def site_of(path):
    m = re.search(r"block\d+_(.+)\.pt$", path)
    return m.group(1) if m else "attn1"


def rows_for(sq, path):
    import numpy as np
    import zlib
    rng = np.random.default_rng(zlib.crc32(os.path.basename(path).encode()))  # same rows in both processes
    return np.sort(rng.permutation(sq)[:min(a.rows, sq)])


if a.mode == "ov":
    import numpy as np, openvino as ov, openvino.opset13 as ops, torch
    core = ov.Core(); cache = {}
    for d in a.dirs:
        for f in files(d):
            t = torch.load(f)
            q, k, v = (t[x].to(torch.float16).numpy()[None] for x in ("q", "k", "v"))   # [1, S, H, D]
            key = (q.shape, k.shape)
            if key not in cache:
                perm = ops.constant(np.array([0, 2, 1, 3], dtype=np.int64))
                ps = [ops.parameter(list(x.shape), ov.Type.f16) for x in (q, k, v)]
                out = ops.transpose(ops.scaled_dot_product_attention(*(ops.transpose(p, perm) for p in ps), causal=False), perm)
                cache[key] = core.compile_model(ov.Model([out], ps), "GPU", {"INFERENCE_PRECISION_HINT": "f16"})
            o = cache[key]([q, k, v])[0][0]                                                    # [Sq, H, D]
            r = rows_for(q.shape[1], f)
            np.save(f.replace(".pt", ".ov_rows.npy"), o[r].astype(np.float16))
            print("ov", f, o.shape, flush=True)
    sys.exit(0)

import torch
import torch.nn.functional as F
import numpy as np
os.environ["SAGE_OCL_OPTIONS"] = "-DSAGE_WG_SYNC_MIN_KV=8192"
sys.path.insert(0, "/home/gta/omni_bench/kernel/build_ocl"); sys.path.insert(0, "/home/gta/omni_bench/kernel/build_tla")
import sage_causal_ocl, sycl_tla_opt  # noqa: E402,E401
torch.xpu.set_per_process_memory_fraction(0.9)


def metr(o, r):
    rel = ((o - r).norm() / r.norm()).item()
    hc = F.cosine_similarity(o.permute(1, 0, 2).flatten(1).double(), r.permute(1, 0, 2).flatten(1).double(), dim=1)
    return rel, hc.min().item()


res = defaultdict(lambda: defaultdict(list))
for d in a.dirs:
    rname = re.search(r"sites_(\d+x\d+)", d).group(1)
    for f in files(d):
        t = torch.load(f)
        q, k, v = (t[x].to("xpu").to(torch.float16)[None].contiguous() for x in ("q", "k", "v"))
        r = torch.from_numpy(rows_for(q.shape[1], f)).to("xpu")
        ov_o = torch.from_numpy(np.load(f.replace(".pt", ".ov_rows.npy"))).to("xpu").float()
        qs = q[0, r].float()                                                                  # [R, H, D]
        ref = torch.cat([torch.softmax(torch.einsum("rd,sd->rs", qs[:, h], k[0, :, h].float()) / q.shape[-1] ** 0.5, -1)
                         @ v[0, :, h].float() for h in range(q.shape[2])], 1).view(len(r), q.shape[2], -1)
        outs = {"int8": sage_causal_ocl.forward(q, k, v, False)[0, r].float(),
                "int4": sycl_tla_opt.forward(q, k, v)[0, r].float()}
        key = (rname, site_of(f), q.shape[1], k.shape[1], q.shape[-1])
        res[key]["ov_vs_fp32"].append(metr(ov_o, ref))
        for n, o in outs.items():
            res[key][f"{n}_vs_ov"].append(metr(o, ov_o))
            res[key][f"{n}_vs_fp32"].append(metr(o, ref))
        print(key, {n: round(metr(o, ov_o)[0], 4) for n, o in outs.items()}, flush=True)
        del q, k, v; torch.xpu.empty_cache()

summary = []
print("\n| resolution | site | Sq × Skv, D | n | OpenVINO vs fp32 | INT8 vs OpenVINO | INT4 vs OpenVINO | INT8 worst head cos | INT4 worst head cos |")
print("|---|---|---|---|---|---|---|---|---|")
for key, m in sorted(res.items(), key=lambda kv: (kv[0][0], kv[0][1])):
    agg = {n: (st.mean(x[0] for x in xs), max(x[0] for x in xs), min(x[1] for x in xs)) for n, xs in m.items()}
    summary.append(dict(res=key[0], site=key[1], sq=key[2], skv=key[3], d=key[4], n=len(m["ov_vs_fp32"]),
                        **{n: dict(rel_l2_mean=v[0], rel_l2_max=v[1], worst_head_cos=v[2]) for n, v in agg.items()}))
    print(f"| {key[0]} | {key[1]} | {key[2]} × {key[3]}, {key[4]} | {len(m['ov_vs_fp32'])} | {agg['ov_vs_fp32'][0]:.4f} | "
          f"{agg['int8_vs_ov'][0]:.4f} (max {agg['int8_vs_ov'][1]:.4f}) | {agg['int4_vs_ov'][0]:.4f} (max {agg['int4_vs_ov'][1]:.4f}) | "
          f"{agg['int8_vs_ov'][2]:.4f} | {agg['int4_vs_ov'][2]:.4f} |")
if a.json:
    json.dump(summary, open(a.json, "w"), indent=1)
