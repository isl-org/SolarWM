"""Per-shape speedup of the INT8 Sage OpenCL kernel over OpenVINO's GPU SDPA at every LTX-2.3 attention shape.

    ~/ov_env/bin/python ltx/ov_vs_ours.py ov   logs/ov_shapes.json     # OpenVINO 2026.4 GPU, f16
    ./env.sh python      ltx/ov_vs_ours.py ours logs/ours_shapes.json   # INT8 Sage, sage_causal_ocl, fp16
    ./env.sh python      ltx/ov_vs_ours.py int4 logs/int4_shapes.json   # INT4 SageAttention2, sycl_tla_opt, fp16
    python3              ltx/ov_vs_ours.py table logs/ov_shapes.json logs/ours_shapes.json [logs/int4_shapes.json]

OpenVINO: one-op model, Q/K/V as [B,S,H,D] + Transpose to [B,H,S,D] (as traced from diffusers) and, separately,
native [B,H,S,D]; time = GPU time of the SDPA node, and of all nodes (SDPA + permutes), from per-node profiling.
Ours: full call (K centre + Q/K quantisation + attention) on [B,S,H,D], XPU events, built with
-DSAGE_WG_SYNC_MIN_KV=8192. Medians over iterations, random N(0,1) inputs.
"""
import json, os, statistics as st, sys
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from ltx_shapes import shapes

mode = sys.argv[1]
key = lambda s: f"{s['res']}|{s['site']}|{s['b']}"


def iters(s):
    w = s["b"] * s["sq"] * s["skv"]
    return 50 if w < 5e7 else 20 if w < 5e8 else 6


if mode == "ov":
    import numpy as np, openvino as ov, openvino.opset13 as ops
    core = ov.Core(); res = {}
    for s in shapes():
        r = {}
        for layout in ("bshd", "bhsd"):
            shp = (lambda n: [s["b"], n, s["h"], s["d"]]) if layout == "bshd" else (lambda n: [s["b"], s["h"], n, s["d"]])
            q, k, v = (ops.parameter(shp(n), ov.Type.f16) for n in (s["sq"], s["skv"], s["skv"]))
            if layout == "bshd":
                perm = ops.constant(np.array([0, 2, 1, 3], dtype=np.int64))
                qq, kk, vv = (ops.transpose(x, perm) for x in (q, k, v))
            else:
                qq, kk, vv = q, k, v
            cm = core.compile_model(ov.Model([ops.scaled_dot_product_attention(qq, kk, vv, causal=False)], [q, k, v]),
                                    "GPU", {"PERF_COUNT": "YES", "INFERENCE_PRECISION_HINT": "f16"})
            req = cm.create_infer_request(); rng = np.random.default_rng(0)
            for p in cm.inputs:
                req.set_tensor(p, ov.Tensor(rng.standard_normal(list(p.shape)).astype(np.float16)))
            for _ in range(5):
                req.infer()
            sd, tot = [], []
            for _ in range(iters(s)):
                req.infer()
                pis = [pi for pi in req.profiling_info if pi.real_time.total_seconds() > 0]
                sd.append(sum(pi.real_time.total_seconds() for pi in pis if "sdpa" in pi.exec_type.lower()) * 1e3)
                tot.append(sum(pi.real_time.total_seconds() for pi in pis) * 1e3)
            r[layout] = dict(sdpa_ms=st.median(sd), all_ms=st.median(tot),
                             kernels=sorted({pi.exec_type for pi in req.profiling_info if pi.real_time.total_seconds() > 0}))
            del req, cm
        res[key(s)] = r
        print(key(s), {l: round(x["all_ms"], 3) for l, x in r.items()}, r["bshd"]["kernels"], flush=True)
    json.dump(res, open(sys.argv[2], "w"), indent=1)

elif mode in ("ours", "int4"):
    os.environ["SAGE_OCL_OPTIONS"] = "-DSAGE_WG_SYNC_MIN_KV=8192"
    import torch
    if mode == "ours":
        sys.path.insert(0, "/home/gta/omni_bench/kernel/build_ocl"); import sage_causal_ocl as K
        fwd = lambda q, k, v: K.forward(q, k, v, False)
    else:
        sys.path.insert(0, "/home/gta/omni_bench/kernel/build_tla"); import sycl_tla_opt as K
        fwd = lambda q, k, v: K.forward(q, k, v)
    res = {}
    for s in shapes():
        g = torch.Generator(device="xpu").manual_seed(0)
        q = torch.randn(s["b"], s["sq"], s["h"], s["d"], device="xpu", generator=g).half()
        k = torch.randn(s["b"], s["skv"], s["h"], s["d"], device="xpu", generator=g).half()
        v = torch.randn_like(k)
        for _ in range(10):
            fwd(q, k, v)
        e0, e1 = torch.xpu.Event(enable_timing=True), torch.xpu.Event(enable_timing=True); ts = []
        for _ in range(iters(s)):
            e0.record(); fwd(q, k, v); e1.record(); torch.xpu.synchronize(); ts.append(e0.elapsed_time(e1))
        res[key(s)] = dict(ms=st.median(ts))
        print(key(s), round(res[key(s)]["ms"], 3), flush=True)
        del q, k, v; torch.xpu.empty_cache()
    json.dump(res, open(sys.argv[2], "w"), indent=1)

else:
    ovr, our = json.load(open(sys.argv[2])), json.load(open(sys.argv[3]))
    i4 = json.load(open(sys.argv[4])) if len(sys.argv) > 4 else None
    drift = {}
    if len(sys.argv) > 5:                       # logs/drift_vs_ov.json from drift_vs_ov.py
        site_map = {"attn1": "attn1 video self", "attn2": "attn2 text cross", "audio_to_video_attn": "audio_to_video",
                    "video_to_audio_attn": "video_to_audio", "audio_attn1": "audio_attn1", "audio_attn2": "audio_attn2"}
        for r in json.load(open(sys.argv[5])):
            res = r["res"] if site_map[r["site"]].startswith("attn") or "video" in site_map[r["site"]] else "any"
            drift[(res, site_map[r["site"]])] = r
    hdr = "| resolution | site | B | Sq × Skv, D | OpenVINO SDPA ms | INT8 ms | INT8 speedup |"
    if i4:
        hdr += " INT4 ms | INT4 speedup |"
    if drift:
        hdr += " INT8 drift vs OV (rel-L2) | INT4 drift vs OV (rel-L2) | OV vs fp32 |"
    print(hdr); print("|" + "---|" * (hdr.count("|") - 1))
    for s in shapes():
        o, u = ovr[key(s)], our[key(s)]["ms"]
        best = min(o["bshd"]["sdpa_ms"], o["bhsd"]["sdpa_ms"])
        line = f"| {s['res']} | {s['site']} | {s['b']} | {s['sq']} × {s['skv']}, {s['d']} | {best:.3f} | {u:.3f} | **{best / u:.2f}×** |"
        if i4:
            t4 = i4[key(s)]["ms"]
            line += f" {t4:.3f} | **{best / t4:.2f}×** |"
        if drift:
            dr = drift.get((s["res"], s["site"]))
            line += (f" {dr['int8_vs_ov']['rel_l2_mean']:.4f} | {dr['int4_vs_ov']['rel_l2_mean']:.4f} | "
                     f"{dr['ov_vs_fp32']['rel_l2_mean']:.4f} |") if dr else " – | – | – |"
        print(line)
