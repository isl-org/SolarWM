"""OpenVINO GPU SDPA at LTX-2.3 attention shapes (the baseline a Sage integration must beat).

One-op models: ScaledDotProductAttention (opset13, non-causal, no mask), Hq = Hkv = 32, D = 128, f16
(the GPU plugin's default inference precision). Two input layouts:
  bhsd  Q/K/V given as [B, H, S, D]
  bshd  Q/K/V given as [B, S, H, D] with a Transpose to [B, H, S, D] before the SDPA (what a traced
        diffusers model looks like); the plugin can fuse the transposes into the SDPA
Time = the SDPA node's GPU time from OpenVINO's per-node profiling (median over iterations), so host
copies are excluded. The selected kernel name is reported too.

    ~/ov_env/bin/python ltx/ov_sdpa_baseline.py --json logs/ov_sdpa_baseline.json
"""
import argparse, json, statistics as st
import numpy as np
import openvino as ov
import openvino.opset13 as ops

ap = argparse.ArgumentParser()
ap.add_argument("--iters", type=int, default=20)
ap.add_argument("--json")
a = ap.parse_args()

CASES = [("self_6k", 6144, 6144), ("self_13k", 13376, 13376), ("self_33k", 32640, 32640), ("cross_13k", 13376, 1024)]
H, D = 32, 128
core = ov.Core()
print(core.get_property("GPU", "FULL_DEVICE_NAME"), ov.__version__)


def model(sq, skv, layout, batch=1):
    shp = (lambda s: [batch, H, s, D]) if layout == "bhsd" else (lambda s: [batch, s, H, D])
    q, k, v = (ops.parameter(shp(s), ov.Type.f16, name=n) for n, s in (("q", sq), ("k", skv), ("v", skv)))
    if layout == "bshd":
        perm = ops.constant(np.array([0, 2, 1, 3], dtype=np.int64))
        qq, kk, vv = (ops.transpose(x, perm) for x in (q, k, v))
    else:
        qq, kk, vv = q, k, v
    out = ops.scaled_dot_product_attention(qq, kk, vv, causal=False)
    return ov.Model([out], [q, k, v], f"sdpa_{layout}")


rows = []
for name, sq, skv in CASES:
    for layout in ("bhsd", "bshd"):
        for batch in ((1, 2) if name == "self_6k" else (1,)):
            m = model(sq, skv, layout, batch)
            cm = core.compile_model(m, "GPU", {"PERF_COUNT": "YES", "INFERENCE_PRECISION_HINT": "f16"})
            req = cm.create_infer_request()
            rng = np.random.default_rng(0)
            for p in cm.inputs:
                req.set_tensor(p, ov.Tensor(rng.standard_normal(list(p.shape)).astype(np.float16)))
            for _ in range(5):
                req.infer()
            times, kern = [], {}
            for _ in range(a.iters):
                req.infer()
                for pi in req.profiling_info:
                    if pi.real_time.total_seconds() > 0 and "scaled_dot" in (pi.node_type + pi.node_name).lower() \
                            or pi.node_type.lower() in ("scaleddotproductattention", "sdpa"):
                        kern[pi.node_name] = (pi.node_type, pi.exec_type)
                sdpa = [pi for pi in req.profiling_info if pi.node_type.lower().startswith("scaleddot")
                        or "sdpa" in pi.exec_type.lower() or "scaled_dot" in pi.node_name.lower()]
                all_gpu = sum(pi.real_time.total_seconds() for pi in req.profiling_info) * 1e3
                times.append((sum(pi.real_time.total_seconds() for pi in sdpa) * 1e3, all_gpu))
            ms = st.median(t[0] for t in times)
            tot = st.median(t[1] for t in times)
            flops = 4 * batch * H * D * sq * skv
            execs = sorted({pi.exec_type for pi in req.profiling_info if pi.real_time.total_seconds() > 0})
            row = dict(case=name, layout=layout, batch=batch, sq=sq, skv=skv, sdpa_ms=ms, all_nodes_ms=tot,
                       tflops=flops / ms / 1e9 if ms else None, exec_types=execs)
            rows.append(row)
            print(f"{name:10s} {layout} B={batch}  SDPA {ms:8.3f} ms ({row['tflops']:.1f} TFLOPS)  all nodes {tot:8.3f} ms  "
                  f"kernels {execs}", flush=True)
            del req, cm
if a.json:
    json.dump(rows, open(a.json, "w"), indent=1)
