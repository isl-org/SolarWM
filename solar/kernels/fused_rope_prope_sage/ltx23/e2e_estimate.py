"""Theoretical end-to-end (per denoising step) speedup of LTX-2.3 in OpenVINO from replacing attn1/attn2 with Sage.

Step = 4 sample-passes through the 48-block transformer (CFG pass at B=2, STG pass and modality-isolation pass at
B=1; the modality pass skips audio<->video attention, block 28's STG pass skips video self-attention).
Attention: measured per-shape GPU times (logs/ov_shapes.json, logs/ours_shapes.json).
Linear layers: per video token per block 14 d^2 MACs (QKV+out 4 d^2, text-cross Q+out 2 d^2, FFN 8 d^2, d=4096)
+ audio<->video projections 4*4096*2048, plus text K/V projections (2 d^2 x 1024 tokens per sample); audio-stream
work (126 tokens) is negligible. Time = FLOPs / GEMM throughput, times an overhead factor for norms, RoPE, gating,
AdaLN and other elementwise ops.
"""
import json, sys
sys.path.insert(0, "ltx")
from ltx_shapes import RES
ov, us = json.load(open("logs/ov_shapes.json")), json.load(open("logs/ours_shapes.json"))
d, L, T = 4096, 48, 1024
SAGE = ("attn1 video self", "attn2 text cross")
# calls per block per step: (site, batch, count)
CALLS = [("attn1 video self", 2, 1), ("attn1 video self", 1, 2), ("attn2 text cross", 2, 1), ("attn2 text cross", 1, 2),
         ("audio_attn1", 2, 1), ("audio_attn1", 1, 2), ("audio_attn2", 2, 1), ("audio_attn2", 1, 2),
         ("audio_to_video", 2, 1), ("audio_to_video", 1, 1), ("video_to_audio", 2, 1), ("video_to_audio", 1, 1)]


def attn_s(res, sage, permute):
    t = 0.0
    for site, b, n in CALLS:
        k = f"{res if site.startswith('attn') or 'video' in site else 'any'}|{site}|{b}"
        if sage and site in SAGE:
            ms = us[k]["ms"]
        else:
            o = ov[k]
            ms = o["bshd"]["all_ms"] if permute else min(o["bshd"]["sdpa_ms"], o["bhsd"]["sdpa_ms"])
        t += n * ms
    return t * L / 1e3


print("per denoising step (s): linear | attention OpenVINO -> Sage | step OpenVINO -> Sage | speedup")
for permute in (False, True):
    print(f"\nbaseline OpenVINO SDPA {'incl. permute kernels' if permute else 'kernel only'}")
    for res, n in RES.items():
        flops = 4 * L * (n * (14 * d * d + 4 * d * 2048) * 2 + 2 * d * d * T * 2)    # 4 sample-passes
        a_ov, a_sg = attn_s(res, False, permute), attn_s(res, True, permute)
        cells = []
        for tf, oh in ((80, 1.15), (110, 1.10), (140, 1.05)):
            lin = flops / (tf * 1e12) * oh
            cells.append(f"{tf} TFLOPS: lin {lin:5.1f} | step {lin + a_ov:5.1f} -> {lin + a_sg:5.1f} = {(lin + a_ov) / (lin + a_sg):.3f}x")
        print(f"  {res:10s} attn {a_ov:5.2f} -> {a_sg:5.2f} s (share {a_ov / (flops / 110e12 * 1.1 + a_ov):.0%} at 110)  ||  " + "  ||  ".join(cells))
