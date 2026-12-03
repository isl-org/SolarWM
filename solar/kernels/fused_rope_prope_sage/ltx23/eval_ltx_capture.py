"""Accuracy of attention kernels on captured LTX-2.3 video self-attention inputs (capture_ltx23.py).

For every <dir>/stepSS_blockLL.pt (q, k, v: [S, H, D] bf16, non-causal) the exact fp32 attention is the
reference. Per kernel: relative L2 error, mean and worst per-head cosine, worst per-row cosine (1,024
sampled rows per head), plus attention-logit statistics (centred logit std, max |logit|) that explain
why a scheme is or is not accurate.

Kernels: sdpa_bf16 (torch SDPA on bf16), flash (bf16 sycl-tla), int8_sycl (sage_causal), int8_ocl
(sage_causal_ocl), int4_tla (sycl_tla_opt, SageAttention2 INT4 + Q/K smoothing).

    ./env.sh python ltx/eval_ltx_capture.py act_capture_ltx/cat_768x512 --json logs/ltx_accuracy.json
"""
import argparse, glob, json, os, re, statistics as st, sys
import torch
import torch.nn.functional as F

K = "/home/gta/omni_bench/kernel"
for d in ("build", "build_ocl", "build_flash", "build_tla"):
    sys.path.insert(0, f"{K}/{d}")
import sage_causal, sage_causal_ocl, flash_causal, sycl_tla_opt  # noqa: E402,E401

KERNELS = {
    "sdpa_bf16": lambda q, k, v: F.scaled_dot_product_attention(q.transpose(1, 2), k.transpose(1, 2),
                                                               v.transpose(1, 2)).transpose(1, 2),
    "flash": lambda q, k, v: flash_causal.forward(q, k, v, False),
    "int8_sycl": lambda q, k, v: sage_causal.forward(q, k, v, False),
    "int8_ocl": lambda q, k, v: sage_causal_ocl.forward(q, k, v, False),
    "int4_tla": lambda q, k, v: sycl_tla_opt.forward(q, k, v),
}


def reference(q, k, v, chunk=4):
    """Exact fp32 attention [1, S, H, D], a few heads at a time."""
    outs = []
    for h in range(0, q.shape[2], chunk):
        sl = slice(h, h + chunk)
        outs.append(F.scaled_dot_product_attention(q[:, :, sl].float().transpose(1, 2), k[:, :, sl].float().transpose(1, 2),
                                                   v[:, :, sl].float().transpose(1, 2)).transpose(1, 2))
    return torch.cat(outs, 2)


def metrics(out, ref, rows):
    o, r = out.float()[0], ref[0]                        # [S, H, D]
    rel = ((o - r).norm() / r.norm()).item()
    hc = F.cosine_similarity(o.permute(1, 0, 2).flatten(1), r.permute(1, 0, 2).flatten(1), dim=1)
    rc = F.cosine_similarity(o[rows], r[rows], dim=-1)  # [rows, H]
    return dict(rel_l2=rel, cos_head_mean=hc.mean().item(), cos_head_min=hc.min().item(), cos_row_min=rc.min().item(),
                cos_row_p01=torch.quantile(rc.flatten().float(), 0.001).item())


def logit_stats(q, k, rows):
    qs, ks = q[0, rows].float(), k[0].float()           # [R, H, D], [S, H, D]
    s = torch.einsum("rhd,shd->hrs", qs, ks) / q.shape[-1] ** 0.5
    s = s - s.mean(-1, keepdim=True)
    p = torch.softmax(s, -1)
    ent = -(p * torch.log(p.clamp_min(1e-30))).sum(-1)   # nats
    return dict(logit_std=s.std().item(), logit_absmax=s.abs().max().item(),
                attn_entropy_mean=ent.mean().item(), p_max_mean=p.max(-1).values.mean().item())


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("dir")
    ap.add_argument("--json")
    a = ap.parse_args()
    torch.xpu.set_per_process_memory_fraction(0.92)
    files = sorted(glob.glob(f"{a.dir}/step*_block*.pt"))
    rows_out = []
    print(f"{'step':>4} {'blk':>3} {'logit std':>9} {'H(p)':>5} | " + " | ".join(f"{n:>21s}" for n in KERNELS))
    print(f"{'':>4} {'':>3} {'':>9} {'':>5} | " + " | ".join(f"{'relL2  headcos  rowcos':>21s}" for _ in KERNELS))
    for f in files:
        step, blk = map(int, re.findall(r"step(\d+)_block(\d+)", f)[0])
        d = torch.load(f)
        q, k, v = (d[x][None].to("xpu").contiguous() for x in ("q", "k", "v"))
        g = torch.Generator(device="xpu").manual_seed(0)
        rows = torch.randperm(q.shape[1], device="xpu", generator=g)[:1024]
        ref = reference(q, k, v)
        row = dict(step=step, block=blk, tokens=q.shape[1], **logit_stats(q, k, rows), kernels={})
        for n, fn in KERNELS.items():
            row["kernels"][n] = metrics(fn(q, k, v), ref, rows)
        rows_out.append(row)
        cells = " | ".join(f"{m['rel_l2']:.4f} {m['cos_head_min']:.4f} {m['cos_row_min']:.3f}"
                           for m in row["kernels"].values())
        print(f"{step:4d} {blk:3d} {row['logit_std']:9.2f} {row['attn_entropy_mean']:5.2f} | {cells}", flush=True)
        del q, k, v, ref
        torch.xpu.empty_cache()
    print("\nmean over all captures (relL2 / worst head cos / worst row cos):")
    for n in KERNELS:
        ms = [r["kernels"][n] for r in rows_out]
        print(f"  {n:10s} relL2 mean {st.mean(m['rel_l2'] for m in ms):.4f} max {max(m['rel_l2'] for m in ms):.4f} | "
              f"head cos min {min(m['cos_head_min'] for m in ms):.5f} | row cos min {min(m['cos_row_min'] for m in ms):.4f}")
    if a.json:
        json.dump(rows_out, open(a.json, "w"), indent=1)


if __name__ == "__main__":
    main()
