"""Compare LTX-2.3 runs (capture_ltx23.py outputs): video fidelity vs a reference run and attention time.

    ./env.sh python ltx/compare_runs.py ltx_runs/cat_768x512_sdpa ltx_runs/cat_768x512_sage [--png out.png]

Fidelity, per frame against the reference (first argument): PSNR (dB) and SSIM (luma, 11x11 Gaussian),
reported as mean / min over the 121 frames, plus the relative L2 difference of the final latents.
Timing: attention ms per site summed over the run (XPU events), from run.json.
"""
import argparse, json, os
import numpy as np
import torch
import torch.nn.functional as F

ap = argparse.ArgumentParser()
ap.add_argument("ref")
ap.add_argument("runs", nargs="+")
ap.add_argument("--png")
a = ap.parse_args()


def ssim_luma(x, y):
    """x, y: [N, H, W] float in [0, 1]."""
    g = torch.exp(-((torch.arange(11) - 5.0) ** 2) / (2 * 1.5 ** 2)); g = (g / g.sum())
    w = (g[:, None] * g[None, :])[None, None].to(x)
    f = lambda t: F.conv2d(t[:, None], w)
    mx, my = f(x), f(y)
    sxx, syy, sxy = f(x * x) - mx ** 2, f(y * y) - my ** 2, f(x * y) - mx * my
    c1, c2 = 0.01 ** 2, 0.03 ** 2
    s = ((2 * mx * my + c1) * (2 * sxy + c2)) / ((mx ** 2 + my ** 2 + c1) * (sxx + syy + c2))
    return s.mean((1, 2, 3))


def load(d):
    fr = np.load(f"{d}/frames_u8.npy") if os.path.exists(f"{d}/frames_u8.npy") else None
    return fr, json.load(open(f"{d}/run.json")), torch.load(f"{d}/latents.pt")


rf, rj, rl = load(a.ref)
yw = torch.tensor([0.299, 0.587, 0.114])
luma = lambda fr: (torch.from_numpy(fr).float() / 255 @ yw)
print(f"reference: {a.ref}  ({rf.shape[0]} frames {rf.shape[2]}x{rf.shape[1]})")
sites = sorted(rj["attn_ms_total"])
print("\nattention ms over the run (XPU events)")
print(f"{'run':28s} " + " ".join(f"{s:>12s}" for s in sites) + f" {'total':>9s} {'attn1+attn2':>11s}")
rows = [(os.path.basename(a.ref.rstrip('/')), rj)] + [(os.path.basename(r.rstrip('/')), json.load(open(f'{r}/run.json'))) for r in a.runs]
rows = [(n, j) for n, j in rows if "attn_ms_total" in j]
for name, j in rows:
    t = j["attn_ms_total"]
    print(f"{name:28s} " + " ".join(f"{t.get(s, 0):12.0f}" for s in sites) +
          f" {sum(t.values()):9.0f} {t.get('attn1', 0) + t.get('attn2', 0):11.0f}")
base = rj["attn_ms_total"]
for name, j in rows[1:]:
    t = j["attn_ms_total"]
    sp = lambda s: base[s] / t[s] if t.get(s) else float("nan")
    print(f"  speedup vs ref, {name}: attn1 {sp('attn1'):.3f}x, attn2 {sp('attn2'):.3f}x, "
          f"attn1+attn2 {(base['attn1'] + base['attn2']) / (t['attn1'] + t['attn2']):.3f}x, "
          f"all attention {sum(base.values()) / sum(t.values()):.3f}x")

print("\nfidelity vs reference")
yr = luma(rf)
strips = [rf]
for r in a.runs:
    fr, j, lat = load(r)
    lrel = [((x.float() - y.float()).norm() / y.float().norm()).item() for x, y in zip(lat, rl)]
    if fr is None:
        print(f"  {os.path.basename(r.rstrip('/')):28s} (no raw frames) latent rel-L2 video {lrel[0]:.4f}, audio {lrel[1]:.4f}")
        continue
    strips.append(fr)
    mse = ((fr.astype(np.float64) - rf.astype(np.float64)) ** 2).mean(axis=(1, 2, 3))
    psnr = 10 * np.log10(255.0 ** 2 / np.maximum(mse, 1e-10))
    ss = ssim_luma(luma(fr), yr).numpy()
    print(f"  {os.path.basename(r.rstrip('/')):28s} PSNR mean {psnr.mean():.2f} dB, min {psnr.min():.2f} dB | "
          f"SSIM mean {ss.mean():.4f}, min {ss.min():.4f} | latent rel-L2 video {lrel[0]:.4f}, audio {lrel[1]:.4f}")
if a.png:
    from PIL import Image
    idx = [0, rf.shape[0] // 2, rf.shape[0] - 1]
    grid = np.concatenate([np.concatenate([s[i] for i in idx], 1) for s in strips], 0)
    Image.fromarray(grid).resize((grid.shape[1] // 2, grid.shape[0] // 2)).save(a.png)
    print(f"\nframe grid (rows: ref, runs...; cols: first/middle/last frame) -> {a.png}")
