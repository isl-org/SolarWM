"""Emulate INT8 P*V on captured LTX-2.3 attention inputs before any kernel work.

Q*K^T is the current kernel's scheme in every variant (K centred, per-token INT8 Q and K). P*V variants:
  bf16_pv      current kernel: P rounded to bf16, V bf16, fp32 accumulation
  u8p_tile     P = exp(s - m_row) quantised to uint8 per (row, 32-key tile) (scale = tile row max),
               V INT8 per channel (absmax over all tokens of the head, after subtracting the V mean,
               which is added back exactly as the softmax-weighted mean = mean_v)
  u8p_row      as u8p_tile but one P scale per row (the running max) - what a max-skip loop gives
  u8p_tile_vtok  P per tile, V INT8 per token instead of per channel
Reports relative L2 vs exact fp32 attention and the worst per-head cosine, on 1,024 sampled query rows
per head and all keys.

    ./env.sh python ltx/emulate_int8_pv.py act_capture_ltx/cat_768x512
"""
import glob, re, statistics as st, sys
import torch
import torch.nn.functional as F

D, TILE = 128, 32
dirn = sys.argv[1]
files = sorted(glob.glob(f"{dirn}/step*_block*.pt"))
torch.manual_seed(0)


def q8(x, dim):
    s = x.abs().amax(dim, keepdim=True).clamp_min(1e-12) / 127
    return torch.round(x / s).clamp(-127, 127) * s


def run(f):
    d = torch.load(f)
    q, k, v = (d[x].to("xpu").float().transpose(0, 1) for x in ("q", "k", "v"))   # [H, S, D]
    H, S, _ = q.shape
    rows = torch.randperm(S, device="xpu")[:1024]
    qs = q[:, rows]
    ref = torch.softmax(qs @ k.transpose(1, 2) / D ** 0.5, -1) @ v                  # exact fp32
    kc = k - k.mean(1, keepdim=True)
    s = (q8(qs, -1) @ q8(kc, -1).transpose(1, 2)) / D ** 0.5                         # current INT8 QK
    p = torch.exp(s - s.amax(-1, keepdim=True))                                      # (0, 1]
    l = p.sum(-1, keepdim=True)
    out = {}
    pb = p.to(torch.bfloat16).float()
    out["bf16_pv"] = (pb @ v.to(torch.bfloat16).float()) / pb.sum(-1, keepdim=True)
    vm = v.mean(1, keepdim=True)
    vc_ch = q8(v - vm, 1)                                  # per channel (over tokens)
    vc_tok = q8(v - vm, -1)                                # per token
    pt = p.view(H, len(rows), S // TILE, TILE)
    sc = pt.amax(-1, keepdim=True).clamp_min(1e-30) / 255
    p_tile = (torch.round(pt / sc).clamp(0, 255) * sc).view_as(p)
    p_row = torch.round(p * 255).clamp(0, 255) / 255
    for name, pq, vq in (("u8p_tile", p_tile, vc_ch), ("u8p_row", p_row, vc_ch), ("u8p_tile_vtok", p_tile, vc_tok)):
        out[name] = (pq @ vq) / pq.sum(-1, keepdim=True) + vm
    res = {}
    for n, o in out.items():
        rel = ((o - ref).norm() / ref.norm()).item()
        hc = F.cosine_similarity(o.flatten(1), ref.flatten(1), dim=1).min().item()
        res[n] = (rel, hc)
    return res


allr = {}
print(f"{'capture':16s} " + " ".join(f"{n:>20s}" for n in ("bf16_pv", "u8p_tile", "u8p_row", "u8p_tile_vtok")))
for f in files:
    r = run(f)
    tag = re.findall(r"(step\d+_block\d+)", f)[0]
    print(f"{tag:16s} " + " ".join(f"{r[n][0]:.4f} / {r[n][1]:.4f}" for n in r), flush=True)
    for n, x in r.items():
        allr.setdefault(n, []).append(x)
print("\nmean relL2 / max relL2 / worst head cos")
for n, xs in allr.items():
    print(f"  {n:14s} {st.mean(x[0] for x in xs):.4f} / {max(x[0] for x in xs):.4f} / {min(x[1] for x in xs):.5f}")
