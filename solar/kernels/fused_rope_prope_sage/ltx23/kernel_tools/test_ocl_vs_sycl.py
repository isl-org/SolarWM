"""Compare the OpenCL launcher (kernel/build_ocl/sage_causal.so) with the SYCL kernel (kernel/build).

  ./env.sh python kernel/test_ocl_vs_sycl.py            # default OpenCL build: cosine / rel-L2 vs SYCL and fp32
  SAGE_OCL_OPTIONS="-DSAGE_FMA_SCORE=0 -DSAGE_MAX_SKIP=0" ./env.sh python kernel/test_ocl_vs_sycl.py --exact
                                                         # SYCL-exact OpenCL build: requires 0 differing bits
"""
import argparse, importlib.util, os, sys
import torch
import torch.nn.functional as F

KDIR = os.path.dirname(os.path.abspath(__file__))


def load(path):
    # pybind11 caches modules by name, so the OpenCL build is loaded as its own module name
    name = os.path.basename(path).split(".")[0]
    spec = importlib.util.spec_from_file_location(name, path)
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


ap = argparse.ArgumentParser()
ap.add_argument("--exact", action="store_true")
ap.add_argument("--sycl", default=os.environ.get("SYCL_BUILD_DIR", f"{KDIR}/build"))
ap.add_argument("--ocl", default=f"{KDIR}/build_ocl_test/sage_causal_ocl.so",
                help="OpenCL launcher built as module sage_causal_ocl (build_torch.sh <dir> sage_causal_ocl)")
args = ap.parse_args()
sycl_k = load(f"{args.sycl}/sage_causal.so")
ocl_k = load(args.ocl)
print(ocl_k.info())

#        B  Sq    Skv    Hq  Hkv D    dtype           causal
CASES = [(1, 300, 384, 8, 4, 128, torch.bfloat16, False),
         (2, 300, 333, 8, 2, 128, torch.bfloat16, True),
         (1, 257, 257, 8, 1, 64, torch.float16, True),
         (2, 1000, 1000, 16, 4, 64, torch.bfloat16, False),
         (1, 2048, 2048, 32, 4, 128, torch.bfloat16, True),    # Omni thinker shape
         (1, 4500, 4500, 32, 4, 128, torch.float16, True),     # WG-sync path, ragged
         (1, 8192, 8192, 32, 4, 128, torch.bfloat16, True),
         (1, 4096, 20480, 32, 8, 128, torch.bfloat16, True),   # VL chunked prefill (chunk 5 of 4K)
         (1, 1500, 1500, 16, 16, 64, torch.bfloat16, False),   # audio-encoder-like, non-causal
         (1, 6000, 6000, 16, 16, 64, torch.float16, False)]

torch.manual_seed(0)
fails = 0
for B, Sq, Skv, Hq, Hkv, D, dt, causal in CASES:
    q = (torch.randn(B, Sq, Hq, D, device="xpu") * 0.6).to(dt)
    k = (torch.randn(B, Skv, Hkv, D, device="xpu") * 0.6 + 0.3).to(dt)   # offset exercises K smoothing
    v = torch.randn(B, Skv, Hkv, D, device="xpu").to(dt)
    o_s = sycl_k.forward(q, k, v, causal)
    o_o = ocl_k.forward(q, k, v, causal)
    torch.xpu.synchronize()
    nbits = (o_s.view(torch.int16) != o_o.view(torch.int16)).sum().item()
    rel = ((o_o.float() - o_s.float()).norm() / o_s.float().norm()).item()
    line = f"B={B} Sq={Sq} Skv={Skv} Hq={Hq} Hkv={Hkv} D={D} {str(dt)[6:]} causal={int(causal)}: " \
           f"diff_bits={nbits}/{o_s.numel()} relL2(ocl,sycl)={rel:.2e}"
    if Sq * Skv <= 8192 * 8192 // 4:   # fp32 reference for the smaller cases
        rep = Hq // Hkv
        ref = F.scaled_dot_product_attention(
            q.float().transpose(1, 2), k.float().repeat_interleave(rep, 2).transpose(1, 2),
            v.float().repeat_interleave(rep, 2).transpose(1, 2),
            attn_mask=(torch.ones(Sq, Skv, device="xpu", dtype=torch.bool).tril(Skv - Sq) if causal else None)
        ).transpose(1, 2)
        e = lambda o: ((o.float() - ref).norm() / ref.norm()).item()
        line += f"  relL2 vs fp32: sycl={e(o_s):.3e} ocl={e(o_o):.3e}"
        del ref
    ok = nbits == 0 if args.exact else (rel < 2e-2 and torch.isfinite(o_o).all().item())
    fails += not ok
    print(("PASS " if ok else "FAIL ") + line, flush=True)
print("ALL PASS" if not fails else f"{fails} FAILED")
sys.exit(1 if fails else 0)
