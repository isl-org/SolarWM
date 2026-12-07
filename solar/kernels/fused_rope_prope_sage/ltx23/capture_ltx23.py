"""Run LTX-2.3 (diffusers/LTX-2.3-Diffusers) text-to-video on one Arc B70 and capture real attention inputs.

Memory plan (32 GB VRAM, 30 GB host RAM; the bf16 transformer alone is 35 GiB):
  1. Gemma-3 12B text encoder in bf16 on the XPU (~24 GB): encode prompt + negative prompt, then free it.
  2. Transformer instantiated on the meta device. Non-block weights and the first --resident blocks are
     loaded to the XPU once; the remaining blocks are streamed from the safetensors shards (mmap, so they
     stay in the page cache) in a forward pre-hook and dropped back to meta after the block runs.
  3. Connectors, VAE, audio VAE and vocoder in bf16 on the XPU; VAE tiling for the decode.

Capture: diffusers' dispatch_attention_fn is wrapped. Every distinct attention call site is logged once
(module name, Q/K/V shapes, mask) to calls.json. For the --layers x --steps grid, the video
self-attention (attn1) inputs of the conditional batch element of the CFG pass are saved as bf16
[S, H, D] tensors: <out>/step{SS}_block{LL}.pt with q, k, v (post RMSNorm + RoPE, exactly what the
attention kernel receives). Latents, the decoded video and the run config are saved too, so the
SDPA run doubles as the reference for a later Sage A/B (--attn selects the attention kernel).

    # run through rss_guard with a high RSS limit (weights are mmapped: RSS counts ~80 GB of reclaimable file
    # pages); its MemAvailable < 4 GB kill still protects the host
    scripts/rss_guard.sh 200 logs/ltx_capture.log -- ./env.sh python ltx/capture_ltx23.py --out act_capture_ltx/cat_768x512
"""
import argparse, json, os, sys, time
from collections import defaultdict

import torch

ap = argparse.ArgumentParser()
ap.add_argument("--repo", default="diffusers/LTX-2.3-Diffusers")
ap.add_argument("--out", required=True)
ap.add_argument("--prompt", default="A cat stretches lazily on a sunny windowsill, purring softly, the gentle "
                                    "sound of birds chirping outside.")
ap.add_argument("--width", type=int, default=768)
ap.add_argument("--height", type=int, default=512)
ap.add_argument("--frames", type=int, default=121)
ap.add_argument("--fps", type=float, default=24.0)
ap.add_argument("--steps", type=int, default=30)
ap.add_argument("--seed", type=int, default=0)
ap.add_argument("--resident", type=int, default=22, help="transformer blocks kept on the XPU")
ap.add_argument("--layers", type=int, nargs="*", default=[0, 8, 16, 24, 32, 40, 47])
ap.add_argument("--capture-steps", type=int, nargs="*", default=[0, 7, 15, 22, 29])
ap.add_argument("--capture-sites", nargs="*", default=["attn1"],
                help="block attention sites to capture (attn1, attn2, audio_attn1, audio_attn2, "
                     "audio_to_video_attn, video_to_audio_attn)")
ap.add_argument("--attn", default="sdpa", choices=["sdpa", "sage", "int4"],
                help="sage: INT8 Sage (OpenCL, sage_causal_ocl) on --sage-sites, SDPA elsewhere; "
                     "int4: SageAttention2 INT4 (sycl_tla_opt) on --sage-sites")
ap.add_argument("--sage-sites", nargs="*", default=["attn1", "attn2"],
                help="block attention sites routed to Sage (video self-attn, text cross-attn)")
ap.add_argument("--ocl-options", default="-DSAGE_WG_SYNC_MIN_KV=8192", help="LTX build options for sage_attention.cl")
ap.add_argument("--no-decode", action="store_true")
a = ap.parse_args()
os.makedirs(a.out, exist_ok=True)
os.environ["SAGE_OCL_OPTIONS"] = a.ocl_options      # read when the OpenCL program is first built

from accelerate import init_empty_weights
from accelerate.utils import set_module_tensor_to_device
from huggingface_hub import snapshot_download
from safetensors import safe_open
from diffusers import LTX2Pipeline, LTX2VideoTransformer3DModel
from diffusers.models.transformers import transformer_ltx2
from diffusers.pipelines.ltx2.utils import DEFAULT_NEGATIVE_PROMPT
from transformers import Gemma3ForConditionalGeneration

DEV, DT = "xpu", torch.bfloat16
torch.xpu.set_per_process_memory_fraction(0.94)
ROOT = snapshot_download(a.repo, local_files_only=True)
T0 = time.time()
log = lambda *x: print(f"[{time.time() - T0:7.1f}s]", *x, flush=True)
gib = lambda x: x / 2**30


def mem():
    return f"alloc {gib(torch.xpu.memory_allocated()):.1f} / reserved {gib(torch.xpu.memory_reserved()):.1f} GiB"


# ---------------------------------------------------------------- 1. prompt embeddings
pipe = LTX2Pipeline.from_pretrained(ROOT, transformer=None, text_encoder=None, torch_dtype=DT)
log("loading text encoder")
te = Gemma3ForConditionalGeneration.from_pretrained(f"{ROOT}/text_encoder", dtype=DT, device_map=DEV)
pipe.text_encoder = te
with torch.no_grad():
    pe, pm, npe, npm = pipe.encode_prompt(a.prompt, DEFAULT_NEGATIVE_PROMPT, do_classifier_free_guidance=True,
                                          device=DEV, dtype=DT)
log("prompt embeds", tuple(pe.shape), "mask tokens", int(pm.sum()), "/", pm.shape[-1], mem())
pipe.text_encoder = None
del te
torch.xpu.empty_cache()
log("text encoder freed", mem())

# ---------------------------------------------------------------- 2. streamed transformer
tdir = f"{ROOT}/transformer"
with init_empty_weights():
    tr = LTX2VideoTransformer3DModel.from_config(LTX2VideoTransformer3DModel.load_config(tdir))
index = json.load(open(f"{tdir}/diffusion_pytorch_model.safetensors.index.json"))["weight_map"]
handles = {f: safe_open(f"{tdir}/{f}", framework="pt", device="cpu") for f in set(index.values())}
tensor = lambda key: handles[index[key]].get_tensor(key)
n_blocks = len(tr.transformer_blocks)
resident = set(range(min(a.resident, n_blocks)))


def load_into(module, prefix):
    for name, _ in list(module.named_parameters()) + list(module.named_buffers()):
        key = f"{prefix}{name}"
        if key in index:
            set_module_tensor_to_device(module, name, DEV, value=tensor(key), dtype=DT)


def drop(module):
    for name, _ in list(module.named_parameters()):
        set_module_tensor_to_device(module, name, "meta")


for name, p in list(tr.named_parameters()) + list(tr.named_buffers()):
    if name.startswith("transformer_blocks.") and int(name.split(".")[1]) not in resident:
        continue
    if name in index:
        set_module_tensor_to_device(tr, name, DEV, value=tensor(name), dtype=DT)
missing = [n for n, p in tr.named_parameters() if p.device.type == "meta"
           and not (n.startswith("transformer_blocks.") and int(n.split(".")[1]) not in resident)]
assert not missing, f"weights missing from checkpoint: {missing[:5]}"
# non-persistent buffers created in __init__ (if any) are still on meta: rebuild them on the device
for mod_name, mod in tr.named_modules():
    for bname, buf in list(mod.named_buffers(recurse=False)):
        if buf.device.type == "meta":
            raise RuntimeError(f"meta buffer {mod_name}.{bname} has no checkpoint value")

STREAM_S = [0.0]
for i, blk in enumerate(tr.transformer_blocks):
    if i in resident:
        continue
    def pre(mod, args, kwargs, i=i):
        t = time.time(); load_into(mod, f"transformer_blocks.{i}."); STREAM_S[0] += time.time() - t
    blk.register_forward_pre_hook(pre, with_kwargs=True)
    blk.register_forward_hook(lambda mod, args, out: drop(mod))
tr.eval()
log(f"transformer: {len(resident)}/{n_blocks} blocks resident", mem())

# ---------------------------------------------------------------- 3. attention capture
NAMES = {}
for n, m in tr.named_modules():
    if type(m).__name__ == "LTX2Attention":
        NAMES[m] = n
        m.register_forward_pre_hook(lambda mod, args: CUR.__setitem__(0, NAMES[mod]))
CUR, STEP, CALLS = [None], [0], {}
TIMES = defaultdict(float)          # site -> total attention ms (XPU events), whole run
STEP_MS = []                        # per step: {site: ms}
EVENTS = []                         # (site, start, end) for the current step
ROUTED = defaultdict(int)           # (site, kernel) -> calls
if a.attn == "sage":
    sys.path.insert(0, "/home/gta/omni_bench/kernel/build_ocl")
    import sage_causal_ocl
    log(sage_causal_ocl.info())
if a.attn == "int4":
    sys.path.insert(0, "/home/gta/omni_bench/kernel/build_tla")
    import sycl_tla_opt
    log("int4: sycl_tla_opt (SageAttention2 INT4 Q*K^T, Q+K smoothing)")


def sage_ok(site, query, key, attn_mask, kw):
    if site not in a.sage_sites or query.dtype not in (torch.bfloat16, torch.float16):
        return False
    if query.shape[-1] not in (64, 128) or kw.get("dropout_p", 0.0) or kw.get("is_causal", False):
        return False
    if kw.get("scale") is not None and abs(kw["scale"] - query.shape[-1] ** -0.5) > 1e-6:
        return False
    if query.shape[2] != key.shape[2] and query.shape[2] % key.shape[2]:
        return False
    if attn_mask is not None:       # text cross-attn: an additive all-zero mask (connector registers) is a no-op
        visible = attn_mask.all() if attn_mask.dtype == torch.bool else (attn_mask == 0).all()
        if not bool(visible):
            return False
    return True
orig_dispatch = transformer_ltx2.dispatch_attention_fn
targets = {f"transformer_blocks.{l}.{site}" for l in a.layers for site in a.capture_sites}


def dispatch(query, key, value, attn_mask=None, **kw):
    name = CUR[0]
    site = name.split(".", 2)[-1] if name and name.startswith("transformer_blocks.") else name
    sig = (site, tuple(query.shape), tuple(key.shape), None if attn_mask is None else tuple(attn_mask.shape))
    if sig not in CALLS:
        info = dict(site=site, first_module=name, q=list(query.shape), k=list(key.shape), dtype=str(query.dtype),
                    mask=None if attn_mask is None else dict(shape=list(attn_mask.shape), dtype=str(attn_mask.dtype),
                                                              all_visible=bool((attn_mask == 0).all() if attn_mask.dtype != torch.bool else attn_mask.all())))
        CALLS[sig] = info
    if name in targets and STEP[0] in a.capture_steps and query.shape[0] == 2:
        blk = int(name.split(".")[1])
        sfx = "" if site == "attn1" else f"_{site}"      # attn1 keeps the original file names
        torch.save({"q": query[1].contiguous().cpu(), "k": key[1].contiguous().cpu(), "v": value[1].contiguous().cpu(),
                    "step": STEP[0], "block": blk, "site": site, "sigma_step_of": a.steps},
                   f"{a.out}/step{STEP[0]:02d}_block{blk:02d}{sfx}.pt")
    use_sage = a.attn in ("sage", "int4") and sage_ok(site, query, key, attn_mask, kw) \
        and (a.attn == "sage" or query.shape[2] == key.shape[2])
    ROUTED[(site, "sage" if use_sage else "sdpa")] += 1
    e0, e1 = torch.xpu.Event(enable_timing=True), torch.xpu.Event(enable_timing=True)
    e0.record()
    if use_sage and a.attn == "int4":
        out = sycl_tla_opt.forward(query.contiguous(), key.contiguous(), value.contiguous())
    elif use_sage:
        out = sage_causal_ocl.forward(query.contiguous(), key.contiguous(), value.contiguous(), False)
    else:
        out = orig_dispatch(query, key, value, attn_mask=attn_mask, **kw)
    e1.record()
    EVENTS.append((site or "connector", e0, e1))
    return out


transformer_ltx2.dispatch_attention_fn = dispatch

# ---------------------------------------------------------------- 4. generate
pipe.transformer = tr
for comp in ("connectors", "vae", "audio_vae", "vocoder"):
    m = getattr(pipe, comp, None)
    if m is not None:
        m.to(DEV, DT)
pipe.vae.enable_tiling()
log("components on device", mem())


def flush_events():
    torch.xpu.synchronize()
    ms = defaultdict(float)
    for site, e0, e1 in EVENTS:
        ms[site] += e0.elapsed_time(e1)
    EVENTS.clear()
    for k_, v_ in ms.items():
        TIMES[k_] += v_
    return dict(ms)


def on_step(p, i, t, kw):
    STEP[0] = i + 1
    STEP_MS.append(flush_events())
    log(f"step {i + 1}: attention ms " + ", ".join(f"{k_} {v_:.0f}" for k_, v_ in sorted(STEP_MS[-1].items())))
    log(f"step {i + 1}/{a.steps} done; block streaming so far {STREAM_S[0]:.0f}s;", mem())
    return {}


torch.xpu.reset_peak_memory_stats()
g = torch.Generator(device=DEV).manual_seed(a.seed)
with torch.no_grad():
    lat = pipe(prompt_embeds=pe, prompt_attention_mask=pm, negative_prompt_embeds=npe,
               negative_prompt_attention_mask=npm, width=a.width, height=a.height, num_frames=a.frames,
               frame_rate=a.fps, num_inference_steps=a.steps, generator=g, output_type="latent",
               return_dict=False, callback_on_step_end=on_step)
denoise_s = time.time() - T0
torch.save(lat, f"{a.out}/latents.pt")
json.dump(list(CALLS.values()), open(f"{a.out}/calls.json", "w"), indent=1)
log(f"denoise done; peak {gib(torch.xpu.max_memory_allocated()):.1f} GiB; {len(CALLS)} attention call sites")

flush_events()
cfg = dict(vars(a), denoise_wall_s=denoise_s, stream_s=STREAM_S[0], resident_blocks=len(resident),
           attn_ms_total=dict(TIMES), attn_ms_per_step=STEP_MS,
           routed={f"{k_[0]}:{k_[1]}": v_ for k_, v_ in ROUTED.items()},
           sage_info=sage_causal_ocl.info() if a.attn == "sage" else ("sycl_tla_opt int4" if a.attn == "int4" else None))
log("attention ms (whole run): " + ", ".join(f"{k_} {v_:.0f}" for k_, v_ in sorted(TIMES.items())))
log("routed calls: " + str(cfg["routed"]))
json.dump(cfg, open(f"{a.out}/run.json", "w"), indent=1)

if not a.no_decode:
    # free the transformer before the VAE decode
    pipe.transformer = None
    del tr
    torch.xpu.empty_cache()
    from diffusers.utils import encode_video
    video_lat, audio_lat = lat
    with torch.no_grad():
        video = pipe.vae.decode(video_lat.to(DEV, pipe.vae.dtype), None, return_dict=False)[0]
        video = pipe.video_processor.postprocess_video(video, output_type="np")
        mel = pipe.audio_vae.decode(audio_lat.to(DEV, pipe.audio_vae.dtype), return_dict=False)[0]
        audio = pipe.vocoder(mel)
    import numpy as np
    frames = (np.clip(video[0], 0, 1) * 255).round().astype(np.uint8)
    np.save(f"{a.out}/frames_u8.npy", frames)
    encode_video(frames, fps=a.fps, audio=audio[0].float().cpu(),
                 audio_sample_rate=pipe.vocoder.config.output_sampling_rate, output_path=f"{a.out}/video.mp4")
    log(f"decoded -> {a.out}/video.mp4; peak {gib(torch.xpu.max_memory_allocated()):.1f} GiB")
log("done")
