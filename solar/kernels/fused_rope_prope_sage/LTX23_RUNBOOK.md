# LTX-2.3 + SageAttention (INT8 OpenCL / INT4 SYCL) on Arc Pro B70: runbook

Use this to restart or reproduce the LTX-2.3 work. Start a new session in this directory with:
*"Read LTX23_RUNBOOK.md and continue the LTX-2.3 Sage work."*
Companion runbooks: `QWEN3_OMNI_RUNBOOK.md` (kernel design, machine constraints), `QWEN3_VL_256K_RUNBOOK.md`,
`Sage_OpenCL/README.md` (the OpenCL kernel).

## 1. Goal and decisions

The OpenVINO team wants our SageAttention in **LTX-2.3** (`diffusers/LTX-2.3-Diffusers`; released in OpenVINO
GenAI 2026.5.0, exported by optimum-intel with attention fused into one SDPA op that the GPU plugin runs with
OpenCL kernels). Two kernels are handed over and the OpenVINO team decides which trade-off it wants:

- **INT8** — `Sage_OpenCL/sage_causal.cl` (INT8 Q·Kᵀ, bf16/fp16 P·V), through the PyTorch launcher in
  `Sage_OpenCL/torch_ext/`. Reproduces the SDPA video within run-to-run noise. Build option for LTX:
  `-DSAGE_WG_SYNC_MIN_KV=8192`.
- **INT4** — `sycl_tla_opt.sycl` (SageAttention2: INT4 Q·Kᵀ with Q and K smoothing). About 12% faster on
  attention than INT8, but changes the generated video well beyond run-to-run noise.

Both are used only on video self-attention (`attn1`) and text cross-attention (`attn2`); the four audio
attention sites stay on SDPA (both kernels are slower there). The `attn2` mask is always all-visible (the
connectors fill prompt padding with learned registers), so no mask support is needed.

## 2. Where everything lives

| What | Path |
|---|---|
| OpenCL kernel, its PyTorch launcher (module `sage_causal_ocl`, same API as `sage_causal`) | `Sage_OpenCL/sage_causal.cl`, `Sage_OpenCL/torch_ext/{sage_causal_ocl.cpp,build_torch.sh}` |
| INT4 kernel | `sycl_tla_opt.sycl` |
| LTX scripts (version-controlled copy) | `ltx23/` (this folder); run copies live in `/home/gta/omni_bench/ltx/` |
| Kernel tools for LTX shapes | `ltx23/kernel_tools/` → `/home/gta/omni_bench/kernel/` |
| Key results (JSON, run configs, frame grid) | `ltx23/results/` |
| Workspace (not version-controlled): builds, captures, videos, logs | `/home/gta/omni_bench/` (`kernel/build_*`, `act_capture_ltx/`, `ltx_runs/`, `logs/`) |
| Model | HF cache `diffusers/LTX-2.3-Diffusers` (95 GiB: transformer 36, Gemma-3 text encoder 46, connectors 12) |
| Python envs | `~/omni_env` (torch 2.14.1+xpu, transformers 5.22.1, diffusers 0.43.0); `~/ov_env` (OpenVINO 2026.4) |
| OpenVINO source fork with a prior custom GPU kernel (template for the plugin work) | `~/openvino_ternary_support` (2026.4 base, Release build) |
| OpenCL arm in the Qwen harnesses (`sage_ocl`) and its results | `qwen3_omni/scripts/{sage_attention.py,bench_ruler.py,run_ocl_campaign.sh,summarize_three_arms.py}`, `qwen3_vl/vl_attention.py`, `qwen3_omni/results/opencl/` |

## 3. Setup (from a fresh machine)

Machine rules from `QWEN3_OMNI_RUNBOOK.md` section 5 apply (30 GB RAM, 32 GB VRAM, VRAM overflow spills to host
RAM and triggers the global OOM killer): every GPU job through `scripts/rss_guard.sh`, one GPU job at a time.
**LTX runs use `rss_guard.sh 200`**: the weights are memory-mapped, so process RSS counts ~80 GB of reclaimable
file pages; the guard's MemAvailable < 4 GB kill still protects the host.

```bash
R=/home/gta/SolarWM/solar/kernels/fused_rope_prope_sage
# workspace copies of the scripts
mkdir -p ~/omni_bench/ltx ~/omni_bench/kernel
cp $R/ltx23/*.py $R/ltx23/*.sh ~/omni_bench/ltx/ && cp $R/ltx23/kernel_tools/*.py ~/omni_bench/kernel/
# model (~10 min at ~150 MB/s) and diffusers
~/omni_env/bin/hf download diffusers/LTX-2.3-Diffusers --max-workers 8
~/omni_env/bin/pip install diffusers==0.43.0
# kernels (CUTLASS_DIR / build.sh as in QWEN3_OMNI_RUNBOOK.md section 6.2)
export CUTLASS_DIR=/home/gta/sycl_tla_opt/third_party/sycl-tla-v0.8 PY=$HOME/omni_env/bin/python
cd ~/omni_bench/kernel
bash build.sh $PWD/build      $R/sage_causal.sycl  sage_causal     # INT8 SYCL (reference)
bash build.sh $PWD/build_flash $R/flash_causal.sycl flash_causal
bash build.sh $PWD/build_tla   $R/sycl_tla_opt.sycl sycl_tla_opt   # INT4
bash $R/Sage_OpenCL/torch_ext/build_torch.sh $PWD/build_ocl sage_causal_ocl   # INT8 OpenCL (embeds the .cl)
# correctness gate: 0 differing bits vs SYCL in the exact build, then the default build within ~6e-5 rel-L2
SAGE_OCL_OPTIONS="-DSAGE_FMA_SCORE=0 -DSAGE_MAX_SKIP=0" ../env.sh python test_ocl_vs_sycl.py --exact --ocl build_ocl/sage_causal_ocl.so
```

## 4. Running LTX-2.3 on one B70

`ltx/capture_ltx23.py` runs the Diffusers `LTX2Pipeline` in PyTorch: the Gemma-3 text encoder in bf16 first
(~24 GB, then freed), then the 22B transformer with `--resident` blocks on the GPU and the rest streamed from the
safetensors shards per block (35 GiB bf16 does not fit 32 GB). 768x512x121, 30 steps: ~9 min, peak 23.9 GiB;
the wall time is dominated by weight streaming, so attention speed is measured with XPU events per site.

```bash
cd /home/gta/omni_bench
# video A/B: --attn sdpa | sage (INT8 OpenCL) | int4 (sycl_tla_opt); writes video.mp4, frames_u8.npy, latents, run.json
scripts/rss_guard.sh 200 logs/ltx_ab_sage.log -- ./env.sh python ltx/capture_ltx23.py \
    --out $PWD/ltx_runs/cat_768x512_sage --attn sage --layers --resident 16
./env.sh python ltx/compare_runs.py ltx_runs/cat_768x512_sdpa ltx_runs/cat_768x512_sage ltx_runs/cat_768x512_int4 --png grid.png
# capture real attention inputs (default: attn1 at 7 blocks x 5 steps); --capture-sites for other sites
scripts/rss_guard.sh 200 logs/ltx_capture.log -- ./env.sh python ltx/capture_ltx23.py --out $PWD/act_capture_ltx/cat_768x512 --resident 16
```

Resolution: `--width/--height` (video tokens = (frames/8+1)·(W/32)·(H/32): 6,144 / 13,376 / 32,640 for
768x512 / 1216x704 / 1920x1088 at 121 frames). Use `--resident 12` at 1216x704 and `--resident 8` at 1920x1088.

## 5. Results

### 5.1 Video A/B (768x512x121, 30 steps, seed 0, cat prompt; `ltx23/results/run_768x512_*`, `frames_sdpa_int8_int4.png`)

| run | attention (XPU events) | vs torch SDPA | final-latent rel-L2 vs SDPA | PSNR mean / min | SSIM mean |
|---|---|---|---|---|---|
| SDPA | 47.1 s | 1.00× | – | – | – |
| second SDPA run (noise floor) | – | – | 0.089 | – | – |
| INT8 Sage (OpenCL) | 32.7 s | 1.44× | 0.083 | 32.3 / 30.5 dB | 0.979 |
| INT4 (`sycl_tla_opt`) | 29.2 s | 1.61× | 0.226 | 23.6 / 22.8 dB | 0.882 |

LTX on XPU is not bit-reproducible run to run. INT8 is within that noise and visually identical. INT4 output is
sharp and artifact-free but the composition shifts (cat pose and framing).

### 5.2 Accuracy on real activations (attn1, 7 blocks x 5 steps; `ltx_accuracy.json`, `emulate_ltx_int4.json`)

| kernel / scheme | rel-L2 vs fp32, mean / max | worst head cosine |
|---|---|---|
| INT8 (SYCL and OpenCL identical) | 0.0057 / 0.0103 | 0.9996 |
| INT4 `sycl_tla_opt` (Q+K smoothing) | 0.083 / 0.147 | 0.927 |
| INT4 + Hadamard + Q smoothing (emulated) | 0.059 / 0.092 | 0.979 |
| INT4 + Hadamard + Q smoothing + per-32-channel scales (emulated) | 0.048 / 0.075 | 0.985 |

No block or step brings INT4 close to INT8; the error grows with depth. The INT4 fixes would cost most of
INT4's 5–14% speed margin (the attention loop is vector-issue bound).

### 5.3 Per-shape speed vs OpenVINO's GPU SDPA (fp16; `ov_shapes.json`, `ours_shapes.json`)

OpenVINO 2026.4 selects `ocl::sdpa::opt` (89–99 TFLOPS). With [B,S,H,D] inputs (as traced from Diffusers) it
adds a separate permute kernel; our kernels read [B,S,H,D] directly. INT8 speedup over the SDPA kernel alone:

| site | B | 768x512 | 1216x704 | 1920x1088 |
|---|---|---|---|---|
| attn1 video self (D=128) | 2 / 1 | 1.27× / 1.22× | 1.16× / 1.16× | 1.28× / 1.21× |
| attn2 text cross (Skv 1024) | 2 / 1 | 1.10× / 1.11× | 1.06× / 1.08× | 1.05× / 1.05× |
| audio sites (D=64, 126 tokens) | – | 0.10–0.73× (keep on SDPA) | | |

Theoretical per-step end-to-end speedup in OpenVINO (`e2e_estimate.py`: measured attention + FLOP model of the
linear layers at 80–140 TFLOPS): 1.03× (768x512), 1.04× (1216x704), 1.11× (1920x1088); 1.07 / 1.07 / 1.13× if
the export really contains the permutes.

### 5.4 INT8 tuning for LTX (`tune_ltx_{1,2}.json`)

Defaults are near-optimal. `-DSAGE_WG_SYNC_MIN_KV=8192` gives +3.2% at 6K (B=1) and +2% (B=2), neutral at 13K
and 33K. A 64-key tile at D=128 is 24% slower (spills); max-skip is worth 2–3% on real LTX data. Stage split at
6K: attention loop 92%, Q+K quantisation 8%; for text cross-attention Q quantisation is 19% (fusing it into the
attention prologue is the next kernel win). INT8 P·V is accurate with per-(row, 32-key tile) P scales (rel-L2
0.008) but adds ~250 vector instructions per tile.

## 6. In progress: per-shape table with INT4 and drift vs OpenVINO

Target: one table per LTX-2.3 attention shape with OpenVINO SDPA / INT8 / INT4 times and the accuracy drift of
INT8 and INT4 against OpenVINO's own SDPA output on real activations (all fp16). Done so far: OpenVINO and INT8
timings (`ov_shapes.json`, `ours_shapes.json`) and the drift at 768x512 (`drift_vs_ov_768.json`):

| site (768x512) | OpenVINO vs fp32 | INT8 drift vs OpenVINO (rel-L2 mean / max) | INT4 drift vs OpenVINO |
|---|---|---|---|
| attn1 video self | 0.0002 | 0.0051 / 0.0077 | 0.0810 / 0.1222 |
| attn2 text cross | 0.0003 | 0.0089 / 0.0235 | 0.0787 / 0.1809 |
| audio_attn1 | 0.0002 | 0.0030 / 0.0054 | 0.0425 / 0.0608 |
| audio_attn2 | 0.0003 | 0.0091 / 0.0149 | 0.0860 / 0.1437 |
| audio_to_video | 0.0002 | 0.0022 / 0.0030 | 0.0164 / 0.0275 |
| video_to_audio | 0.0002 | 0.0042 / 0.0063 | 0.0598 / 0.0880 |

Remaining: captures at 1216x704 and 1920x1088, INT4 timings, the drift pass on all captures, and the merged table.
`ltx23/run_captures.sh` (captures, ~1 h) and `ltx23/finish_table.sh` (waits for `logs/caps.status` = done, then
runs the rest) do all of it; the result is `logs/ltx_perf_accuracy_table.md`. To check or resume:

```bash
cd /home/gta/omni_bench
cat logs/caps.status logs/finish_table.status          # "done" / "finished ..." when complete
ls act_capture_ltx/sites_*/                             # 54 captures at 768x512, 36 at the other two resolutions
# resume from scratch (each script is safe to re-run; the captures overwrite their directory):
rm -f logs/caps.status; setsid nohup bash ltx/run_captures.sh > /dev/null 2>&1 < /dev/null &
setsid nohup bash ltx/finish_table.sh > logs/finish_table.out 2>&1 < /dev/null &
```

Step by step instead (one GPU job at a time):

```bash
D="act_capture_ltx/sites_768x512 act_capture_ltx/sites_1216x704 act_capture_ltx/sites_1920x1088"
scripts/rss_guard.sh 24 logs/drift_ov.log   -- ~/ov_env/bin/python ltx/drift_vs_ov.py ov $D      # OpenVINO outputs (.ov_rows.npy)
scripts/rss_guard.sh 24 logs/drift_ours.log -- ./env.sh python ltx/drift_vs_ov.py ours $D --json logs/drift_vs_ov.json
scripts/rss_guard.sh 24 logs/int4_shapes.log -- ./env.sh python ltx/ov_vs_ours.py int4 logs/int4_shapes.json
python3 ltx/ov_vs_ours.py table logs/ov_shapes.json logs/ours_shapes.json logs/int4_shapes.json logs/drift_vs_ov.json
```

After it finishes, copy `logs/{drift_vs_ov.json,int4_shapes.json,ltx_perf_accuracy_table.md}` into
`ltx23/results/` and put the table in this section.

## 7. Next steps

1. **Hand-over package for the OpenVINO team:** the table from section 6, the A/B videos and frame grid (5.1),
   and both kernels with the PyTorch launcher.
2. **OpenVINO GPU plugin integration** (if they want it built here): a new SDPA implementation in
   `src/plugins/intel_gpu/src/graph/impls/ocl_v2/sdpa/`, registered in `registry/sdpa_impls.cpp` ahead of
   `SDPAOpt` and selected only for non-causal, no-mask (or all-zero mask), D=64/128, fp16/bf16 calls; four stages
   with internal buffers; [B,H,S,D] and transposed layouts through strides. Estimates: plugin prototype 3–4 days,
   LTX-2.3 end to end in OpenVINO 3–5 days (the optimum-intel export needs ~44 GB host RAM: use a bigger machine
   or a pre-exported IR; INT8/INT4 weights to fit 32 GB VRAM), upstream PR 1–2 weeks.
3. **Kernel:** fuse Q quantisation into the attention prologue (~3% on self-attention, ~15% on text
   cross-attention); profile the fp16 path, which is 7–10% slower than bf16 (not the max-skip threshold).
