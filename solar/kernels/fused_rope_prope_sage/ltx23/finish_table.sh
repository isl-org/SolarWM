#!/usr/bin/env bash
# Final per-shape table for the OpenVINO team: OpenVINO SDPA vs INT8 Sage vs INT4 SageAttention2 at every LTX-2.3
# attention shape (speed, fp16) plus accuracy drift against OpenVINO's SDPA on real LTX-2.3 activations.
# Needs the captures from run_captures.sh (waits for logs/caps.status to say "done"); one GPU job at a time.
# Output: logs/ltx_perf_accuracy_table.md (+ logs/drift_vs_ov.json, logs/int4_shapes.json).
cd /home/gta/omni_bench
until grep -q done logs/caps.status 2>/dev/null; do sleep 30; done
D="act_capture_ltx/sites_768x512 act_capture_ltx/sites_1216x704 act_capture_ltx/sites_1920x1088"
G="scripts/rss_guard.sh 24"
$G logs/drift_ov.log   -- ~/ov_env/bin/python ltx/drift_vs_ov.py ov $D > /dev/null 2>&1
$G logs/drift_ours.log -- ./env.sh python ltx/drift_vs_ov.py ours $D --json logs/drift_vs_ov.json > /dev/null 2>&1
$G logs/int4_shapes.log -- ./env.sh python ltx/ov_vs_ours.py int4 logs/int4_shapes.json > /dev/null 2>&1
{ echo "# LTX-2.3 attention: OpenVINO SDPA vs INT8 Sage vs INT4 SageAttention2 (fp16, Arc Pro B70)"; echo
  python3 ltx/ov_vs_ours.py table logs/ov_shapes.json logs/ours_shapes.json logs/int4_shapes.json logs/drift_vs_ov.json
  echo; echo "## Drift detail (real activations, 3 blocks x 3 denoising steps per site)"; echo
  grep -A30 "^| resolution" logs/drift_ours.log | grep "^|"; } > logs/ltx_perf_accuracy_table.md
echo "finished $(date -u)" > logs/finish_table.status
