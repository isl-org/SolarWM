#!/usr/bin/env bash
# Three-arm benchmark campaign: baseline vs SYCL Sage vs OpenCL Sage, Qwen3-Omni and Qwen3-VL.
# One GPU job at a time, each through rss_guard. Steps whose output is complete are skipped by the
# harnesses themselves (resumable by tag), so the script can be re-run after an interruption.
#   setsid nohup scripts/run_ocl_campaign.sh >> logs/ocl_campaign.log 2>&1 < /dev/null &
cd /home/gta/omni_bench
G="scripts/rss_guard.sh 24"
# a step that exited 0 leaves logs/<name>.done and is skipped on a re-run
step() {
  local name=$1; shift
  [[ -f logs/$name.done ]] && { echo "=== skip $name (done)"; return; }
  echo "=== $(date '+%F %T') START $name"
  $G logs/$name.log -- ./env.sh "$@" > /dev/null 2>&1; local rc=$?
  echo "=== $(date '+%F %T') END $name exit=$rc"
  [[ $rc == 0 ]] && touch logs/$name.done
}

# 1. standalone kernels (Omni thinker shape vs SDPA, VL chunk shape vs flash), ~10 min
step ocl_bench_three python kernel/bench_three.py --json logs/bench_three.json
# 2. Qwen3-Omni speed vs context length: 12 prompts (one per RULER task) per length, ~1 h
step ocl_omni_e2e python scripts/bench_ruler.py --lengths 8192 16384 32768 63488 --per-task 1 \
    --arms sdpa sage sage_ocl --tag ocl_e2e
# 3. Qwen3-VL needle ramp 64K / 128K / 256K, ~30 min
step ocl_vl_ramp python vl8b/mem_ramp.py --lengths 65536 131072 262144 --arms flash sage sage_ocl \
    --json logs/vl_ramp_ocl.jsonl
# 4. Qwen3-Omni RULER at 64K, the four tasks most sensitive to Q*K^T error, 15 per task, ~1.7 h
step ocl_omni_ruler64k python scripts/bench_ruler.py --lengths 63488 --per-task 15 \
    --tasks cwe qa_2 niah_multivalue niah_multiquery --arms sdpa sage sage_ocl --tag ocl_sweep64k
# 5. Qwen3-VL RULER 64K / 128K / 256K, same four tasks, ~6.5 h
step ocl_vl_ruler64k python vl8b/bench_ruler_vl.py --lengths 63488 --per-task 10 --arms flash sage sage_ocl --tag ocl_rvl64k
step ocl_vl_ruler128k python vl8b/bench_ruler_vl.py --lengths 129024 --per-task 10 --arms flash sage sage_ocl --tag ocl_rvl128k
step ocl_vl_ruler256k python vl8b/bench_ruler_vl.py --lengths 260096 --per-task 3 --arms flash sage sage_ocl --tag ocl_rvl256k
echo "=== $(date '+%F %T') CAMPAIGN DONE"
