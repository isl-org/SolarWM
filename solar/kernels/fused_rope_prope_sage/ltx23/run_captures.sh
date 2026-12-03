cd /home/gta/omni_bench   # copy of SolarWM .../ltx23/run_captures.sh; scripts expected in omni_bench/ltx
C="scripts/rss_guard.sh 200"
$C logs/cap_768_sites.log -- ./env.sh python ltx/capture_ltx23.py --out /home/gta/omni_bench/act_capture_ltx/sites_768x512 \
   --layers 8 24 40 --capture-steps 0 15 29 --capture-sites attn1 attn2 audio_attn1 audio_attn2 audio_to_video_attn video_to_audio_attn \
   --resident 16 --no-decode > /dev/null 2>&1; echo "768 exit=$?" >> logs/caps.status
$C logs/cap_1216.log -- ./env.sh python ltx/capture_ltx23.py --out /home/gta/omni_bench/act_capture_ltx/sites_1216x704 --width 1216 --height 704 \
   --layers 8 24 40 --capture-steps 0 15 29 --capture-sites attn1 attn2 audio_to_video_attn video_to_audio_attn \
   --resident 12 --no-decode > /dev/null 2>&1; echo "1216 exit=$?" >> logs/caps.status
$C logs/cap_1920.log -- ./env.sh python ltx/capture_ltx23.py --out /home/gta/omni_bench/act_capture_ltx/sites_1920x1088 --width 1920 --height 1088 \
   --layers 8 24 40 --capture-steps 0 15 29 --capture-sites attn1 attn2 audio_to_video_attn video_to_audio_attn \
   --resident 8 --no-decode > /dev/null 2>&1; echo "1920 exit=$?" >> logs/caps.status
echo done >> logs/caps.status
