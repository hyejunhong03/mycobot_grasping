#!/usr/bin/env bash
# P2-1 cube-nudge probe (resumable). 8 V positions far from the place position, 4 conditions:
#   early: slide +-25 mm from 1.5 s to 2.0 s after observation-ready
#   late : slide +-15 mm from 3.0 s to 3.5 s
#   descend: slide +-10 mm from 4.0 s to 4.5 s (start of the descent; larger slides push the cube out of
#            the bottom of the wrist image: bottom margin at 4.5 s is 33-61 px, + moves it ~2.5 px/mm down)
#   bash experiments/vla/run_p_nudge.sh D200_s42_ema D200_s43_ema D200_s44_ema     # learned policies
#   bash experiments/vla/run_p_nudge.sh modular                                       # modular baseline (C + D200)
set -eo pipefail
cd "$(dirname "$0")/../.."
IDS=(V01 V18 V14 V03 V05 V10 V16 V11)
CONDS=("nudge_e_p25 25 1.5" "nudge_e_m25 -25 1.5" "nudge_l_p15 15 3.0" "nudge_l_m15 -15 3.0" "nudge_d_p10 10 4.0" "nudge_d_m10 -10 4.0")
for c in "${CONDS[@]}"; do
  read -r variant mm start <<<"$c"
  if [ "$1" = modular ]; then
    source /opt/ros/humble/setup.bash; source install/local_setup.bash
    export ROS_DOMAIN_ID=121 ROS_LOCALHOST_ONLY=1 GAZEBO_MASTER_URI=http://127.0.0.1:11355 HF_HUB_OFFLINE=1
    python3 -u experiments/vla/modular_baseline.py run --set V --data D200 --variant "$variant" --nudge-mm "$mm" --nudge-start "$start" --nudge-duration 0.5 --ids "${IDS[@]}"
  else
    bash experiments/vla/run_p_eval.sh e4 V "$@" --variant "$variant" --delay-max 0.2 --nudge-mm "$mm" --nudge-start "$start" --nudge-duration 0.5 --ids "${IDS[@]}"
  fi
done
