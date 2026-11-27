#!/usr/bin/env bash
# Plan step 4: K16 generalisation re-evaluation of C0/C1 (M3 expanded data), same conditions as gen_eval.
set -eo pipefail
cd "$(dirname "$0")/../.."
source /opt/ros/humble/setup.bash
source install/local_setup.bash
export ROS_DOMAIN_ID=121 ROS_LOCALHOST_ONLY=1 GAZEBO_MASTER_URI=http://127.0.0.1:11355
export OPENBLAS_NUM_THREADS=2 OMP_NUM_THREADS=2 MKL_NUM_THREADS=2 HF_HUB_OFFLINE=1 CUBLAS_WORKSPACE_CONFIG=:4096:8
M=experiments/vla/artifacts/m3_expand_20261123/models; base=experiments/vla/artifacts/gen_eval_20261120; mkdir -p "$base/logs"
run() { tag=$1; shift
  [ -f "$base/done_$tag" ] && { echo "SKIP $tag"; return; }
  echo "STEP $tag start $(date +%T)"
  python3 -u experiments/vla/b_sim_session.py --log "$base/logs/${tag}_gazebo.log" \
    python3 -u experiments/vla/gen_eval.py "$@" > "$base/logs/${tag}_evaluation.log" 2>&1
  touch "$base/done_$tag"; echo "STEP $tag done $(date +%T)"; }
run m3_k16_all --variant k16 --k 16 --models C0=$M/C0/best.pt C1=$M/C1/best.pt --set base scenes unseen perturb
run b1_k16_base --variant k16 --k 16 --models B1 --set base
echo ALL_DONE
