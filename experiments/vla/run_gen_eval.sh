#!/usr/bin/env bash
# Generalisation evaluation in the order of the 2026-11-20 plan:
# 1 S1/S2 (K8,K16) -> 2 unseen cube positions (K8,K16) -> 3 initial-pose perturbations (K8,K16)
# -> 4 TE+K2 on the same perturbations and unseen positions. One Gazebo session per step/variant.
set -eo pipefail
cd "$(dirname "$0")/../.."
source /opt/ros/humble/setup.bash
source install/local_setup.bash
export ROS_DOMAIN_ID=121 ROS_LOCALHOST_ONLY=1 GAZEBO_MASTER_URI=http://127.0.0.1:11355
export OPENBLAS_NUM_THREADS=2 OMP_NUM_THREADS=2 MKL_NUM_THREADS=2 HF_HUB_OFFLINE=1 CUBLAS_WORKSPACE_CONFIG=:4096:8
base=experiments/vla/artifacts/gen_eval_20261120; mkdir -p "$base"
run() { tag=$1; shift
  [ -f "$base/done_$tag" ] && { echo "SKIP $tag"; return; }
  echo "STEP $tag start $(date +%T)"
  python3 -u experiments/vla/b_sim_session.py --log "$base/logs/${tag}_gazebo.log" \
    python3 -u experiments/vla/gen_eval.py "$@" > "$base/logs/${tag}_evaluation.log" 2>&1
  touch "$base/done_$tag"; echo "STEP $tag done $(date +%T)"; }
mkdir -p "$base/logs"
run 1_k8_scenes   --variant k8  --k 8  --set scenes
run 1_k16_scenes  --variant k16 --k 16 --set scenes
run 2_k8_unseen   --variant k8  --k 8  --set unseen
run 2_k16_unseen  --variant k16 --k 16 --set unseen
run 3_k8_perturb  --variant k8  --k 8  --set perturb
run 3_k16_perturb --variant k16 --k 16 --set perturb
run 4_te_perturb  --variant te_k2 --k 2 --te --set perturb
run 4_te_unseen   --variant te_k2 --k 2 --te --set unseen
echo ALL_DONE
