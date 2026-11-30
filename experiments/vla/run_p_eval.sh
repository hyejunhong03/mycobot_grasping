#!/usr/bin/env bash
# P0 protocol evaluation (resumable; finished positions are skipped).
#   bash experiments/vla/run_p_eval.sh e4 V [E4_s42 ...]        # learned policies, one Gazebo per model
#   bash experiments/vla/run_p_eval.sh modular V                 # CLIP ridge -> IK Teacher, one Gazebo per position
#   bash experiments/vla/run_p_eval.sh all V                     # e4 then modular
#   bash experiments/vla/run_p_eval.sh e4 V D200_s42 D200_s42_ema # P1 models (d_series final / EMA checkpoint)
#   bash experiments/vla/run_p_eval.sh modular V D200            # modular baseline refit on C + D200
#   extra args after the names go to p_eval.py (e.g. --ids V00 V01); T needs --final-test
set -eo pipefail
cd "$(dirname "$0")/../.."
source /opt/ros/humble/setup.bash
source install/local_setup.bash
export ROS_DOMAIN_ID=121 ROS_LOCALHOST_ONLY=1 GAZEBO_MASTER_URI=http://127.0.0.1:11355
export OPENBLAS_NUM_THREADS=4 OMP_NUM_THREADS=4 MKL_NUM_THREADS=4 HF_HUB_OFFLINE=1 CUBLAS_WORKSPACE_CONFIG=:4096:8
base=experiments/vla/artifacts/protocol_20261125
e4=experiments/vla/artifacts/e4_combined_20261124/models
ds=experiments/vla/artifacts/d_series_20261126/models
ps=experiments/vla/artifacts/p2_series_20261127/models
mode=${1:?mode e4|modular|all}; set_=${2:?set V|T}; shift 2
names=(); while [ "$#" -gt 0 ] && [[ "$1" != --* ]]; do names+=("$1"); shift; done
[ "${#names[@]}" -eq 0 ] && names=(E4_s42 E4_s43 E4_s44)
mkdir -p "$base/logs/eval_$set_"
exec 9>"$base/eval.lock"; flock -n 9 || { echo 'Protocol evaluation already running'; exit 1; }
exec 8>experiments/vla/artifacts/p3_bundle_20261119/runner.lock; flock -n 8 || { echo 'Another simulation is active'; exit 1; }
learned() {
  for name in "${names[@]}"; do
    case "$name" in
      E4_*) ck="$e4/$name/step_24000.pt" ;;
      DP_*_ema) d="$ps/${name%_ema}"; ck="$d/$(python3 -c "import json;print(json.load(open('$d/complete.json'))['final_ema'])")" ;;
      DP_*) d="$ps/$name"; ck="$d/$(python3 -c "import json;print(json.load(open('$d/complete.json'))['final'])")" ;;
      D*_ema) d="$ds/${name%_ema}"; ck="$d/$(python3 -c "import json;print(json.load(open('$d/complete.json'))['final_ema'])")" ;;
      D*) d="$ds/$name"; ck="$d/$(python3 -c "import json;print(json.load(open('$d/complete.json'))['final'])")" ;;
      *) echo "unknown model $name"; exit 1 ;;
    esac
    test -f "$ck" || { echo "missing $ck"; exit 1; }
    python3 -u experiments/vla/b_sim_session.py --log "$base/logs/eval_$set_/${name}_gazebo.log" \
      python3 -u experiments/vla/p_eval.py --set "$set_" --models "$name=$ck" "$@" 2>&1 | tee -a "$base/logs/eval_$set_/${name}.log"
  done
}
modular() {
  extra=(); [ "$set_" = T ] && extra=(--final-test)
  data=${names[0]:-C}; [ "$data" = E4_s42 ] && data=C; dir=modular; [ "$data" != C ] && dir=modular_$data; extra+=(--data "$data")
  test -f "$base/$dir/ridge.npz" || python3 experiments/vla/modular_baseline.py fit --data "$data"
  test -f "$base/eval/$set_/$dir/predictions.json" || python3 experiments/vla/modular_baseline.py predict --set "$set_" "${extra[@]}"
  python3 -u experiments/vla/modular_baseline.py run --set "$set_" "${extra[@]}" 2>&1 | tee -a "$base/logs/eval_$set_/$dir.log"
}
case "$mode" in
  e4) learned "$@" ;;
  modular) modular ;;
  all) learned "$@"; modular ;;
  *) echo 'Usage: run_p_eval.sh e4|modular|all V|T [names] [p_eval args]'; exit 2 ;;
esac
