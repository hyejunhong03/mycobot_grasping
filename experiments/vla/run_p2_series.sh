#!/usr/bin/env bash
# P2-2: recovery-episode cache + training on C(46) + D200 + P200, then the P2 evaluation (resumable).
#   bash experiments/vla/run_p2_series.sh            # cache (if needed) + DP_s42 DP_s43 DP_s44, then nudge probe + V
#   bash experiments/vla/run_p2_series.sh DP_s42     # only the named variants (no evaluation)
set -eo pipefail
cd "$(dirname "$0")/../.."
export OPENBLAS_NUM_THREADS=4 OMP_NUM_THREADS=4 MKL_NUM_THREADS=4 HF_HUB_OFFLINE=1 CUBLAS_WORKSPACE_CONFIG=:4096:8 E_CONFIG=configs/vla/p2_series.yaml
base=experiments/vla/artifacts/p2_series_20261127; pc=experiments/vla/artifacts/p2_collect_20261127; mkdir -p "$base/logs"
exec 9>"$base/runner.lock"; flock -n 9 || { echo 'p2_series already running'; exit 1; }
names=("$@"); evaluate=0; [ "${#names[@]}" -eq 0 ] && { names=(DP_s42 DP_s43 DP_s44); evaluate=1; }
if [ ! -f $pc/cache/features.pt ]; then
  python3 -u experiments/vla/p2_cache.py rephase 2>&1 | tee -a "$base/logs/cache.log" | grep -v '^rephased'
  python3 -u experiments/vla/p2_cache.py cache 2>&1 | tee -a "$base/logs/cache.log" | grep -E 'COMPLETE|Error|error' || true
  test -f $pc/cache/features.pt || { echo 'cache failed; see logs/cache.log'; exit 1; }
fi
for n in "${names[@]}"; do
  python3 -u experiments/vla/d_train.py "$n" 2>&1 | grep -v Warning | tee -a "$base/logs/$n.log"
done
echo "trained: ${names[*]}"
if [ "$evaluate" = 1 ]; then
  m=(DP_s42_ema DP_s43_ema DP_s44_ema)
  bash experiments/vla/run_p_nudge.sh "${m[@]}"
  bash experiments/vla/run_p_eval.sh e4 V "${m[@]}" --variant k16_delay --delay-max 0.2
  echo "P2 evaluation done"
fi
