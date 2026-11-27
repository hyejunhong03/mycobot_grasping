#!/usr/bin/env bash
# P1-2: D-collection cache + E4-recipe training on C(46) + D episodes (resumable).
#   bash experiments/vla/run_d_series.sh                 # cache (if needed) + D100_s42 D200_s42 D200_s43 D200_s44
#   bash experiments/vla/run_d_series.sh D100_s42        # only the named variants
set -eo pipefail
cd "$(dirname "$0")/../.."
export OPENBLAS_NUM_THREADS=4 OMP_NUM_THREADS=4 MKL_NUM_THREADS=4 HF_HUB_OFFLINE=1 CUBLAS_WORKSPACE_CONFIG=:4096:8 E_CONFIG=configs/vla/d_series.yaml
base=experiments/vla/artifacts/d_series_20261126; mkdir -p "$base/logs"
exec 9>"$base/runner.lock"; flock -n 9 || { echo 'd_series already running'; exit 1; }
names=("$@"); [ "${#names[@]}" -eq 0 ] && names=(D100_s42 D200_s42 D200_s43 D200_s44)
if [ ! -f experiments/vla/artifacts/d_collect_20261125/cache/features.pt ]; then
  python3 -u experiments/vla/d_cache.py rephase 2>&1 | tee -a "$base/logs/cache.log" | grep -v '^rephased'
  python3 -u experiments/vla/d_cache.py cache 2>&1 | tee -a "$base/logs/cache.log" | grep -E 'COMPLETE|Error|error' || true
  test -f experiments/vla/artifacts/d_collect_20261125/cache/features.pt || { echo 'cache failed; see logs/cache.log'; exit 1; }
fi
for n in "${names[@]}"; do
  python3 -u experiments/vla/d_train.py "$n" 2>&1 | grep -v Warning | tee -a "$base/logs/$n.log"
done
echo "done: ${names[*]}"
