#!/usr/bin/env bash
# Run from a clean checkout. Stop sampling on the target number of natural errors.
set -euo pipefail
: "${OLD:?v1 output root}" "${S9:?Stage 9 data}" "${S10:?fresh Stage 10 data}" "${REV:?pinned REVIS}" "${PY:?Python executable}"
export OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=2
mkdir -p "$S10"
exec 9>"$S10/.lock"
flock -n 9
test -z "$(git status --porcelain)"
pool=(--old "$OLD" --previous "$S9" --revis "$REV" --output "$S10")
if [[ ! -s "$S10/pool.json" ]]; then
  "$PY" -u scripts/stage10_pool.py "${pool[@]}"
fi
read -r blocks target < <("$PY" -c 'import json; c=json.load(open("configs/stage10.json")); print(c["blocks"], c["target_unsupported"])')
for ((i=1; i<=blocks; ++i)); do
  date -Is
  if [[ ! -s "$S10/$i/data.json" ]]; then
    "$PY" -u scripts/stage10_pool.py "${pool[@]}" --block "$i"
  fi
  if [[ ! -s "$S10/$i/coverage.json" ]]; then
    "$PY" -u scripts/stage10_features.py --old "$OLD" --root "$S10" --block "$i"
  fi
  cmd=("$PY" -u scripts/stage10_evaluate.py --root "$S10" --block "$i")
  count=$("${cmd[@]}" --mode count)
  [[ "$count" =~ ^[0-9]+$ ]]
  echo "Completed block $i with $count cumulative natural validation errors"
  if (( count >= target || i == blocks )); then
    "${cmd[@]}" --mode lock
    "${cmd[@]}" --mode evaluate --source "$OLD/stage2-coco-llava" --revis "$REV"
    break
  fi
done
date -Is
