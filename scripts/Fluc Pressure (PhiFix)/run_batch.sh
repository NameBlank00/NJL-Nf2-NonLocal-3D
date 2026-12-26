#!/bin/bash
# One time-limited batch (default T = 100-260 MeV; env TMIN, TMAX, TSTEP override) over a priority list of
# (scheme, Gv, Landau) sets; shares one budget in minutes ($1, default 30).
# Resumable: each PhiFix_Rerun call skips points already written.
cd "$(dirname "$0")/.."
BUDGET=${1:-30}; END=$(( $(date +%s) + 60*BUDGET ))
for SET in "2 1e-06 " "2 1 " "1 1e-06 " "1 1 " "2 1e-06 --Landau" "2 1 --Landau" "1 1e-06 --Landau" "1 1 --Landau"; do
  read S GV L <<< "$SET"
  [ -n "$PLAIN_ONLY" ] && [ -n "$L" ] && continue   # PLAIN_ONLY=1: skip Landau sets
  [ -n "$LANDAU_ONLY" ] && [ -z "$L" ] && continue  # LANDAU_ONLY=1: skip plain sets
  LEFT=$(( (END - $(date +%s)) / 60 )); [ "$LEFT" -lt 1 ] && break
  echo "=== scheme $S Gv $GV ${L:-plain}  (budget left $LEFT min)"
  python PhiFix_Rerun.py --states 5 6 2 3 --scheme "$S" --gv "$GV" $L \
      --Tmin "${TMIN:-100}" --Tmax "${TMAX:-260}" ${TSTEP:+--Tstep "$TSTEP"} --budget "$LEFT" 2>&1 | grep --line-buffered -v -i "warn"
done
