#!/bin/bash
# Run one batch (minutes = $1) with the hardware monitor logging alongside it.
cd "$(dirname "$0")/.."
TAG=$(date +%Y%m%d_%H%M)
bash "Fluc Pressure (PhiFix)/run_batch.sh" "$1" > "Fluc Pressure (PhiFix)/rerun_crossover_$TAG.log" 2>&1 &
B=$!
bash "Fluc Pressure (PhiFix)/monitor.sh" "Fluc Pressure (PhiFix)/monitor_$TAG.csv" $B &
wait $B; wait
