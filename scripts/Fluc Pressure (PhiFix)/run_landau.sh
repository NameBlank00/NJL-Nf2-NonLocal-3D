#!/bin/bash
# Continuous (no cool-down) Phi-fix rerun of the PressureWithLandau files, states 5 6 2 3,
# on the same grid as the plain plots: crossover 100-260 (all saved T), T<100,
# 260-300 every 10 MeV, 300-500 every 20 MeV. Each stage resumes where it stopped.
cd "$(dirname "$0")"
[ -n "$1" ] && while kill -0 "$1" 2>/dev/null; do sleep 5; done   # wait for a running batch
stage() { echo "### $(date +%T) stage: T $1-$2 step ${3:-all}"; TMIN=$1 TMAX=$2 TSTEP=$3 LANDAU_ONLY=1 bash run_monitored.sh 900; }
stage 100 260
stage 0 99
stage 255 295 10
stage 301 500 20
echo "### $(date +%T) all Landau stages done"
