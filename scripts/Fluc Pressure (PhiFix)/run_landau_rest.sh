#!/bin/bash
# Remaining Landau stages after the crossover: T<100, then 300-500 every 20 MeV.
# 260-300 is left out on purpose: only filled later if the 300-500 curves show a gap.
cd "$(dirname "$0")"
[ -n "$1" ] && while kill -0 "$1" 2>/dev/null; do sleep 5; done   # wait for the crossover stage
stage() { echo "### $(date +%T) stage: T $1-$2 step ${3:-all}"; TMIN=$1 TMAX=$2 TSTEP=$3 LANDAU_ONLY=1 bash run_monitored.sh 900; }
stage 0 99
stage 301 500 20
echo "### $(date +%T) Landau stages done (260-300 not run)"
