#!/bin/bash
# Log GPU temp/power/clock/throttle + CPU Tctl and package power every 5 s to $1,
# syncing each line to disk so it survives a hard crash. Stops when $2 (a PID) exits.
OUT=$1; PID=$2
echo "time,gpu_C,gpu_W,gpu_MHz,gpu_util,throttle,cpu_Tctl_C,cpu_PPT_W,acpitz_C" > "$OUT"
while kill -0 "$PID" 2>/dev/null; do
  g=$(nvidia-smi --query-gpu=temperature.gpu,power.draw,clocks.sm,utilization.gpu,clocks_throttle_reasons.active --format=csv,noheader,nounits | tr -d ' ')
  s=$(sensors 2>/dev/null)
  t=$(echo "$s" | awk '/Tctl/ {gsub(/[+°C]/,"",$2); print $2}')
  p=$(echo "$s" | awk '/PPT/ {print $2}')
  a=$(( $(cat /sys/class/thermal/thermal_zone0/temp) / 1000 ))
  echo "$(date +%T),$g,$t,$p,$a" >> "$OUT"; sync "$OUT"
  sleep 5
done
