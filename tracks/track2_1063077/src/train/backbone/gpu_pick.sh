#!/bin/bash
# Print one local GPU (0-5) that may take another of OUR processes right now, or nothing.
# Rule (user 2026-10-26): a GPU with any foreign process takes at most 1 of ours and only with >= 6 GB free; otherwise at most 3 of ours.
# "ours" = processes of THIS project: working directory or arguments inside track2_jm (2026-11-11: other projects, e.g.
# jm_track1_lb, also use the ni26_track2 env and count as foreign).
# 2026-11-11 (user: use the other GPUs too): among the eligible GPUs pick the one with the FEWEST of ours, then the most
# free memory, so work spreads over the GPUs instead of filling GPU 0 first.
# 2026-11-11 (user): GPUs 4 and 5 may be used too (46 GB each); GPUs 1-3 (idle foreign process) take one of ours each.
# optional arg: comma list of allowed GPU indices (default 0-5 = local 127).
# 2026-11-12 user: 127 all GPUs (0-5); 131 GPUs 0-3, 1 per GPU if memory allows; 42 GPUs 4,5,6,7; 29 GPUs 1-6, ONE process per GPU.
#   local:  bash gpu_pick.sh            131: MAX_OURS=1 bash gpu_pick.sh 0,1,2,3
#   42:     bash gpu_pick.sh 4,5,6,7    29:  MAX_OURS=1 bash gpu_pick.sh 1,2,3,4,5,6
# env MAX_OURS (default 3) = max of ours on a GPU without foreign processes; MIN_FREE (default 6000 MB) for foreign GPUs.
ALLOW=",${1:-0,1,2,3,4,5},"
declare -A ours foreign pend idx_of
while IFS=, read -r idx bus; do idx_of[$(echo $bus)]=$(echo $idx); done < <(nvidia-smi --query-gpu=index,gpu_bus_id --format=csv,noheader)
while IFS=, read -r bus pid; do
  bus=$(echo $bus); pid=$(echo $pid); args=$(ps -o args= -p $pid 2>/dev/null); cwd=$(readlink /proc/$pid/cwd 2>/dev/null)
  if [[ "$args" == *track2_jm* || "$cwd" == *EEG_Challenge_2026/track2_jm* ]]; then ours[$bus]=$(( ${ours[$bus]:-0} + 1 )); else foreign[$bus]=1; fi
done < <(nvidia-smi --query-compute-apps=gpu_bus_id,pid --format=csv,noheader)
# 2026-11-12: also count OUR processes that were given a GPU (CUDA_VISIBLE_DEVICES=<one index>) but have not opened it yet
# (CPU set-up phase), so that back-to-back launches do not all land on the same GPU. ours = max(visible on GPU, assigned).
for pid in $(pgrep -u "$(id -un)" python); do
  cwd=$(readlink /proc/$pid/cwd 2>/dev/null); args=$(ps -o args= -p $pid 2>/dev/null)
  [[ "$args" == *track2_jm* || "$cwd" == *EEG_Challenge_2026/track2_jm* ]] || continue
  g=$(tr '\0' '\n' < /proc/$pid/environ 2>/dev/null | sed -n 's/^CUDA_VISIBLE_DEVICES=//p')
  [[ "$g" =~ ^[0-9]+$ ]] && pend[$g]=$(( ${pend[$g]:-0} + 1 ))
done
best=""; bn=99; bf=0
while IFS=, read -r idx bus free; do
  idx=$(echo $idx); bus=$(echo $bus); free=$(echo $free | tr -dc 0-9); [[ "$ALLOW" != *",$idx,"* ]] && continue
  n=${ours[$bus]:-0}; [ ${pend[$idx]:-0} -gt $n ] && n=${pend[$idx]}
  if [ -n "${foreign[$bus]}" ]; then ok=$([ $n -lt 1 ] && [ $free -ge ${MIN_FREE:-6000} ] && echo 1)
  else ok=$([ $n -lt ${MAX_OURS:-3} ] && [ $free -ge 4000 ] && echo 1); fi
  [ -z "$ok" ] && continue
  if [ $n -lt $bn ] || { [ $n -eq $bn ] && [ $free -gt $bf ]; }; then best=$idx; bn=$n; bf=$free; fi
done < <(nvidia-smi --query-gpu=index,gpu_bus_id,memory.free --format=csv,noheader,nounits)
[ -n "$best" ] && echo $best
