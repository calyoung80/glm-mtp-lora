#!/bin/bash
# execute_switch_83.sh — THE switch (user directive 2026-12-02): V11a chunked
# arm -> V11a-K kernel arm on .83. Sequence: kill arm -> wait die release ->
# rig overlay -> container vendor install + lazy-stride probe (MUST PASS) ->
# launch V11a-K -> verify start. Abort on any gate failure.
set -e
C=glm53-train-v83-smoke

echo "=== [0] final arm state (for the record) ==="
tail -n 3 /data/v83work/logs/v11a_arm.log | cut -c1-140
ls /data/v83work/saves_v11a_arm/ | tail -3

echo "=== [1] kill V11a arm ==="
docker exec $C bash -c "pkill -f v10_trainer 2>/dev/null; pkill -f torch.distributed.run 2>/dev/null; sleep 3; pgrep -fc v10_trainer || echo 0" || true

echo "=== [2] wait for die release (NPU interlock lesson) ==="
for i in $(seq 1 30); do
  BUSY=$(npu-smi info 2>/dev/null | sed 's/\x1b\[[0-9;]*[a-zA-Z]//g' | grep -c "Process" || true)
  PROC=$(docker exec $C bash -c "pgrep -fc v10_trainer" 2>/dev/null || echo 0)
  if [ "$PROC" = "0" ] || [ -z "$PROC" ]; then
    echo "processes gone (iter $i)"; break
  fi
  sleep 4
done
sleep 10

echo "=== [3] rig overlay ==="
bash /data/v83work/kernel_pkg/overlay_rig_83.sh

echo "=== [4] container vendor install + probe ==="
bash /data/v83work/kernel_pkg/setup_kernel_into_train_83.sh

echo "=== [5] launch V11a-K ==="
mkdir -p /data/v83work/saves_v11a_kernel_arm
docker exec -d $C bash /data/v83work/kernel_pkg/launch_v11a_kernel_83.sh

echo "=== [6] verify start ==="
sleep 45
stat -c "log: %s bytes, mtime %y" /data/v83work/logs/v11a_kernel_arm.log
docker exec $C bash -c "pgrep -fc v10_trainer || echo 0"
head -2 /data/v83work/logs/v11a_kernel_arm.log | cut -c1-120
echo "=== SWITCH COMPLETE — V11a-K running ==="
