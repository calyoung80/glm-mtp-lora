#!/bin/bash
# launch83_smoke.sh — V11a smoke container on .83, dies 8-15.
# Pattern: the LOCAL glm53 house style — glm-5.3-train (up 2 weeks on this
# very host) runs PRIVILEGED + the standard bind set with devices implicit;
# the dmtp --device-subset style is NOT used here (failed on .84 with
# dcmi -8020 "device is used").
# Die restriction: ASCEND_RT_VISIBLE_DEVICES=8..15 injected PER-EXEC on NPU
# runs (not baked into the container), so CPU-side work is mask-free; if
# the mask misbehaves, the fallback is set_device(local+8) in the harness.
# The running containers on .83 are NOT touched: dmtp-serve-p0d owns dies
# 0-7 (VLLMWorker_TP x8, ~52.7G each); glm-5.3-train is parked (no NPU
# processes) and keeps its image by ID (the pre-tag keeps its name too).
set -e
docker run -d --name glm53-train-v83-smoke --network host --privileged \
  -v /data:/data -v /data1:/data1 -v /data2:/data2 -v /mnt:/mnt \
  -v /tmp:/tmp -v /root/.cache:/root/.cache \
  -v /usr/local/bin/npu-smi:/usr/local/bin/npu-smi \
  -v /etc/ascend_install.info:/etc/ascend_install.info \
  -v /usr/local/dcmi:/usr/local/dcmi \
  -v /usr/local/Ascend/driver/tools/hccn_tool:/usr/local/Ascend/driver/tools/hccn_tool \
  -v /usr/local/Ascend/driver/version.info:/usr/local/Ascend/driver/version.info \
  -v /usr/local/Ascend/driver/lib64/:/usr/local/Ascend/driver/lib64/ \
  glm53-train-priv:snap sleep infinity
docker ps --filter name=glm53-train-v83-smoke --format {{.Names}}:{{.Status}}
