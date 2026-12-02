#!/bin/bash
# setup_kernel_into_train_83.sh — PINNED in-place vendor-op install into the
# .83 TRAINING container (glm53-train-v83-smoke). User-approved 2026-12-02
# ("把83上的训练切换为我们当前的方案"). Recipe = the .84 ops-build steps
# (setup_ops_container_84.sh steps 2-4): .run --quiet install -> neutralize
# built-in old sparse ops -> single-die probe incl. the lazy-stride EZ0037
# regression test. Run AFTER the arm processes are dead (filesystem-additive
# but do not race a live arm).
set -e
C=glm53-train-v83-smoke

echo "=== [1] install vendor .run (makeself: --quiet) ==="
docker exec $C bash -c \
  "cd /data/v83work/ops-transformer-src/build_out && \
   bash cann-ops-transformer-dspark_master_linux-aarch64.run --quiet" 2>&1 | tail -1
docker exec $C bash -c \
  "ls /usr/local/Ascend/cann-9.2.1/opp/vendors/ | tr '\n' ' '; echo"

echo "=== [2] neutralize built-in old sparse ops ==="
docker exec $C bash -c '
  mkdir -p /root/old_sfm_backup
  B=/usr/local/Ascend/cann-9.2.1/opp/built-in/op_impl/ai_core/tbe
  for SOC in $(ls $B/config/ 2>/dev/null); do
    J=$B/config/$SOC/aic-$SOC-ops-info-transformer.json
    [ -f "$J" ] && mv "$J" /root/old_sfm_backup/ 2>/dev/null
    for d in sparse_flash_mla sparse_flash_mla_grad sparse_flash_mla_metadata sparse_flash_mla_softmax_l1_norm; do
      [ -d "$B/kernel/$SOC/ops_transformer/$d" ] && mv "$B/kernel/$SOC/ops_transformer/$d" /root/old_sfm_backup/ 2>/dev/null
    done
  done
  A=/usr/local/Ascend/cann-9.2.1/aarch64-linux/lib64/libopapi_transformer.so
  [ -f "$A" ] && mv "$A" /root/old_sfm_backup/ 2>/dev/null
  echo "neutralize done (backup: $(ls /root/old_sfm_backup | tr "\n" " "))"
'

echo "=== [3] single-die probe: import + NPU matmul + lazy-stride regression ==="
docker exec $C bash -c '
  source /usr/local/Ascend/ascend-toolkit/set_env.sh 2>/dev/null
  export LD_LIBRARY_PATH=/usr/local/Ascend/cann-9.2.1/opp/vendors/dspark_master_transformer/op_api/lib/:$LD_LIBRARY_PATH
  export ASCEND_RT_VISIBLE_DEVICES=0
  cd /data/v83work/kernel_pkg
  python3 probe_kernel_83.py
'
echo "=== setup complete ==="
