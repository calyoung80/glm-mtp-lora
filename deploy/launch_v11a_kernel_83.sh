#!/bin/bash
# launch_v11a_kernel_83.sh — PINNED V11a-K kernel arm launcher (.83, 16 dies).
# = launch_v11a_pilot_83.sh recipe (V10.5 MTP-LoRA + TV 0.1CE/0.9TV + HSM
# unif) + the single change GLM53_V10_DSA_KERNEL=gate (V10.7 kernel path
# with live sampled-row audit). Same replay contract: same arrow windows +
# same cephfs hqueue, deterministic order from position 0 (proven: .84 fresh
# runs' step-1 loss matched the .83 arm bit-exact). Replaces the chunked
# V11a arm per user directive 2026-12-02 ~14:30 CST (arm was at ~step 185;
# checkpoints preserved in saves_v11a_arm).
# Expected: ~152s/step (2.35x vs 358s), 500 steps ~ 21.2h + ~1h startup
# -> done ~ 12-03 13:15 CST. Requires setup_kernel_into_train_83.sh first.
set -u
cd /data/v83work/glm-mtp-lora-v11a
export MCORE=/data/v83work/mcore0182-src
export V10_VENDOR_DIR=/data/v83work/vendor_w8a8spec_bf16
export GLM53_V10_ARROW_DATA=/data/v83work/data_full128k
export GLM53_V10_H_QUEUE=/mnt/cephfs/v104_hqueue
export TMPDIR=/data/v83work/tmp
export V10_OUTPUT_DIR=${V11A_OUTPUT_DIR:-/data/v83work/saves_v11a_kernel_arm}
export V10_LOG=${V11A_LOG:-/data/v83work/logs/v11a_kernel_arm.log}
export V10_STEPS=${V11A_STEPS:-500}
# ---- arm recipe: identical to V11a (numerics-locked) ----
export GLM53_V10_MTP_ONLY=0
export GLM53_V10_MTP_LORA=1
export GLM53_V10_MTP_LORA_LR=1e-4
export GLM53_V10_TV_W=9.0
export GLM53_V10_HSM=1
export GLM53_V10_HSM_SCHED=${GLM53_V10_HSM_SCHED:-unif}
export GLM53_V10_HSM_P_OWN=${GLM53_V10_HSM_P_OWN:-0}
# ---- kernel path: the single A/B variable vs V11a ----
export GLM53_V10_DSA_KERNEL=${GLM53_V10_DSA_KERNEL:-gate}
export GLM53_V10_DSA_KERNEL_ATOL=${GLM53_V10_DSA_KERNEL_ATOL:-2e-2}
export GLM53_V10_DSA_KERNEL_RTOL=${GLM53_V10_DSA_KERNEL_RTOL:-2e-2}
# ---- vendor op lib (installed by setup_kernel_into_train_83.sh) ----
export LD_LIBRARY_PATH=/usr/local/Ascend/cann-9.2.1/opp/vendors/dspark_master_transformer/op_api/lib/:${LD_LIBRARY_PATH:-}
mkdir -p /data/v83work/logs
exec bash deploy/launch_v104_train_95.sh
