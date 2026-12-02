#!/bin/bash
# overlay_rig_83.sh — PINNED rig overlay for the kernel path on .83.
# Backs up the original v10_dsa.py (chunked-only) and installs the kernel
# branch (design-A split-call) + the fixed sfmla module (commit 95d7d8f,
# _canonical_strides EZ0037 fix). Idempotent; source of truth = repo git.
set -e
R=/data/v83work/glm-mtp-lora-v11a
P=/data/v83work/kernel_pkg

echo "=== [1] backup original (once) ==="
if [ ! -f $R/scripts/v10/v10_dsa.py.arm_orig ]; then
  cp $R/scripts/v10/v10_dsa.py $R/scripts/v10/v10_dsa.py.arm_orig
fi
ls -la $R/scripts/v10/v10_dsa.py.arm_orig

echo "=== [2] install kernel files ==="
cp $P/v10_dsa.py $R/scripts/v10/v10_dsa.py
cp $P/v10_dsa_sfmla.py $R/scripts/v10/v10_dsa_sfmla.py

echo "=== [3] verify wiring ==="
N1=$(grep -c "GLM53_V10_DSA_KERNEL" $R/scripts/v10/v10_dsa.py)
N2=$(grep -c "_canonical_strides" $R/scripts/v10/v10_dsa_sfmla.py)
N3=$(grep -c "v10_dsa_sfmla" $R/scripts/v10/v10_dsa.py)
echo "kernel branch refs: $N1, canonical strides: $N2, module imports: $N3"
[ "$N1" -gt 0 ] && [ "$N2" -gt 0 ] && [ "$N3" -gt 0 ] && echo "OVERLAY-OK" || { echo "OVERLAY-FAIL"; exit 1; }
