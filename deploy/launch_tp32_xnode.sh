#!/bin/bash
# launch_tp32_xnode.sh — TP32 cross-node launcher (.84 node0 + .55 node1).
# = launch_v104_train_95.sh with EXACTLY three changes:
#   1. torchrun: --nnodes=2 --node_rank=$NODE_RANK --master_addr=10.100.1.84
#   2. --tp-size 32
#   3. per-node ROOT (/data/v84work | /data/v55work)
# Everything else (memory knobs, env stack, interlock) byte-identical.
# usage: NODE_RANK=0|1 bash launch_tp32_xnode.sh
set -u
NODE_RANK=${NODE_RANK:-0}
if [ "$NODE_RANK" = "0" ]; then
  ROOT=/data/v84work
else
  ROOT=/data/v55work
fi
VENDOR=${V10_VENDOR_DIR:-/mnt/cephfs/weight/GLM-5.3-Flash-bf16}
ARROW=${GLM53_V10_ARROW_DATA:-$ROOT/data_full128k}
MCORE=${MCORE:-$ROOT/mcore0182-src}
PY=${PY:-python3}
GIT_TREE="$ROOT/glm-mtp-lora-v11a"

for d in "$VENDOR" "$ARROW" "$MCORE"; do
  if [ ! -d "$d" ]; then
    echo "[launch_tp32] missing precondition dir: $d" >&2
    exit 1
  fi
done
[ -f "$ARROW/manifest.json" ] || { echo "[launch_tp32] no manifest" >&2; exit 1; }
[ -f "$VENDOR/model.safetensors.index.json" ] || { echo "[launch_tp32] no vendor index" >&2; exit 1; }

NPU_CARDS=${NPU_CARDS:-8}
FREE=$(npu-smi info 2>/dev/null | sed 's/\x1b\[[0-9;]*[a-zA-Z]//g' \
       | grep -c "No running processes found in NPU")
if [ "${FREE:-0}" -lt "$NPU_CARDS" ]; then
  echo "[launch_tp32] NPU interlock: only $FREE/$NPU_CARDS free on node $NODE_RANK" >&2
  exit 2
fi

export DISABLE_VERSION_CHECK=1 TOKENIZERS_PARALLELISM=false PYTHONUNBUFFERED=1
export TORCHDYNAMO_DISABLE=1
export PYTORCH_NPU_ALLOC_CONF=expandable_segments:True
export GLM53_V10_MTP_ONLY=${GLM53_V10_MTP_ONLY:-1}
export GLM53_V10_MTP_LORA=${GLM53_V10_MTP_LORA:-0}
export GLM53_V10_MTP_LORA_LR=${GLM53_V10_MTP_LORA_LR:-1e-4}
export GLM53_V10_CHAIN_CE=1
export GLM53_V10_MTP_STEPS=5
export GLM53_V10_BETA=0.6
export GLM53_V10_TV_W=${GLM53_V10_TV_W:-0}
export GLM53_V10_MTP_LR=${GLM53_V10_MTP_LR:-1e-5}
export GLM53_V10_WARMUP=20
export GLM53_V10_COSINE=1
export GLM53_V10_MIN_LR=1e-6
export GLM53_V10_CLIP=1.0
export GLM53_V10_RECOMPUTE=full
export GLM53_MTP_DISTILL_WEIGHT=0
export GLM53_V10_AGREE_W=0
export GLM53_V10_MARGIN_W=0
export GLM53_V10_DRAFT_W=0
export GLM53_V10_TOPK_KL=0
export GLM53_V10_FREEZE_MTP_ROUTER=0
export GLM53_V10_FREEZE_MTP_NORMS=0
export GLM53_V10_FREEZE_EH_PROJ=0
export GLM53_V10_ARROW_DATA=$ARROW
export V10_VENDOR_DIR=$VENDOR
export GLM53_V10_ATTN_CHUNK=${GLM53_V10_ATTN_CHUNK:-256}
export GLM53_V10_HC_CHUNK=${GLM53_V10_HC_CHUNK:-2048}
export GLM53_V10_STREAM_CHUNK=${GLM53_V10_STREAM_CHUNK:-8192}
export GLM53_V10_IDX_CHUNK=${GLM53_V10_IDX_CHUNK:-512}
export GLM53_V10_KDA_BLOCK=${GLM53_V10_KDA_BLOCK:-64}
export GLM53_V10_MOE_CHUNK=${GLM53_V10_MOE_CHUNK:-2048}
export GLM53_V10_GROUPED_MM=${GLM53_V10_GROUPED_MM:-1}
export GLM53_V10_TEACHER_OFFLOAD=${GLM53_V10_TEACHER_OFFLOAD:-1}
export GLM53_V10_TEACHER_STREAM=${GLM53_V10_TEACHER_STREAM:-1}
export V10_OUTPUT_DIR=${V10_OUTPUT_DIR:-$ROOT/saves_eff_tp32}
export TMPDIR=${TMPDIR:-$ROOT/tmp}
mkdir -p "$TMPDIR" "$V10_OUTPUT_DIR"
export PYTHONPATH=$MCORE:${PYTHONPATH:-}
mkdir -p "$GIT_TREE/logs"
cd "$GIT_TREE"
STEPS=${V10_STEPS:-3}
CPINT=${V10_CP_INTERVAL:-999}
V10_LOG=${V10_LOG:-$ROOT/logs/eff_tp32_node$NODE_RANK.log}
exec $PY -m torch.distributed.run --nnodes=2 --nproc_per_node=16 \
  --node_rank="$NODE_RANK" --master_addr=10.100.1.84 --master_port=29833 \
  scripts/v10/v10_trainer.py \
  --max-steps "$STEPS" --cp-interval "$CPINT" --tp-size 32 --batch-size 1 \
  --vendor "$VENDOR" \
  --output-dir "$V10_OUTPUT_DIR" \
  ${V10_LOAD_CP:+--load-cp "$V10_LOAD_CP"} \
  ${V10_SKIP:+--skip-batches "$V10_SKIP"} \
  > "$V10_LOG" 2>&1
