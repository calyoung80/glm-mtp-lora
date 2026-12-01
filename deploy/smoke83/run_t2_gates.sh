#!/bin/bash
# run_t2_gates.sh — T2 gate matrix driver on .83 (docs/V11_HSM_DESIGN.md
# section 13, tier T2). One harness run per gate, bitwise diffs after.
# Dies 8-15 via ASCEND_RT_VISIBLE_DEVICES; fallback set_device(base+8)
# lives in the harness (V11_SMOKE_DEV_BASE).
set -u
CT=glm53-train-v83-smoke
W=/data/v83work
LOGS=$W/t2logs
mkdir -p $LOGS
MASK=8,9,10,11,12,13,14,15
PP=$W/mcore0182-src

run() {  # name tree hsm sched pown
  local name=$1 tree=$2 hsm=$3 sched=$4 pown=$5
  echo "=== RUN $name (tree=$(basename $tree) hsm=$hsm $sched/$pown) ==="
  docker exec \
    -e ASCEND_RT_VISIBLE_DEVICES=$MASK \
    -e PYTHONPATH=$PP \
    -e V10_VENDOR_DIR=$W/vendor_mini \
    -e GLM53_V10_TV_W=0.9 \
    -e GLM53_V10_HSM=$hsm \
    -e GLM53_V10_HSM_SCHED=$sched \
    -e GLM53_V10_HSM_P_OWN=$pown \
    -e V11_SMOKE_TREE=$tree \
    $CT python3 -m torch.distributed.run --nproc_per_node=8 \
      --master_port=29717 $W/test_v11_smoke_83.py \
    > $LOGS/$name.log 2>&1
  echo "rc=$?"
  grep -E "T2-VERDICT|T2RESULT|Traceback|RuntimeError" $LOGS/$name.log | head -3
}

# T2RESULT: one line per run, rank-0 only, post-barrier (no interleaving).
# strip() drops the dashboard fields that legitimately differ between
# trees/modes (ag= — tag tree has no a_greedy; hsm=/hsm_env= — the mix
# observability; tree= — the tree under test, by design); the gate
# compares the LOSS fields bitwise. (v3: tree= added — matches
# t2_rediff.sh; the driver's GATE-1 used to print a cosmetic FAIL-DIFF
# whose only delta was the tree= field.)
strip() {
  sed "s/ hsm=[^ ]*//; s/ hsm_env=[^ ]*//; s/ ag=\[[^]]*\]//; s/tree=[^ ]*//" "$1" \
    | grep "T2RESULT"
}

gate() {
  local name=$1 a=$2 b=$3
  if ! grep -q "T2RESULT" $LOGS/$a.log; then echo "$name FAIL-NO-T2RESULT($a)"; return; fi
  if ! grep -q "T2RESULT" $LOGS/$b.log; then echo "$name FAIL-NO-T2RESULT($b)"; return; fi
  if grep -q "rankuniform=0" $LOGS/$a.log; then echo "$name FAIL-RANK-DIVERGED($a)"; return; fi
  if grep -q "rankuniform=0" $LOGS/$b.log; then echo "$name FAIL-RANK-DIVERGED($b)"; return; fi
  if diff <(strip $LOGS/$a.log) <(strip $LOGS/$b.log) > /dev/null; then
    echo "$name PASS"
  else
    echo "$name FAIL-DIFF"
    diff <(strip $LOGS/$a.log) <(strip $LOGS/$b.log) | head -6
  fi
}

run t21_tag_base    $W/glm-mtp-lora        0 -    -
run t21b_v11a_hsm0  $W/glm-mtp-lora-v11a   0 -    -
run t22_pown1       $W/glm-mtp-lora-v11a   1 const 1.0
run t23_unif        $W/glm-mtp-lora-v11a   1 unif 0

echo "=== T2.1 GATE-1: tag HSM=0 vs v11a HSM=0 (bitwise) ==="
gate GATE1 t21_tag_base t21b_v11a_hsm0
echo "=== T2.2 GATE-2: v11a HSM=0 vs const P_OWN=1.0 (bitwise) ==="
gate GATE2 t21b_v11a_hsm0 t22_pown1
echo "=== T2.4 rank-uniformity (allreduce min==max per run) ==="
for f in t21_tag_base t21b_v11a_hsm0 t22_pown1 t23_unif; do
  u=$(grep -o "rankuniform=[01]" $LOGS/$f.log | head -1)
  echo "$f: $u $([ "$u" = "rankuniform=1" ] && echo OK || echo DIVERGED-OR-MISSING)"
done
echo "=== T2.3 own-fractions (expect ~0.50/0.67/0.75/0.80) ==="
grep -o "hsm=[0-9./]*" $LOGS/t23_unif.log | head -1
echo "T2-GATES-DONE"
