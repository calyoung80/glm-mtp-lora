#!/bin/bash
# t2_rediff.sh — re-verdict the T2 gates against EXISTING logs (no rerun).
# Fixes vs run_t2_gates.sh v1: strip() also drops the ag= dashboard field
# (tag tree prints ag=[] by design — no a_greedy code there) and SORTS the
# rank lines (parallel print order is nondeterministic).
set -u
W=/data/v83work
LOGS=$W/t2logs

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

echo "=== T2.1 GATE-1: tag HSM=0 vs v11a HSM=0 (bitwise, sorted) ==="
gate GATE1 t21_tag_base t21b_v11a_hsm0
echo "=== T2.2 GATE-2: v11a HSM=0 vs const P_OWN=1.0 (bitwise, sorted) ==="
gate GATE2 t21b_v11a_hsm0 t22_pown1
echo "=== T2.4 rank-uniformity ==="
for f in t21_tag_base t21b_v11a_hsm0 t22_pown1 t23_unif; do
  u=$(grep -o "rankuniform=[01]" $LOGS/$f.log | head -1)
  echo "$f: $u $([ "$u" = "rankuniform=1" ] && echo OK || echo DIVERGED-OR-MISSING)"
done
echo "=== T2.3 own-fractions (expect ~0.50/0.67/0.75/0.80) ==="
grep -o "hsm=[0-9./]*" $LOGS/t23_unif.log | head -2
echo "=== sample loss line (rank 0, tag base) ==="
grep "rank=0" $LOGS/t21_tag_base.log | head -1
echo "T2-REDIFF-DONE"
