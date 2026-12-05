#!/usr/bin/env python3
"""T1 runner (pytest-free) — docs/V11_HSM_DESIGN.md section 13 tier T1.

.83 instance: paths under /data/v83work. Optional mcore branch:
    PYTHONPATH=/data/v83work/mcore0182-src python3 /data/v83work/run_t1.py
"""
import sys
import traceback

sys.path.insert(0, "/data/v83work/glm-mtp-lora-v11a/scripts/v10/tests")
import test_v10_hsm as t  # noqa: E402

fails = 0
for name in sorted(dir(t)):
    if name.startswith("test_"):
        try:
            getattr(t, name)()
            print(f"PASS {name}", flush=True)
        except Exception:
            fails += 1
            print(f"FAIL {name}", flush=True)
            traceback.print_exc()
print(f"T1-RESULT {'ALL-PASS' if fails == 0 else str(fails) + ' FAILURES'}")
sys.exit(1 if fails else 0)
