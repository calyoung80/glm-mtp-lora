#!/usr/bin/env python3
"""probe_rng_shipped_83.py — verify the SHIPPED draw path (delta-4
_npu_tracker_fork via v10_hsm._hsm_rng_context) really switches
streams on NPU, after the platform finding that mcore's fork() no-ops
under npu_shim (probe_rng_streams_83.py).

Expected (all True):
  a==hsm1   HSM fork draws the registered seed's first sequence
  c==hsm2   second fork CONTINUES the stream (advanced write-back)
  b==dp1    DP fallback fork draws the 1234-seed first sequence
  amb2==amb2b  ambient restored on exit
"""
import os
import sys

os.environ.setdefault("MASTER_ADDR", "127.0.0.1")
os.environ.setdefault("MASTER_PORT", "29721")

HERE = "/data/v83work/glm-mtp-lora-v11a/scripts/v10"
sys.path.insert(0, HERE)
from launch_ce_gate import npu_shim  # noqa: E402

npu_shim()

import torch  # noqa: E402
import torch.distributed as dist  # noqa: E402

dist.init_process_group(backend="hccl", init_method="env://",
                        world_size=1, rank=0)
from megatron.core import parallel_state  # noqa: E402

parallel_state.initialize_model_parallel(tensor_model_parallel_size=1)
from megatron.core.tensor_parallel.random import \
    model_parallel_cuda_manual_seed  # noqa: E402

model_parallel_cuda_manual_seed(1234)

from v10_hsm import register_hsm_rng_tracker, _hsm_rng_context, \
    _HSM_RNG_NAME  # noqa: E402

print("register:", register_hsm_rng_tracker(1234, dp_rank=0), flush=True)

HSM_SEED = (1234 + (1 << 40)) % (2**63 - 1)

torch.manual_seed(999)
amb1 = torch.rand(8, device="npu")
with _hsm_rng_context(_HSM_RNG_NAME, "npu"):
    a = torch.rand(8, device="npu")
with _hsm_rng_context(None, "npu"):          # DP-name fallback
    b = torch.rand(8, device="npu")
with _hsm_rng_context(_HSM_RNG_NAME, "npu"):
    c = torch.rand(8, device="npu")
amb2 = torch.rand(8, device="npu")

torch.manual_seed(999)
amb1b = torch.rand(8, device="npu")
amb2b = torch.rand(8, device="npu")
torch.npu.manual_seed(HSM_SEED)
hsm1 = torch.rand(8, device="npu")
hsm2 = torch.rand(8, device="npu")
torch.npu.manual_seed(1234)
dp1 = torch.rand(8, device="npu")


def fmt(t):
    return [f"{v:.6f}" for v in t.tolist()]


for name, t in (("a_hsm_fork", a), ("b_dp_fallback", b),
                ("c_hsm_fork2", c), ("amb2", amb2),
                ("hsm1_ref", hsm1), ("hsm2_ref", hsm2),
                ("dp1_ref", dp1)):
    print(f"{name}:", fmt(t), flush=True)
print("VERDICT a==hsm1 (hsm stream installed):", torch.equal(a, hsm1),
      flush=True)
print("VERDICT c==hsm2 (stream advanced, not reset):", torch.equal(c, hsm2),
      flush=True)
print("VERDICT b==dp1 (dp fallback works):", torch.equal(b, dp1),
      flush=True)
print("VERDICT amb2==amb2b (ambient restored):", torch.equal(amb2, amb2b),
      flush=True)
print("VERDICT a!=b (streams isolated):", not torch.equal(a, b),
      flush=True)
dist.destroy_process_group()
