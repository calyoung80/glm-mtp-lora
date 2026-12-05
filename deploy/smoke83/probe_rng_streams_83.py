#!/usr/bin/env python3
"""probe_rng_streams_83.py — does mcore's CudaRNGStatesTracker actually
isolate streams under npu_shim?

Verdicts:
  a==b            streams isolated (different seeds -> different draws)
  b==c            same-name fork repeats (would mean state NOT advancing)
  a==dp_ref       DP fork draws == fresh seed-1234 sequence (fork works)
  b==hsm_ref      HSM fork draws == fresh (1234+2^40) sequence (fork works)
  amb2==amb2b     fork exit restores the ambient stream
  a==amb2b        fork is a NO-OP (draws continue the ambient stream)
"""
import os
import sys

os.environ.setdefault("MASTER_ADDR", "127.0.0.1")
os.environ.setdefault("MASTER_PORT", "29719")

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

from v10_hsm import register_hsm_rng_tracker, _rng_tracker, \
    _HSM_RNG_NAME  # noqa: E402

print("register:", register_hsm_rng_tracker(1234, dp_rank=0), flush=True)
tr = _rng_tracker()
print("states:", sorted(tr.get_states().keys()), flush=True)

HSM_SEED = (1234 + (1 << 40)) % (2**63 - 1)


def dp_ref():
    torch.npu.manual_seed(1234)
    return torch.rand(8, device="npu")


def hsm_ref():
    torch.npu.manual_seed(HSM_SEED)
    return torch.rand(8, device="npu")


torch.manual_seed(999)
amb1 = torch.rand(8, device="npu")
with tr.fork("data-parallel-rng"):
    a = torch.rand(8, device="npu")
with tr.fork(_HSM_RNG_NAME):
    b = torch.rand(8, device="npu")
with tr.fork(_HSM_RNG_NAME):
    c = torch.rand(8, device="npu")
with tr.fork("data-parallel-rng"):
    d = torch.rand(8, device="npu")
amb2 = torch.rand(8, device="npu")
torch.manual_seed(999)
amb1b = torch.rand(8, device="npu")
amb2b = torch.rand(8, device="npu")
r = dp_ref()
h = hsm_ref()


def fmt(t):
    return [f"{v:.6f}" for v in t.tolist()]


for name, t in (("dp_fork_a", a), ("hsm_fork_b", b), ("hsm_fork_c", c),
                ("dp_fork_d", d), ("amb1", amb1), ("amb2", amb2),
                ("dp_seed1234_ref", r), ("hsm_seed_ref", h)):
    print(f"{name}:", fmt(t), flush=True)
print("VERDICT a==b (streams isolated):", torch.equal(a, b), flush=True)
print("VERDICT b==c (same-name repeat):", torch.equal(b, c), flush=True)
print("VERDICT a==d (same-name repeat):", torch.equal(a, d), flush=True)
print("VERDICT a==dp_ref (dp fork = 1234 seq):", torch.equal(a, r),
      flush=True)
print("VERDICT b==hsm_ref (hsm fork = hsm seq):", torch.equal(b, h),
      flush=True)
print("VERDICT amb2==amb2b (ambient restored):", torch.equal(amb2, amb2b),
      flush=True)
print("VERDICT a==amb2b (fork NO-OP):", torch.equal(a, amb2b), flush=True)
dist.destroy_process_group()
