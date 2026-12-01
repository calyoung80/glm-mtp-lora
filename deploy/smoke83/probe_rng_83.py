#!/usr/bin/env python
"""probe_rng_83.py — isolate the T2.3 all-own mystery on .83.

Empirical ladder: plain rand/randint on npu -> inside mcore DP-tracker
fork -> direct mix_hop_input repro at ("unif", 1.0). Prints min/max/mean
so an all-zero degenerate draw is unmissable.
"""
import os
import sys

os.environ.setdefault("ASCEND_RT_VISIBLE_DEVICES", "8")
os.environ.setdefault("MASTER_ADDR", "127.0.0.1")
os.environ.setdefault("MASTER_PORT", "29733")
os.environ.setdefault("TORCHDYNAMO_DISABLE", "1")
sys.path.insert(0, "/data/v83work/glm-mtp-lora-v11a/scripts/v10")

import torch  # noqa: E402
import torch_npu  # noqa: E402

torch.npu.set_device(0)
from launch_ce_gate import npu_shim  # noqa: E402
npu_shim()

import torch.distributed as dist  # noqa: E402
dist.init_process_group(backend="hccl", init_method="env://",
                        world_size=1, rank=0)
from megatron.core import parallel_state  # noqa: E402
parallel_state.initialize_model_parallel(tensor_model_parallel_size=1)
from megatron.core.tensor_parallel.random import \
    model_parallel_cuda_manual_seed  # noqa: E402
model_parallel_cuda_manual_seed(1234)
from megatron.core import tensor_parallel as _tp  # noqa: E402

tr = _tp.get_cuda_rng_tracker()


def stat(t):
    return f"min={t.min().item():.6f} max={t.max().item():.6f} mean={t.mean().item():.6f}"


print("A rand-plain:", stat(torch.rand((1, 64, 1, 1), device="npu")))
print("B randint-plain:",
      stat(torch.randint(2, (1, 64, 1, 1), device="npu").float()))
with tr.fork("data-parallel-rng"):
    print("C rand-in-fork:", stat(torch.rand((1, 64, 1, 1), device="npu")))
    print("D randint-in-fork:",
          stat(torch.randint(2, (1, 64, 1, 1), device="npu").float()))
print("E rand-after-fork:", stat(torch.rand((1, 64, 1, 1), device="npu")))
print("F states-keys:", sorted(getattr(tr, "states_", {}).keys()))

# mini repro of the mix_hop_input path exactly as the trainer calls it
from v10_hsm import mix_hop_input, _LAST_OWN  # noqa: E402
S, B, H = 256, 1, 64
dec = torch.randn(S, B, H, device="npu")
h_prev = torch.randn(S, B, H, device="npu")
h_in = mix_hop_input(h_prev, dec, 2, ("unif", 1.0))
print(f"G mix-repro k=2 unif: obs_own={_LAST_OWN[-1]:.4f} "
      f"changed_rows={(h_in != h_prev).any(-1).float().mean().item():.4f}")
mix_hop_input(h_prev, dec, 3, ("unif", 1.0))
print(f"H mix-repro k=3 unif: obs_own={_LAST_OWN[-1]:.4f}")
print("PROBE-DONE")
