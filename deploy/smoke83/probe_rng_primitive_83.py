#!/usr/bin/env python3
"""probe_rng_primitive_83.py — does torch.npu.set_rng_state really
restore a draw sequence? (the primitive the delta-4 fork override
needs; mcore's _set_cuda_rng_state no-ops under npu_shim)."""
import torch

torch.npu.manual_seed(777)
s1 = torch.rand(8, device="npu")
st = torch.npu.get_rng_state()
s2 = torch.rand(8, device="npu")
torch.npu.set_rng_state(st)
s3 = torch.rand(8, device="npu")
print("primitive-restore (s2==s3):", torch.equal(s2, s3))
print("seeded-repro (s1 vs s2 differ):", not torch.equal(s1, s2))
print("state-bytes:", st.numel())
print("s2:", [f"{v:.6f}" for v in s2.tolist()])
print("s3:", [f"{v:.6f}" for v in s3.tolist()])
