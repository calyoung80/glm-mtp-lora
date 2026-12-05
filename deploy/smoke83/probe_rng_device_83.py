#!/usr/bin/env python3
"""probe_rng_device_83.py — does torch.npu get/set_rng_state accept a
device kwarg, and does a device-qualified fork restore a sequence on a
non-current device? (decides whether delta-4 fork can be made
device-aware or needs an invariant assert)."""
import torch

d0 = "npu:0"
torch.npu.set_device(0)

# does get_rng_state accept device=?
try:
    s = torch.npu.get_rng_state(device=d0)
    print("get_rng_state(device=) OK, bytes:", s.numel())
except Exception as e:
    print("get_rng_state(device=) FAIL:", type(e).__name__, str(e)[:80])
    raise SystemExit(0)

# set_rng_state(device=) restore check on device 0
torch.npu.manual_seed(777)
a1 = torch.rand(4, device=d0)
st = torch.npu.get_rng_state(device=d0)
a2 = torch.rand(4, device=d0)
torch.npu.set_rng_state(st, device=d0)
a3 = torch.rand(4, device=d0)
print("device-kwarg restore (a2==a3):", torch.equal(a2, a3))
print("device==current here:", torch.npu.current_device())
