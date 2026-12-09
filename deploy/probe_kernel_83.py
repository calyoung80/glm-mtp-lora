import sys

sys.path.insert(0, "/data/v83work/kernel_pkg")
import v10_dsa_sfmla as sf

import torch

dev = "npu"
torch.manual_seed(7)
S = 4096
H, DQ, DL = 4, 256, 512
L = 128
KP = L + 3
SCALE = DQ ** -0.5
t0 = 64
SQ = S - t0

q_nope = torch.randn(1, SQ, H, DQ, device=dev).to(torch.bfloat16)
q_nope.requires_grad_(True)
w = torch.randn(H, 2, DQ, DL, device=dev).to(torch.bfloat16) * 0.03
w_k = w[:, 0].contiguous().requires_grad_(True)
w_v = w[:, 1].contiguous().requires_grad_(True)

# TRAINER provenance: [S,B,512] -> permute -> unsqueeze -> contiguous()
# (the lazy-stride case that produced EZ0037 before the fix)
kv_lat_src = torch.randn(S, 1, DL, device=dev).to(torch.bfloat16)
kv_lazy = kv_lat_src.permute(1, 0, 2).unsqueeze(2).contiguous()

topk = torch.randint(0, S, (1, SQ, KP), device=dev, dtype=torch.int32)
topk[..., L:] = -1

out = sf.absorbed_sfmla(q_nope, w_k, w_v, kv_lazy, topk, SCALE, fixed_tlen=L)
torch.npu.synchronize()
assert out.shape == (1, SQ, H, DQ), out.shape

# grad path too (backward call contract)
out.sum().backward()
torch.npu.synchronize()
assert q_nope.grad is not None and q_nope.grad.shape == q_nope.shape
print("PROBE-KERNEL-83-OK: fwd+bwd on lazy-stride kv, out", tuple(out.shape))
