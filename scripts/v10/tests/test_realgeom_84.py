"""Real-geometry smoke: production-scale kernel-path validation (.84 die0).

Geometry (mirrors the trainer at TP16, per-rank view):
  S=131072, t0=2047 (split boundary), Sq=129025, H=4, DQ=DV=256, DL=512,
  K'=2051 (= L 2048 pool tokens + 3 tail slots), BUDGET=512 pools, POOL=4,
  scale=256^-0.5, fixed_tlen=L=2048.

topk construction = real indexer semantics for late rows [t0, S):
  npool(t) = floor(ce/4) complete causal pools; select 512 DISTINCT pools
  (random per row, topk-on-scores); expand to pool tokens [4p, 4p+4);
  append tail tokens [tail_start, ce) (tc = ce%4, 0..3); pad to K' with -1.
  n(row) = 2048 + tc in {2048..2051}; first L slots all valid (no -1s).

Checks:
  A. op runs at K=2048 / Sq>100k (die-level viability + memory)
  B. sampled-row fp32 exact-semantics reference (8 rows spread over [t0,S))
  C. fwd and fwd+bwd wall time (production-scale kernel numbers)
"""
import sys
import time

import torch

sys.path.insert(0, "/data/v83work/sfmla_test")
import v10_dsa_sfmla as sf

dev = "npu"
S = 131072
POOL, BUDGET = 4, 512
L = 2048                 # index_topk = pool-token width
KP = L + POOL - 1        # 2051
H, DQ, DV, DL = 4, 256, 256, 512
SCALE = DQ ** -0.5
t0 = 2047                # first row with npool >= BUDGET (npool=(t-3)//4+1)
SQ = S - t0              # 129025
NP_MAX = S // POOL       # 32768 pools at the last row

print(f"geometry: S={S} t0={t0} SQ={SQ} H={H} K'={KP} L={L} budget={BUDGET}")

torch.manual_seed(42)

def build_topk_late():
    ts = torch.arange(t0, S, device=dev)
    topk = torch.empty(1, SQ, KP, dtype=torch.int32, device=dev)
    offs4 = torch.arange(POOL, device=dev).view(1, 1, POOL)
    offs3 = torch.arange(POOL - 1, device=dev).view(1, -1)
    col = torch.arange(NP_MAX, device=dev).view(1, -1)
    CH = 4096
    for i0 in range(0, SQ, CH):
        sl = slice(i0, min(i0 + CH, SQ))
        c = sl.stop - sl.start
        np_row = ((ts[sl] + 1) // POOL).long()          # complete pools
        scores = torch.rand(c, NP_MAX, device=dev)
        scores.masked_fill_(col >= np_row.view(-1, 1), float("-inf"))
        pools = scores.topk(BUDGET, dim=-1).indices      # [c,512] distinct
        tokens = (pools.view(c, BUDGET, 1) * POOL + offs4).reshape(c, L)
        t_row = ts[sl]
        tc = (t_row + 1) % POOL
        tail_start = t_row + 1 - tc
        tail = tail_start.view(-1, 1) + offs3
        tail = tail.masked_fill(offs3 >= tc.view(-1, 1), -1)
        topk[0, sl] = torch.cat([tokens, tail], dim=-1).to(torch.int32)
        del scores
    return topk

t_build = time.time()
topk = build_topk_late()
torch.npu.synchronize()
nvalid = (topk >= 0).sum(dim=-1)[0]
print(f"topk built in {time.time()-t_build:.1f}s: n min/med/max = "
      f"{int(nvalid.min())}/{int(nvalid.median())}/{int(nvalid.max())} "
      f"(expect 2048/2049-2050/2051)")
assert int(nvalid.min()) >= L, "late rows must all have >= L valid slots"
assert bool((topk[..., :L] >= 0).all()), "first-L slots must be -1-free"

q_nope = (torch.randn(1, SQ, H, DQ, device=dev) * 0.5).to(torch.bfloat16)
kv_lat = (torch.randn(1, S, 1, DL, device=dev) * 0.5).to(torch.bfloat16)
w = (torch.randn(H, 2, DQ, DL, device=dev) * 0.03).to(torch.bfloat16)
w_k, w_v = w[:, 0].contiguous(), w[:, 1].contiguous()
print(f"inputs: q_nope {tuple(q_nope.shape)} kv_lat {tuple(kv_lat.shape)} "
      f"idx-slice ~{SQ*L*4/2**30:.2f}GiB int32")

# ---- A+B: run + sampled-row fp32 reference ----
t_run = time.time()
out = sf.absorbed_sfmla(q_nope, w_k, w_v, kv_lat, topk, SCALE, fixed_tlen=L)
torch.npu.synchronize()
print(f"kernel fwd OK in {time.time()-t_run:.1f}s (incl. metadata/tiling), "
      f"out {tuple(out.shape)} dtype {out.dtype}")

rows = sorted({t0 + (SQ * k) // 9 for k in range(1, 9)})
worst = 0.0
for t in rows:
    i = t - t0
    sel = topk[0, i, :L].long()
    assert int((sel >= 0).all()) and int(sel.max()) < S
    kg = kv_lat[0, sel, 0].float()                        # [L, DL]
    qg = q_nope[0, i].float()                             # [H, DQ]
    qa = torch.einsum('hc,hcd->hd', qg, w_k.float())      # [H, DL]
    sc = torch.einsum('hd,ld->hl', qa, kg) * SCALE        # [H, L]
    p = torch.softmax(sc, dim=-1)
    ol = torch.einsum('hl,ld->hd', p, kg)                 # [H, DL]
    ref = torch.einsum('hd,hvd->hv', ol, w_v.float())     # [H, DV]
    got = out[0, i].float()
    rel = ((got - ref).abs().max() / (ref.abs().max() + 1e-9)).item()
    worst = max(worst, rel)
    print(f"  row t={t}: rel={rel:.5f}")
print(f"B sampled-row fp32 reference: worst rel = {worst:.5f} "
      f"({'PASS' if worst < 2e-2 else 'FAIL'} vs 2e-2)")

# ---- C: timing ----
def fwd():
    with torch.no_grad():
        return sf.absorbed_sfmla(q_nope, w_k, w_v, kv_lat, topk, SCALE,
                                 fixed_tlen=L)

for _ in range(2):
    fwd(); torch.npu.synchronize()
ts = []
for _ in range(5):
    torch.npu.synchronize(); a = time.time()
    fwd(); torch.npu.synchronize()
    ts.append(time.time() - a)
fwd_ms = min(ts) * 1000
print(f"C fwd: {fwd_ms:.0f} ms/call (min of 5, H={H} rank-view)")

qg_ = q_nope.detach().requires_grad_()
wgk = w_k.detach().requires_grad_()
wgv = w_v.detach().requires_grad_()
kvg = kv_lat.detach().requires_grad_()

def step():
    o = sf.absorbed_sfmla(qg_, wgk, wgv, kvg, topk, SCALE, fixed_tlen=L)
    loss = (o.float() * torch.randn(o.shape, dtype=torch.float32,
                                    device=dev)).sum()
    loss.backward()

for _ in range(2):
    step(); torch.npu.synchronize()
ts = []
for _ in range(5):
    torch.npu.synchronize(); a = time.time()
    step(); torch.npu.synchronize()
    ts.append(time.time() - a)
fb_ms = min(ts) * 1000
print(f"C fwd+bwd: {fb_ms:.0f} ms/call (grads dq_nope/dW_K/dW_V/dkv_lat)")

print(f"peak mem: {torch.npu.max_memory_allocated()/2**30:.2f} GiB")
print("VERDICT:", "PASS" if worst < 2e-2 else "FAIL")
sys.exit(0 if worst < 2e-2 else 1)
