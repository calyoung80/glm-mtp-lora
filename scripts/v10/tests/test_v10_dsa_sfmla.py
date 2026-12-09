"""Standalone validation of the V10.7 DSA kernel wiring (die0, <=1G).

No megatron import — pure torch + torch_npu + cann_ops_transformer.

STATUS: PASS (2026-12-02 23:30) — T1 0.0057 / T2 all ~0.006 / T3 7e-7.
The two final bugs: (1) einsum-view non-contiguity fed to the kernel
(fixed by .contiguous() guards in _SparseFlashMlaFn), (2) this test's
own dkv comparison broadcast ([1,S,1,DL] vs [S,DL]) — reshape before
compare.

SAFE-FORM semantics under test (probe matrix 13k-13k13, 2026-12-02):
- The op build only accepts UNIFORM tlen; the call carries K = tlen =
  L = the minimum per-row valid count, the slot axis SLICED to L so the
  tensor has no -1s at all (large-K -1s crash or garbage: 13k6/13k8).
- This test pins the SPLIT-CALL geometry (design option A): only rows
  [T0, S) go through the kernel — every row there has n >= 4*BUDGET.

T1: kernel forward vs fp32 first-L-slots reference        (rel < 2e-2)
T2: kernel grads (dq_nope/dW_K/dW_V/dkv_lat) vs fp32 ref  (rel < 5e-2)
T3: absorb algebra: absorbed vs unabsorbed, fp32          (rel < 1e-4)
T4: split_for_kernel decision (all-late/mixed/unreachable)

Geometry: S=512 (rows [T0,512) called), H=4, DQ=DV=256, DL=512, POOL=4,
BUDGET=100 -> K'=403 slots, L=400 (= 4*BUDGET).
"""
import sys
from pathlib import Path

import torch
import torch_npu  # noqa: F401

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
import v10_dsa_sfmla as sf  # noqa: E402

S, H, DQ, DV, DL = 512, 4, 256, 256, 512
POOL, BUDGET = 4, 100
K1 = BUDGET * POOL + 3                                  # 403 slots
L = BUDGET * POOL                                       # 400 = uniform tlen
T0 = 4 * BUDGET + 8                                     # rows [T0, S) called
SCALE = DQ ** -0.5
DEV = "npu:0"
SQ = S - T0


def make_topk():
    """Causal pool/topk pattern for the CALLED rows [T0, S): every row
    has n in [4*BUDGET, 4*BUDGET+3] (pools + tail), -1 padding beyond.

    Iron rule: every emitted index must be < S (the op does NOT
    validate; out-of-range reads garbage silently).
    """
    torch.manual_seed(7)
    rows = []
    for t in range(T0, S):
        ce = t + 1                                       # causal end
        npool = max(0, (ce - 4) // POOL + 1)             # causal pools
        npool = min(npool, BUDGET)
        sel = torch.randperm(npool) if npool > 0 else torch.zeros(0)
        toks = [p * POOL + i for p in sel.tolist() for i in range(POOL)]
        tc = ce % POOL                                    # tail count
        ts = ce - tc
        toks += [ts + j for j in range(tc)]
        assert len(toks) >= L, f"row {t} has {len(toks)} < {L} slots"
        row = torch.tensor(toks[:K1], dtype=torch.int32)
        if len(row) < K1:
            row = torch.cat([row, torch.full((K1 - len(row),), -1,
                                             dtype=torch.int32)])
        rows.append(row)
    topk = torch.stack(rows).unsqueeze(0).to(DEV)        # [1,SQ,K1]
    assert int(topk.max()) < S, "make_topk emitted out-of-range indices"
    return topk


def first_l_mask(topk):
    """Option-(A) semantics: row content = the FIRST L slots (pure top-
    BUDGET pools; tail keys at [L, n) are dropped by design)."""
    t = topk[0, :, :L].long()                             # [SQ,L]
    mask = torch.zeros(SQ, S, dtype=torch.bool, device=t.device)
    r = torch.arange(SQ, device=t.device).unsqueeze(1).expand_as(t)
    mask.index_put_((r.reshape(-1), t.reshape(-1)),
                    torch.ones(SQ * L, dtype=torch.bool, device=t.device))
    assert bool(mask.sum(-1).eq(L).all()), "first-L slots must be unique"
    return mask                                           # [SQ(query), S(key)]


def main():
    topk = make_topk()
    mask = first_l_mask(topk)
    print(f"geometry: called rows [{T0},{S}) K'={K1} L={L} "
          f"(-1 slots={(topk < 0).sum().item()}, "
          f"tail keys dropped={int((topk[:, :, L:] >= 0).sum().item())})")

    # ---------------- shared operands ----------------
    # w_k [H,DQ,DL] (h,c,d); w_v [H,DV,DL] (h,v,d) — same views/conventions
    # as _forward_sfmla's slices of kv_b_proj.weight.view(h,2,256,512)
    q_nope_r = torch.randn(1, SQ, H, DQ, device=DEV).requires_grad_()
    w_k_r = (torch.randn(H, DQ, DL, device=DEV) * 0.02).requires_grad_()
    w_v_r = (torch.randn(H, DV, DL, device=DEV) * 0.02).requires_grad_()
    kv_lat = torch.randn(1, S, 1, DL, device=DEV, dtype=torch.bfloat16)
    kv_r = kv_lat.float().reshape(S, DL).requires_grad_()

    # ---------------- fp32 reference (graph kept for T2) ----------------
    q_abs_r = torch.einsum("bshc,hcd->bshd", q_nope_r, w_k_r)   # [1,SQ,H,DL]
    scores = torch.einsum("bshd,td->bsht", q_abs_r, kv_r) * SCALE
    scores = scores.masked_fill(~mask.unsqueeze(1), float("-inf"))
    probs = torch.softmax(scores, dim=-1)
    out_lat_r = torch.einsum("bsht,td->bshd", probs, kv_r)
    out_ref = torch.einsum("bshd,hvd->bshv", out_lat_r, w_v_r)  # [1,SQ,H,DV]
    denom = out_ref.detach().abs().max().item()

    # ---------------- kernel side (bf16) --------------------------------
    q_nope_k = q_nope_r.detach().to(torch.bfloat16).clone().requires_grad_()
    w_k_k = w_k_r.detach().to(torch.bfloat16).clone().requires_grad_()
    w_v_k = w_v_r.detach().to(torch.bfloat16).clone().requires_grad_()
    kv_lat_k = kv_lat.clone().requires_grad_()
    out_k = sf.absorbed_sfmla(q_nope_k, w_k_k, w_v_k, kv_lat_k, topk, SCALE,
                              fixed_tlen=L)

    # ---------------- T1: forward parity -------------------------------
    with torch.no_grad():
        d = (out_k.float() - out_ref).abs()
        rel = d.max().item() / denom
        rd = d.amax(dim=-1).squeeze() / out_ref.detach().abs().amax(
            dim=-1).squeeze()
        qs = rd.flatten().sort().values
        n = qs.numel()
        print(f"T1 fwd : rel={rel:.5f}  rowdiff p50="
              f"{qs[n // 2].item():.5f} p99={qs[int(n * 0.99)].item():.5f} "
              f"max={qs[-1].item():.5f}")
    t1_ok = rel < 2e-2

    # ---------------- T2: gradient parity ------------------------------
    torch.manual_seed(11)
    R = torch.randn_like(out_ref)
    loss_k = (out_k.float() * R).sum()
    loss_r = (out_ref * R).sum()
    names = ["dq_nope", "dW_K", "dW_V", "dkv_lat"]
    grads_k = torch.autograd.grad(loss_k, [q_nope_k, w_k_k, w_v_k, kv_lat_k])
    grads_r = torch.autograd.grad(loss_r, [q_nope_r, w_k_r, w_v_r, kv_r])
    t2_ok = True
    for n_, gk, gr in zip(names, grads_k, grads_r):
        gk, gr = gk.float(), gr.float()
        if n_ == "dkv_lat":
            gk = gk.reshape(S, DL)          # [1,S,1,DL] -> [S,DL] (avoid
            gr = gr.reshape(S, DL)          # broadcast blowup, probe-13k)
        rr = (gk - gr).abs().max().item() / (gr.abs().max().item() + 1e-9)
        print(f"T2 {n_:8s}: rel={rr:.5f}")
        t2_ok = t2_ok and rr < 5e-2

    del scores, probs, out_lat_r, grads_r, grads_k
    torch.npu.empty_cache()

    # ---------------- T3: absorb algebra (fp32 associativity) -----------
    with torch.no_grad():
        k_nope_r = torch.einsum("td,hcd->thc", kv_r, w_k_r)   # [S,H,DQ]
        v_r = torch.einsum("td,hvd->thv", kv_r, w_v_r)        # [S,H,DV]
        sc3 = torch.einsum("bshc,thc->bsht",
                           q_nope_r.detach(), k_nope_r) * SCALE
        sc3 = sc3.masked_fill(~mask.unsqueeze(1), float("-inf"))
        p3 = torch.softmax(sc3, dim=-1)
        out_u = torch.einsum("bsht,thv->bshv", p3, v_r)
        rel3 = (out_u - out_ref).abs().max().item() / denom
    print(f"T3 algebra: rel={rel3:.2e} (fp32 associativity)")
    t3_ok = rel3 < 1e-4

    # ---------------- T4: split_for_kernel (design A decision) ---------
    # (a) the test's own all-late tensor: every row qualifies -> t0 == 0
    t0a, nvalid = sf.split_for_kernel(topk, L)
    n_late_min = int(nvalid[0].min())
    # (b) mixed tensor: 5 short rows (n=100) prepended -> t0 == 5
    early = torch.full((1, 5, K1), -1, dtype=torch.int32, device=topk.device)
    torch.manual_seed(99)
    for j in range(5):
        early[0, j, 0:100] = torch.randperm(S)[:100]
    t0b, _ = sf.split_for_kernel(torch.cat([early, topk], dim=1), L)
    # (c) unreachable threshold -> t0 == row count (no suffix)
    t0c, _ = sf.split_for_kernel(topk, K1 + 10)
    print(f"T4 split  : all-late t0={t0a} (exp 0), mixed t0={t0b} (exp 5),"
          f" unreachable t0={t0c} (exp {SQ}), n_late_min={n_late_min}")
    t4_ok = bool(t0a == 0 and t0b == 5 and t0c == SQ and n_late_min >= L)

    print("VERDICT:", "PASS" if (t1_ok and t2_ok and t3_ok and t4_ok) else
          f"FAIL (T1={t1_ok} T2={t2_ok} T3={t3_ok} T4={t4_ok})")
    return 0 if (t1_ok and t2_ok and t3_ok and t4_ok) else 1


if __name__ == "__main__":
    sys.exit(main())
