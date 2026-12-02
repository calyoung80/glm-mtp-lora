"""V10 DSA attention — DSpark SparseFlashMla kernel path (absorbed-recast).

Efficiency line (V10.7 §4): replace the chunked gather+fp32-softmax sparse
path with the CANN `sparse_flash_mla` / `sparse_flash_mla_grad` fused
kernel (vendor package dspark_master, master HEAD 8fc72845, dual soc
registration ascend910b+ascend910_93), fed the ABSORBED geometry:

    q_abs[s,h,:] = q_nope[s,h,:] @ W_K[h]          (W_K[h] = [256,512] k-half
                                                     of kv_b_proj.weight)
    out_lat      = SparseFlashMla(q_abs, kv_lat, topk_slots)   # D=512 kernel
    out[s,h,:]   = out_lat[s,h,:] @ W_V[h]         (W_V[h] = [256,512] v-half)

Mathematically identical to the unabsorbed path by associativity
(q·(W_K kv) == (q W_K)·kv); numerically bf16 (gated at 2e-2).

Slot semantics — SAFE-FORM GATE (probe matrix 13k-13k6, 2026-12-02).

The official golden generator (ops-transformer tests, gen_sparse_indices_bsnd)
defines the legal index layout: per row a PREFIX of UNIQUE indices in any
order (torch.randperm), -1 padding strictly after the prefix, tlen = valid
count (the first -1 terminates the row). Duplicates are OUT OF CONTRACT —
duplicate slots produce garbage output (13k: 14x key-0 rel 0.22, all-same
rel 0.68). Validated K envelope: 50/512/3277/5120/4096.

On top of that, THIS op build (dspark master 8fc72845) is only numerically
correct for UNIFORM tlen with every row having >= tlen valid keys and -1s
strictly beyond tlen (or all rows exactly full). Per-row varying tlen and
-1s inside the tlen range are broken — see _slot_indices for the failure
catalog. Production topk has varying row lengths (causal pools + tail), so
the kernel path CANNOT run as a single call today: _slot_indices raises to
the chunked fallback unless every row is full. Enabling the kernel path
requires either the split-call redesign (early rows chunked, late rows
kernel at uniform tlen = 4*budget, dropping the 0-3-token tail) or an
upstream kernel fix — pending the design decision (V10.7 §4e(8)).

Semantics note: the old chunked path's row content (clamp(-1->0) + an
explicit key-0 column) is itself a duplicate multiset that deviates from
the DENSE reference it was meant to reproduce — a row with n -1 slots puts
~n/K of its softmax mass on key 0 (early rows up to 95%). Both running
arms train on those historical numerics; the kernel path (whenever enabled)
would target the dense-set semantics instead.

Contract facts (probes 13g-13k13, 2026-12-01/02, glm53-ops-build):
- DSpark = pure sparse over selected keys; NO virtual sink, window params
  ignored; sinks=zeros(N) required by the API but semantically inert
- grad REQUIRES ori_topk_length (passing None -> EZ0037; the official md
  says the opposite); grad metadata=None
- CONTIGUITY IS LOAD-BEARING (the final wiring bug, 2026-12-02 23:29):
  the kernel reads operand strides literally — einsum-produced permuted
  views (q_abs from "bshc,hcd->bshd") produce silent garbage (rel 0.85)
  while the identical geometry+content passes with contiguous tensors
  (13k13-A). _SparseFlashMlaFn normalizes q_abs/kv/dout with
  .contiguous(); _slot_indices materializes the sliced idx.
- indices: K == tlen == L with NO -1s in the tensor (slice the slot axis
  to the uniform valid length). Kept -1s beyond tlen are safe at
  tlen=60 (P1) but crash or garbage at large tlen (13k8-A fftsplus
  fault; 13k6 MTE fault). Per-row varying tlen is broken upstream
  (13k3 P3/P4) — full failure catalog in _slot_indices
- layouts BSND/BSND, N2=1, D=512 (== kv_lora_rank), tvm=1 (TOPK_INDEX),
  softmax_scale = 256**-0.5, lse [B, N2, S, G] fp32
- Sq < Skv (split-call: late query rows over the full kv) is CORRECT
  (13k11-B/C, 13k13-A) once contiguity is enforced
- noise floor (no boost): out/grad rel ~0.006 at L=400 vs fp32; the
  full chain passes the standalone test (T1/T2/T3, 2026-12-02)

DESIGN A — split-call (user-approved 2026-12-02): v10_dsa._forward_sfmla
splits rows: [0, t0) via the chunked path (arm semantics, early rows),
[t0, S) via this module with fixed_tlen = L = index_topk (pool-token
width). Rows with n > L drop their 0-3 always_select_tail keys (the
approved semantics deviation vs the arm's chunked path). split_for_kernel()
computes t0 = the first row of the maximal suffix with n >= L.

Env:
- GLM53_V10_DSA_KERNEL: 0 = off (default; chunked path), 1 = on (split),
  "gate" = on + one-shot audit on first call (per process): sampled late
  rows vs an fp32 exact-semantics reference (first-L slots), abort to
  chunked path on mismatch
- GLM53_V10_DSA_KERNEL_ATOL / _RTOL: gate tolerances (default 2e-2)

Any exception inside the kernel path falls back to the chunked path with
a one-time loud warning — the kernel path must never kill a training run.
"""
import os
import threading
import warnings

import torch

_VENDOR_SENTINEL = "/usr/local/Ascend/cann-9.2.1/opp/vendors/dspark_master_transformer"
_LAZY = {"ok": None, "reason": ""}
_LOCK = threading.Lock()
_MD_CACHE = {}
_WARNED = {"fallback": False}


def sfmla_available():
    """Lazy availability probe (import + vendor tree sentinel)."""
    if _LAZY["ok"] is not None:
        return _LAZY["ok"]
    with _LOCK:
        if _LAZY["ok"] is not None:
            return _LAZY["ok"]
        try:
            import cann_ops_transformer as _cot  # noqa: F401
            if not os.path.isdir(_VENDOR_SENTINEL):
                _LAZY["reason"] = f"vendor tree missing: {_VENDOR_SENTINEL}"
                _LAZY["ok"] = False
            else:
                _LAZY["ok"] = True
        except Exception as e:  # pragma: no cover
            _LAZY["reason"] = f"import cann_ops_transformer failed: {e}"
            _LAZY["ok"] = False
    return _LAZY["ok"]


def _warn_fallback(exc):
    if not _WARNED["fallback"]:
        _WARNED["fallback"] = True
        warnings.warn(
            f"[v10_dsa_sfmla] kernel path failed ({exc!r}); falling back to "
            f"the chunked gather path for the rest of this run",
            RuntimeWarning, stacklevel=3)


def _disable(exc):
    """Kill the kernel path for the rest of the process (gate failure or
    runtime error) so later layers don't silently reuse a bad path."""
    _LAZY["ok"] = False
    _LAZY["reason"] = f"disabled after failure: {exc!r}"
    _warn_fallback(exc)


def _metadata(n_heads, S, S_kv, K, tlen, device):
    """Cached sparse_flash_mla_metadata for a (h, S_q, S_kv, K) geometry.

    S_q may be smaller than S_kv (split-call form: only late query rows
    go through the kernel, the full kv stays addressable).
    """
    key = (n_heads, S, S_kv, K, str(device))
    md = _MD_CACHE.get(key)
    if md is None:
        import cann_ops_transformer as cot
        md = cot.sparse_flash_mla_metadata(
            n_heads, 1, 512,
            batch_size=1, max_seqlen_q=S, max_seqlen_ori_kv=S_kv,
            ori_topk=K, cmp_topk=0, cmp_ratio=1,
            ori_mask_mode=0, cmp_mask_mode=0,
            ori_win_left=512, ori_win_right=0,
            layout_q="BSND", layout_kv="BSND",
            has_ori_kv=True, has_cmp_kv=False,
            ori_topk_length=tlen)
        _MD_CACHE[key] = md
    return md


def _canonical_strides(t):
    """Force packed row-major strides even across size-1 dims.

    torch's is_contiguous() ignores the stride of size-1 dims, so a view
    like [S,1,512].permute(1,0,2).unsqueeze(2) reports "contiguous" while
    carrying stride[0]=512 (lazy); the CANN tiling CheckContiguous reads
    stride[0] literally and requires the packed S*N*D for BSND — EZ0037
    "Ori_kv only support non-continuous keying on the 0-axis" (reproduced
    2026-12-02 .84 gate-run step 1: standalone fresh tensors pass, the
    trainer's permuted kv fails). reshape round-trip yields canonical
    strides without copying (dense) or with one copy (gapped).
    """
    expected = [1] * t.dim()
    acc = 1
    for d in range(t.dim() - 1, -1, -1):
        expected[d] = acc
        acc *= t.shape[d]
    if list(t.stride()) == expected:
        return t
    return t.reshape(-1).reshape(t.shape)


class _SparseFlashMlaFn(torch.autograd.Function):
    """autograd wrapper around the fused fwd/grad op pair.

    forward: out = SparseFlashMla(q_abs, kv_lat, slots)
    backward: (dq_abs, dkv_lat) = SparseFlashMlaGrad(q_abs, dout, out, lse)

    Everything else (W_K/W_V absorb matmuls) stays in standard autograd.
    Deterministic (kernel contract) — safe under reentrant checkpoint
    recompute.
    """

    @staticmethod
    def forward(ctx, q_abs, kv, idx, tlen, sinks, scale, md):
        import cann_ops_transformer as cot
        # LAYOUT GUARD: the raw op is only verified on contiguous operands
        # (probe 13k13-A vs the wiring test: identical geometry+content
        # passes contiguous and fails with einsum-produced permuted
        # views — the kernel reads strides literally). Normalize here —
        # including the size-1-dim lazy-stride case (.contiguous() alone
        # is a no-op there; see _canonical_strides).
        q_abs = _canonical_strides(q_abs.contiguous())
        kv = _canonical_strides(kv.contiguous())
        idx = _canonical_strides(idx.contiguous())
        out, lse = cot.sparse_flash_mla(
            q_abs, ori_kv=kv, sinks=sinks, metadata=md,
            softmax_scale=scale, cmp_ratio=1,
            ori_mask_mode=0, cmp_mask_mode=0,
            ori_win_left=512, ori_win_right=0,
            layout_q="BSND", layout_kv="BSND",
            return_softmax_lse=True, topk_value_mode=1,
            ori_sparse_indices=idx, ori_topk_length=tlen)
        ctx.save_for_backward(q_abs, kv, idx, tlen, out, lse)
        ctx.scale = scale
        return out

    @staticmethod
    def backward(ctx, dout):
        import cann_ops_transformer as cot
        q_abs, kv, idx, tlen, out, lse = ctx.saved_tensors
        res = cot.sparse_flash_mla_grad(
            _canonical_strides(q_abs), _canonical_strides(dout.contiguous()),
            out, lse,
            ori_kv=kv, cmp_kv=None,
            ori_sparse_indices=idx, cmp_sparse_indices=None,
            ori_topk_length=tlen,
            sinks=torch.zeros(q_abs.shape[2], dtype=torch.float32,
                              device=q_abs.device),
            softmax_scale=ctx.scale, cmp_ratio=1,
            ori_mask_mode=0, cmp_mask_mode=0,
            ori_win_left=512, ori_win_right=0,
            layout_q="BSND", layout_kv="BSND", metadata=None)
        # res: (dq, dori_kv, dcmp_kv, dsinks, ori_l1norm, cmp_l1norm)
        return res[0], res[1], None, None, None, None, None


def split_for_kernel(topk, min_slots):
    """Split-call decision (design A, V10.7 4e(8)): find the maximal row
    suffix where EVERY row has >= min_slots valid (>=0) slots.

    topk [B,S,K'] int (batch-major, B=1 trainer contract); returns
    (t0, nvalid) with t0 = the first row of that suffix (t0 == S when no
    row qualifies — caller must fall back). nvalid [B,S] int64 is
    returned so the caller can reuse it.

    Production geometry: rows [t0, S) have n in {L, L+1, L+2, L+3}
    (L = index_topk pool tokens; the 0-3 trailing slots are the
    always_select_tail keys the kernel call drops by design).
    """
    assert topk.dim() == 3 and topk.shape[0] == 1, \
        f"topk must be [1,S,K'], got {tuple(topk.shape)}"
    nvalid = (topk[0] >= 0).sum(dim=-1)                       # [S]
    ok = nvalid >= min_slots                                  # [S] bool
    # suffix-all-ok mask; exists iff the LAST row qualifies
    suff = ok.flip(0).cummin(dim=0).values.flip(0)            # [S] bool
    if not bool(suff[-1]):
        return int(topk.shape[1]), nvalid.unsqueeze(0)
    t0 = int(suff.nonzero()[0].item())
    return t0, nvalid.unsqueeze(0)


def _slot_indices(topk, allow_truncation=False, fixed_tlen=None):
    """[B,S,K'] int (-1-padded) -> kernel slots [B,S,1,K'] + tlen.

    SAFE-FORM GATE (probe matrix 13k/13k2-13k6, 2026-12-02). The op build
    (dspark master 8fc72845) is ONLY correct for:

      uniform tlen = L, every row having >= L valid keys, -1s strictly
      beyond position L (P1/P2, 13i/13j)  — or all rows exactly full
      (13k-F).

    Broken forms (NEVER feed these):
      - per-row VARYING tlen: the AIC s2 loop bound reads the m-block's
        FIRST row's tlen -> rows after a short first row lose columns
        (13k3 P3/P4, rel 0.94)
      - -1 slots INSIDE the tlen range: stale merge rows leak into the
        output (13k4 P5/P6 deterministic garbage; cold processes crash
        the AIVector core, 13k5/13k6 fftsplus/MTE faults)
      - VALID keys beyond tlen: MTE invalid-GM-address core fault
        (13k6 crash vs 13k7 pass) — beyond-tlen slots must be -1
      - a P7-style mixed geometry once "passed" only because the probe's
        NaN check skipped the corrupted rows — never trust that form.

    Production topk has varying row lengths (causal pools + tail), so a
    single full-sequence call degenerates (L = the global minimum row
    length). The split-call redesign (early rows chunked, late rows
    kernel at L = 4*budget, dropping the 0-3-token tail) or an upstream
    kernel fix is required to enable the kernel path — pending the
    design decision, see V10.7_DSA_FUSED_PLAN.md section 4e(8).
    """
    assert topk.dim() == 3, f"topk must be [B,S,K'], got {tuple(topk.shape)}"
    b, s, k = topk.shape
    t = topk.to(torch.int32)
    # safe form: uniform tlen = L = min per-row valid count; every row
    # keeps its FIRST L slots (pools first, tail/pad beyond). Rows whose
    # n > L lose their trailing (tail) keys — the option-(A) semantics.
    nvalid = (t >= 0).sum(dim=-1)                              # [B,S]
    l_min = int(nvalid.min())
    if fixed_tlen is not None:
        # split-call form: the caller picked L explicitly (design A:
        # L = index_topk pool tokens; rows with n > L drop their tail
        # keys BY DESIGN). Every row must have at least L valid slots.
        if l_min < fixed_tlen:
            raise ValueError(
                f"sfmla safe-form gate: row with {l_min} valid slots < "
                f"fixed_tlen={fixed_tlen}; falling back to chunked path")
        l_min = fixed_tlen
    if l_min <= 0:
        raise ValueError(
            "sfmla safe-form gate: a topk row has no valid slots; "
            "falling back to chunked path")
    if l_min < k and not allow_truncation and fixed_tlen is None:
        # NEVER silently compute truncated semantics: without the explicit
        # option-(A) opt-in the kernel path must fall back to chunked.
        raise ValueError(
            f"sfmla safe-form gate: varying row lengths (min {l_min} of "
            f"{k} slots) would truncate every row to {l_min} slots — "
            "pass allow_truncation=True or fixed_tlen=L (split-call "
            "option A) or fix upstream; falling back to chunked path")
    # SLICE the slot axis to L: the op call carries K = L = tlen with NO
    # -1s anywhere in the tensor. Kept -1s are fine at tlen=60 (P1) but
    # crash or garbage at large tlen (13k8-A / wiring test: fftsplus fault
    # or rel 0.85); the only large-K validated form is K == tlen with
    # unique keys (golden envelope 50..5120, 13k-F K=516).
    # .contiguous(): the last-dim slice is a strided view; the raw op is
    # verified correct on this geometry/content (13k13-A) so the module
    # must hand it the same contiguous layout the probes used.
    idx = t[..., :l_min].contiguous().unsqueeze(2)             # [B,S,1,L]
    tlen = torch.full((b, s, 1), l_min, dtype=torch.int32,
                      device=topk.device)                      # uniform L
    return idx, tlen


def dsa_sfmla_forward(q_abs, kv_lat, topk, scale, allow_truncation=False,
                      fixed_tlen=None):
    """Kernel attention on the absorbed geometry.

    q_abs  [B,Sq,h,512] bf16 (q_nope @ W_K, BSND)
    kv_lat [B,Skv,1,512] bf16 (shared latent, BSND with N2=1); Skv >= Sq
    (split-call form: late query rows only, full kv addressable)
    topk   [B,Sq,K'] int32 with -1 padding
    fixed_tlen: explicit uniform tlen (design A: the pool-token width);
    every row must have >= fixed_tlen valid slots.
    Returns out_lat [B,Sq,h,512] bf16.
    """
    import cann_ops_transformer as cot  # noqa: F401  (presence check)
    b, sq, h, d = q_abs.shape
    assert d == 512, f"kernel D must be 512 (kv_lora_rank), got {d}"
    assert kv_lat.shape[:1] == (b,) and kv_lat.shape[2:] == (1, 512) \
        and kv_lat.shape[1] >= sq, tuple(kv_lat.shape)
    assert b == 1, "trainer contract: B=1"
    idx, tlen = _slot_indices(topk, allow_truncation, fixed_tlen)
    K = idx.shape[-1]
    sinks = torch.zeros(h, dtype=torch.float32, device=q_abs.device)
    md = _metadata(h, sq, kv_lat.shape[1], K, tlen, q_abs.device)
    return _SparseFlashMlaFn.apply(q_abs, kv_lat, idx, tlen, sinks, scale, md)


def absorbed_sfmla(q_nope, w_k, w_v, kv_lat, topk, scale,
                   allow_truncation=False, fixed_tlen=None):
    """Full absorbed-recast step (BSND in/out at the [B,S,..] level).

    q_nope [B,Sq,h,256] bf16; w_k/w_v [h,256,512] bf16 (views of
    kv_b_proj.weight); kv_lat [B,Skv,1,512] bf16 (Skv >= Sq); topk
    [B,Sq,K'] int32. Returns out [B,Sq,h,256] bf16 (= out_lat @ w_v)
    with standard autograd through the absorb matmuls (grads flow into
    w_k/w_v/kv_lat/q_nope). allow_truncation / fixed_tlen: option-(A)
    opt-ins — see _slot_indices.
    """
    q_abs = torch.einsum("bshc,hcd->bshd", q_nope, w_k)     # [B,S,h,512]
    out_lat = dsa_sfmla_forward(q_abs, kv_lat, topk, scale,
                                allow_truncation, fixed_tlen)  # [B,S,h,512]
    return torch.einsum("bshd,hvd->bshv", out_lat, w_v)      # [B,S,h,256]


def kernel_mode():
    """Resolve GLM53_V10_DSA_KERNEL: False | True | 'gate'."""
    v = os.environ.get("GLM53_V10_DSA_KERNEL", "0").strip().lower()
    if v in ("1", "on", "true"):
        return True
    if v in ("gate", "check", "audit"):
        return "gate"
    return False


def gate_tolerances():
    return (float(os.environ.get("GLM53_V10_DSA_KERNEL_ATOL", "2e-2")),
            float(os.environ.get("GLM53_V10_DSA_KERNEL_RTOL", "2e-2")))


def gate_check(out_kernel, out_ref, tag=""):
    """Shape-asserted allclose (probe 13j lesson: silent broadcast lies)."""
    assert out_kernel.shape == out_ref.shape, (
        f"gate shape mismatch {tuple(out_kernel.shape)} vs "
        f"{tuple(out_ref.shape)} {tag}")
    assert out_kernel.dtype == out_ref.dtype, (
        f"gate dtype mismatch {out_kernel.dtype} vs {out_ref.dtype} {tag}")
    atol, rtol = gate_tolerances()
    ok = torch.allclose(out_kernel.float(), out_ref.float(),
                        atol=atol, rtol=rtol)
    if not ok:
        d = (out_kernel.float() - out_ref.float()).abs()
        raise AssertionError(
            f"sfmla gate FAIL {tag}: maxdiff={d.max().item():.4g} "
            f"(|ref|max={out_ref.float().abs().max().item():.4g}, "
            f"atol={atol}, rtol={rtol})")
    return True
