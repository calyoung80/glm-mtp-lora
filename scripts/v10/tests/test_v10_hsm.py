#!/usr/bin/env python
"""T1 unit tests for v10_hsm — docs/V11_HSM_DESIGN.md §13, tier T1.

Runs on the workstation CPU (no mcore needed — the delta-3 import guard
falls back to the nullcontext RNG branch; single-owner pg shims) or inside
the training container:
    cd scripts/v10/tests && python -m pytest test_v10_hsm.py -q
"""
import os
import sys
from fractions import Fraction

import torch

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from v10_hsm import (_mix_hidden_state_history, _sched_p_own, hsm_enabled,
                     mix_hop_input)


def _pair(seed=0, S=64, B=1, H=8):
    g = torch.Generator().manual_seed(seed)
    older = torch.randn(1, S, B, H, generator=g)
    newest = torch.randn(S, B, H, generator=g)
    return older, newest


def test_t1_1_upstream_draw_law():
    """p_newest=None: the fast path (num_older==1) and the verbatim upstream
    body (num_older>1) both reproduce the upstream index law exactly —
    randint(num_states).eq(num_older_states) | invalid-rows -> newest."""
    older, newest = _pair()
    torch.manual_seed(123)
    out = _mix_hidden_state_history(older, newest)          # fast path
    torch.manual_seed(123)
    ref_idx = torch.randint(2, (1, older.shape[1], 1, 1))   # upstream draw
    sel = ref_idx.eq(1).squeeze(0)                          # [S,B,1]
    inv = ~older[0].any(dim=-1, keepdim=True)
    ref = torch.where(sel | inv, newest, older[0])
    assert torch.equal(out, ref), "fast path diverged from upstream law"

    # verbatim body: 3 older candidates, same law with gather
    g = torch.Generator().manual_seed(9)
    stack = torch.randn(3, 64, 1, 8, generator=g)
    new3 = torch.randn(64, 1, 8, generator=g)
    torch.manual_seed(77)
    out3 = _mix_hidden_state_history(stack, new3)
    torch.manual_seed(77)
    idx3 = torch.randint(4, (1, 64, 1, 1))
    sel3 = idx3.eq(3)
    old3 = idx3.clamp_max(2)
    inv3 = ~stack.any(dim=-1, keepdim=True)
    inv_sel = torch.gather(inv3, dim=0, index=old3)
    use_new = sel3 | inv_sel
    sel_older = torch.gather(stack, dim=0, index=old3.expand(-1, -1, -1, 8))
    ref3 = torch.where(use_new.expand_as(sel_older),
                       new3.unsqueeze(0), sel_older).squeeze(0)
    assert torch.equal(out3, ref3), "verbatim body diverged from upstream law"


def test_t1_2_bias_endpoints():
    """p_newest=1.0 -> newest everywhere; p_newest=0.0 -> older everywhere
    (no invalid rows); wrapper short-circuit: const P_OWN=1.0 returns h_prev
    IS h_prev (gate 2 structural — zero tensors touched)."""
    older, newest = _pair()
    assert torch.equal(
        _mix_hidden_state_history(older, newest, p_newest=1.0), newest)
    assert torch.equal(
        _mix_hidden_state_history(older, newest, p_newest=0.0), older[0])
    dec = torch.randn(32, 1, 8)
    hp = torch.randn(32, 1, 8)
    assert mix_hop_input(hp, dec, 3, ("const", 1.0)) is hp


def test_t1_3_zero_pad_fallback():
    """Zero-pad tail rows (the th slice geometry) fall back to newest via
    the upstream invalid-row guard — even at p_newest=0.0."""
    older, newest = _pair()
    older = older.clone()
    older[0, -7:] = 0.0
    out = _mix_hidden_state_history(older, newest, p_newest=0.0)
    assert torch.equal(out[-7:], newest[-7:]), "pad rows must take newest"
    assert torch.equal(out[:-7], older[0][:-7])


def test_t1_4_grad_dual_path():
    """Gradient flows through exactly the selected side: p=1.0 -> newest
    only; p=0.0 -> older only (keep/~keep masks are exact)."""
    older, newest = _pair()
    a = older.detach().requires_grad_(True)
    b = newest.detach().requires_grad_(True)
    _mix_hidden_state_history(a, b, p_newest=1.0).sum().backward()
    assert b.grad is not None and b.grad.abs().sum() > 0
    assert a.grad is None or a.grad.abs().sum() == 0
    a2 = older.detach().requires_grad_(True)
    b2 = newest.detach().requires_grad_(True)
    _mix_hidden_state_history(a2, b2, p_newest=0.0).sum().backward()
    assert a2.grad is not None and a2.grad.abs().sum() > 0
    assert b2.grad is None or b2.grad.abs().sum() == 0


def test_t1_5_schedule_fractions():
    """Fraction-exact schedule table (§4b) — no float-product drift."""
    assert _sched_p_own(2, "unif", None) == Fraction(1, 2)
    assert _sched_p_own(3, "unif", None) == Fraction(2, 3)
    assert _sched_p_own(4, "unif", None) == Fraction(3, 4)
    assert _sched_p_own(5, "unif", None) == Fraction(4, 5)
    assert _sched_p_own(2, "esr", None) == Fraction(1, 2)
    assert _sched_p_own(3, "esr", None) == Fraction(2, 3)
    assert _sched_p_own(4, "esr", None) == Fraction(11, 15)
    assert _sched_p_own(5, "esr", None) == Fraction(103, 135)
    assert _sched_p_own(7, "const", 0.5) == 0.5


def test_t1_6_statistical_frequency():
    """Bernoulli bias law: observed own-fraction == p_newest +/- 0.01 at
    200k tokens (6-sigma margin ~0.007)."""
    S = 200_000
    g = torch.Generator().manual_seed(3)
    older = torch.randn(1, S, 1, 4, generator=g)
    newest = torch.randn(S, 1, 4, generator=g)
    torch.manual_seed(11)
    out = _mix_hidden_state_history(older, newest, p_newest=0.7)
    own = (out == newest).all(dim=-1).float().mean().item()
    assert abs(own - 0.7) < 0.01, f"own fraction drifted: {own}"


def test_t1_7_reproducibility():
    """Same seed -> bitwise-identical selection (both draw laws)."""
    older, newest = _pair(seed=7)
    torch.manual_seed(42)
    a = _mix_hidden_state_history(older, newest, p_newest=0.5)
    torch.manual_seed(42)
    b = _mix_hidden_state_history(older, newest, p_newest=0.5)
    assert torch.equal(a, b)
    torch.manual_seed(42)
    c = _mix_hidden_state_history(older, newest)
    torch.manual_seed(42)
    d = _mix_hidden_state_history(older, newest)
    assert torch.equal(c, d)


def test_t1_8_knob_parsing():
    """Env matrix: off -> None; defaults unif/1.0; const carries P_OWN;
    unknown sched raises."""
    env = os.environ
    for k in ("GLM53_V10_HSM", "GLM53_V10_HSM_SCHED",
              "GLM53_V10_HSM_P_OWN"):
        env.pop(k, None)
    assert hsm_enabled() is None
    env["GLM53_V10_HSM"] = "1"
    assert hsm_enabled() == ("unif", 1.0)
    env["GLM53_V10_HSM_SCHED"] = "esr"
    assert hsm_enabled() == ("esr", 1.0)
    env["GLM53_V10_HSM_SCHED"] = "const"
    env["GLM53_V10_HSM_P_OWN"] = "0.5"
    assert hsm_enabled() == ("const", 0.5)
    env["GLM53_V10_HSM_P_OWN"] = "1.5"
    try:
        hsm_enabled()
        raise AssertionError("P_OWN=1.5 must raise")
    except ValueError:
        pass
    env["GLM53_V10_HSM_SCHED"] = "bogus"
    try:
        hsm_enabled()
        raise AssertionError("bogus sched must raise")
    except ValueError:
        pass
    for k in ("GLM53_V10_HSM", "GLM53_V10_HSM_SCHED",
              "GLM53_V10_HSM_P_OWN"):
        env.pop(k, None)


def test_t1_9_tail_immunity():
    """§13 T2.5 at unit level: the teacher slice's zero-pad tail (LAST
    k-1 rows of th — rows whose target t+k-1 falls beyond S) must fall
    back to own via the upstream invalid-row guard — no zero rows may
    leak into the chain input, at any schedule and any draw."""
    g = torch.Generator().manual_seed(5)
    dec = torch.randn(128, 1, 8, generator=g)
    h_prev = torch.randn(128, 1, 8, generator=g)
    for sched, p in (("unif", 1.0), ("esr", 1.0), ("const", 0.0),
                     ("const", 0.3)):
        for k in (2, 3, 5):
            torch.manual_seed(k * 10)
            h_in = mix_hop_input(h_prev, dec, k, (sched, p))
            assert torch.equal(h_in[-(k - 1):], h_prev[-(k - 1):]), \
                f"tail leak: sched={sched} p={p} k={k}"
            # zero rows anywhere in the output are a leak by definition
            assert not (h_in == 0).all(dim=-1).any(), \
                f"zero row leaked: sched={sched} p={p} k={k}"


def test_t1_10_rng_stream_registration():
    """mcore :82-104 contract, fallback side: without an initialized
    megatron tracker, register_hsm_rng_tracker returns False (idempotent
    no-op), _HSM_RNG_READY stays False, and the wrapper keeps mixing on
    the vendored default stream — CPU/pytest hosts never regress. The
    registered path (True + dedicated 'mtp-hsm-rng' fork) is exercised
    on the .83 T2 rig, where the harness asserts it."""
    from v10_hsm import register_hsm_rng_tracker, _HSM_RNG_READY
    ok = register_hsm_rng_tracker(1234, dp_rank=0)
    if ok:
        # tracker present AND initialized (not the pytest env) —
        # assert idempotency and let the rig cover the rest
        assert register_hsm_rng_tracker(1234, dp_rank=0)
        return
    assert ok is False
    assert not _HSM_RNG_READY
    g = torch.Generator().manual_seed(7)
    dec = torch.randn(64, 1, 8, generator=g)
    h_prev = torch.randn(64, 1, 8, generator=g)
    torch.manual_seed(11)
    h_in = mix_hop_input(h_prev, dec, 3, ("unif", 1.0))
    assert h_in.shape == h_prev.shape
    assert not (h_in == 0).all(dim=-1).any()
