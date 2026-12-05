#!/usr/bin/env python
"""V11a HSM (hidden-state mixing) — vendor + schedule + knobs.

Design contract: docs/V11_HSM_DESIGN.md (v3, reuse-first; section refs §n).
Production geometry (§2/§4): two-candidate pool per hop k>=2 —
    older  = teacher-aligned state dec[t+k-1] (slice + zero-pad tail; the
             zero rows fall back to newest via the upstream built-in guard)
    newest = the chain's own h_prev = d_{k-1}
Negative space (§3): diag/eval paths never enter this module — they measure
serving geometry.

Vendored from Megatron-LM main
megatron/core/models/multi_token_prediction.py `_mix_hidden_state_history`
(:107-160 there, d38c287 lineage). The container's mcore 0.18.2 tree has no
`mtp_hsm` — vendoring is the only reuse form (§12a).

Documented deltas from upstream — exactly four (§4 v3 revision):
  1. p_newest: Optional[float] kwarg. None keeps the upstream draw law
     bit-identical (torch.randint over older+newest, same RNG consumption);
     set, it is a Bernoulli bias toward newest with the remainder uniform
     over the older states. The §4b schedule rides on this knob; the vendor
     core math (invalid-row guard / gather / where) is untouched.
  2. num_older==1 fast path: our pool always has a single older candidate,
     so the [1,S,B,H] stack-gather (+index expand transient, 1.34G at
     S=131072) collapses to a direct where(). Upstream-equivalent by
     clamp_max(0)==0 -> gather == older[0] (T1.1 asserts the identity).
  3. mcore import guard: tensor_parallel resolves lazily; on mcore-less
     hosts (workstation CPU pytest, §13 T1) the rng tracker stub reports
     uninitialized -> the upstream nullcontext branch, and the pg helpers
     degrade to single-owner. Test-env only: with mcore present the
     upstream path runs verbatim (zero production behavior change).
  4. NPU rng-context override: under npu_shim, mcore's fork() cannot
     switch generator states — every tracker.fork() draws from the
     AMBIENT stream (probe_rng_streams_83.py 2026-12-01: fork draws ==
     the ambient continuation, a==amb2b; no stored seed is installed).
     tracker.add() does store real seeded states (shimmed
     torch.cuda.get_rng_state/manual_seed), so on NPU hosts the vendored
     fn drives torch.npu set/get_rng_state directly with fork()'s exact
     semantics (switch -> draw -> write advanced state back -> restore
     ambient; probe_rng_primitive_83.py verifies the primitive restores
     sequences bitwise). The switch is device-qualified to the mix's
     draw device (probe_rng_device_83.py). Non-NPU mcore hosts keep the
     upstream fork().

RNG (mcore-faithful, upstream :82-104): draws run on the dedicated,
checkpointable 'mtp-hsm-rng' stream — seed = initial_seed + 2^40 +
dp_rank, one per distinct-data rank; TP/CP peers share it, isolated
from the ambient stream. register_hsm_rng_tracker() creates it beside
model_parallel_cuda_manual_seed (trainer/harness); mix_hop_input
prefers it when registered. Unregistered hosts fall back exactly as
before (mcore-less -> nullcontext; otherwise the DP stream). On NPU
the fork is driven directly (delta 4): npu_shim breaks mcore's
_set_cuda_rng_state, so the vendored fn switches states via
torch.npu set/get_rng_state — probe-verified bitwise.
"""
import os
from contextlib import contextmanager, nullcontext
from fractions import Fraction

import torch

# ---- delta 3: mcore import guard (test-env fallback only) ----
try:
    from megatron.core import tensor_parallel as _tp
except Exception:                                   # no mcore / no CANN
    _tp = None


def _pg_size(group):
    if group is None:
        return 1
    return torch.distributed.get_world_size(group)


def _pg_rank(group):
    if group is None:
        return 0
    return torch.distributed.get_rank(group)


class _NoRngTracker:
    """mcore-less stand-in: is_initialized() False -> upstream nullcontext."""

    @staticmethod
    def is_initialized():
        return False


def _rng_tracker():
    if _tp is not None:
        return _tp.get_cuda_rng_tracker()
    return _NoRngTracker


def _dp_tracker_name():
    if _tp is not None:
        return _tp.get_data_parallel_rng_tracker_name()
    return "data-parallel-rng"      # unreachable: stub is never initialized


# ---- mcore :82-104: dedicated, checkpointable HSM RNG stream ----
_HSM_RNG_NAME = 'mtp-hsm-rng'
_HSM_RNG_SEED_OFFSET = 1 << 40
_HSM_RNG_READY = False


def register_hsm_rng_tracker(initial_seed, dp_rank=0):
    """Upstream _initialize_hidden_state_mixing_rng_tracker, same law.

    One dedicated HSM stream per distinct-data rank: seed =
    (initial_seed + 2^40 + dp_rank) % (2**63 - 1) — upstream reads
    torch.cuda.initial_seed() at model-init time; callers pass the seed
    they gave model_parallel_cuda_manual_seed (identical value right
    after that call). TP/CP peers share the stream (same dp_rank ->
    same seed -> identical draws); GTP peers carry distinct
    microbatches and would get distinct streams (we run no GTP).
    Idempotent. Returns False — leaving mix_hop_input on the DP-stream
    fallback — where megatron's tracker is unavailable or uninitialized
    (CPU pytest, pre-init hosts).
    """
    global _HSM_RNG_READY
    if _HSM_RNG_READY:
        return True
    try:
        tracker = _rng_tracker()
        if not tracker.is_initialized():
            return False
        if _HSM_RNG_NAME not in tracker.get_states():
            seed = (int(initial_seed) + _HSM_RNG_SEED_OFFSET
                    + int(dp_rank)) % (2**63 - 1)
            tracker.add(_HSM_RNG_NAME, seed)
        _HSM_RNG_READY = True
        return True
    except Exception:
        return False


def _npu_available():
    try:
        return torch.npu.is_available()
    except Exception:
        return False


@contextmanager
def _npu_tracker_fork(tracker, name, device):
    """mcore fork() semantics on working NPU primitives (delta 4).

    switch -> draw -> write the advanced state back -> restore the
    ambient state. mcore's own fork() no-ops under npu_shim
    (probe_rng_streams_83.py 2026-12-01: every fork drew the ambient
    continuation, a==amb2b), while tracker.add() stores real seeded
    states through the shimmed torch.cuda.get_rng_state/manual_seed.
    Driving torch.npu set/get_rng_state directly restores the upstream
    stream contract on this platform.

    device-qualified: the mix draws on `device` (torch.rand(device=...)
    uses that device's generator), so the switch must target the SAME
    device — otherwise a non-current draw device would silently fall
    back to an un-switched generator (the no-op fork all over again).
    probe_rng_device_83.py verifies device-kwarg restore is bitwise.
    """
    orig = torch.npu.get_rng_state(device=device)
    torch.npu.set_rng_state(tracker.states_[name], device=device)
    try:
        yield
    finally:
        tracker.states_[name] = torch.npu.get_rng_state(device=device)
        torch.npu.set_rng_state(orig, device=device)


def _hsm_rng_context(rng_tracker_name, device):
    """Resolve the vendored mix's draw context (upstream fork law).

    Uninitialized tracker (CPU pytest, pre-init) -> nullcontext, as
    upstream. NPU hosts -> _npu_tracker_fork (delta 4: the platform's
    fork is a no-op), targeting the mix's draw `device`. Other mcore
    hosts -> upstream fork() verbatim. Unknown stream name raises,
    exactly like upstream fork().
    """
    tracker = _rng_tracker()
    if not tracker.is_initialized():
        return nullcontext()
    name = rng_tracker_name or _dp_tracker_name()
    if name not in tracker.get_states():
        raise Exception(f"cuda rng state {name} is not added")
    if _npu_available():
        return _npu_tracker_fork(tracker, name, device)
    return tracker.fork(name)


def _mix_hidden_state_history(
    older_hidden_states,            # [num_older, S, B, H]
    newest_hidden_state,            # [S, B, H]
    *,
    sequence_parallel=False,
    tp_group=None,
    cp_group=None,
    rng_tracker_name=None,
    p_newest=None,                  # delta 1
):
    """Select one accumulated hidden state independently for every token.

    Upstream docstring (mcore multi_token_prediction.py): draw one
    reproducible mask for this DP replica's full logical sequence, then
    give each SP/CP token owner a disjoint slice. TP ranks with replicated
    sequence positions continue to use the same selections.
    """
    assert older_hidden_states.size(0) > 0, \
        "Hidden State Mixing requires an older state."
    num_older_states = older_hidden_states.size(0)
    num_states = num_older_states + 1

    sequence_length, batch_size, hidden_size = newest_hidden_state.shape
    sequence_parallel_size = _pg_size(tp_group) if sequence_parallel else 1
    sequence_parallel_rank = _pg_rank(tp_group) if sequence_parallel else 0
    context_parallel_size = _pg_size(cp_group)
    context_parallel_rank = _pg_rank(cp_group)
    sequence_owner_count = sequence_parallel_size * context_parallel_size
    sequence_owner_rank = (context_parallel_rank * sequence_parallel_size
                           + sequence_parallel_rank)

    device = newest_hidden_state.device
    rng_context = _hsm_rng_context(rng_tracker_name, device)
    draw_shape = (1, sequence_owner_count * sequence_length, batch_size, 1)
    with rng_context:
        if p_newest is None:
            # upstream draw law — bit-identical RNG consumption
            all_indices = torch.randint(num_states, draw_shape, device=device)
        else:
            # delta 1: Bernoulli(p_newest) toward newest, uniform among older
            all_is_newest = torch.rand(draw_shape, device=device).lt(p_newest)
            all_older_indices = (
                torch.randint(num_older_states, draw_shape, device=device)
                if num_older_states > 1 else None
            )
    owner_start = sequence_owner_rank * sequence_length
    if p_newest is None:
        indices = all_indices[:, owner_start:owner_start + sequence_length]
        selected_is_newest = indices.eq(num_older_states)
    else:
        selected_is_newest = all_is_newest[:, owner_start:
                                           owner_start + sequence_length]

    if num_older_states == 1:
        # delta 2: single older candidate — skip the stack gather entirely
        # (upstream-equivalent: clamp_max(0)==0 -> gather == older[0]).
        invalid_locations = ~older_hidden_states[0].any(dim=-1, keepdim=True)
        use_newest = selected_is_newest.squeeze(0) | invalid_locations
        return torch.where(use_newest, newest_hidden_state,
                           older_hidden_states[0])

    # ---- upstream body verbatim (num_older > 1; T1 exercises this path) ----
    if p_newest is None:
        older_indices = indices.clamp_max(num_older_states - 1)
    else:
        older_indices = all_older_indices[:, owner_start:
                                          owner_start + sequence_length]
    invalid_locations = ~older_hidden_states.any(dim=-1, keepdim=True)
    selected_is_invalid = torch.gather(invalid_locations, dim=0,
                                       index=older_indices)
    use_newest = selected_is_newest | selected_is_invalid
    selected_older = torch.gather(
        older_hidden_states, dim=0,
        index=older_indices.expand(-1, -1, -1, hidden_size)
    )
    return torch.where(
        use_newest.expand_as(selected_older),
        newest_hidden_state.unsqueeze(0), selected_older
    ).squeeze(0)


# ---- §4b schedules (Fraction-exact; T1.5 asserts the table) ----
def _sched_p_own(k, sched, p_own):
    """Per-hop P(own state) — exact Fraction for unif/esr, float for const.

    unif  : (k-1)/k  — uniform-history marginal (mcore semantics)
    esr   : 1 - prod_{j=0}^{k-2} 2^j/(2^j+1) — modelopt sparse_replace
            cumulative-dilution semantics (hf_eagle.py num_to_replace)
    const : P_OWN (schedule-free constant)
    """
    if sched == "unif":
        return Fraction(k - 1, k)
    if sched == "esr":
        keep = Fraction(1)
        for j in range(k - 1):
            keep *= Fraction(2 ** j, 2 ** j + 1)
        return 1 - keep
    if sched == "const":
        return float(p_own)
    raise ValueError(f"unknown HSM sched: {sched!r} (unif|esr|const)")


# ---- §6 knobs ----
def hsm_enabled():
    """Parse GLM53_V10_HSM* env -> None (off, gate 1) or (sched, p_own)."""
    if os.environ.get("GLM53_V10_HSM", "0") != "1":
        return None
    sched = os.environ.get("GLM53_V10_HSM_SCHED", "unif")
    if sched not in ("unif", "esr", "const"):
        raise ValueError(
            f"GLM53_V10_HSM_SCHED must be unif|esr|const, got {sched!r}")
    p_own = float(os.environ.get("GLM53_V10_HSM_P_OWN", "1.0"))
    if not (0.0 <= p_own <= 1.0):
        raise ValueError(f"GLM53_V10_HSM_P_OWN out of [0,1]: {p_own}")
    return (sched, p_own)


# ---- per-step observed own-fraction accumulator (§7 dashboard; the
# trainer's rank-0 log line reads it via hsm_stats_line) ----
_LAST_OWN = []
_OBS_TARGET = 4096        # sampled equality probe: ~4k rows at any S
                          # (±0.008 at 6 sigma) — dashboard-grade, cheap


def hsm_stats_line():
    """'0.50/0.67/0.75/0.80' — observed own-fractions of the latest step.

    Empty string when nothing mixed (HSM off / K=1) — the log line omits.
    """
    return "/".join(f"{v:.2f}" for v in _LAST_OWN)


def mix_hop_input(h_prev, dec, k, hsm_cfg, tp_group=None):
    """§4 sketch glue: hop-k chain input = vendor mix of the two candidates.

    Short-circuits before touching any tensor when the schedule resolves
    to p_own >= 1.0 (const P_OWN=1.0 -> gate 2 structural identity: h_prev
    returned verbatim, zero memory, zero RNG draws).
    hsm_cfg None (HSM=0) never reaches here — the trainer-side branch is
    gate 1.
    Draws prefer the dedicated 'mtp-hsm-rng' stream when registered
    (mcore :82-104); otherwise the vendored DP-stream default.
    """
    sched, p_own = hsm_cfg
    p = _sched_p_own(k, sched, p_own)
    if k == 2:
        del _LAST_OWN[:]                       # new step, fresh accumulator
    if float(p) >= 1.0:
        _LAST_OWN.append(1.0)
        return h_prev
    # teacher-aligned slice + zero-pad tail (§4 sketch; the zero rows fall
    # back to newest via the upstream invalid-row guard)
    th = torch.cat([dec[k - 1:], torch.zeros_like(dec[:k - 1])])
    h_in = _mix_hidden_state_history(
        th.unsqueeze(0), h_prev,
        tp_group=tp_group, p_newest=float(p),
        rng_tracker_name=_HSM_RNG_NAME if _HSM_RNG_READY else None,
    )
    # observed own-fraction: sampled bitwise-equality probe against h_prev
    # (rows selected as newest are exact copies; catches RNG/TP divergence
    # in the field — T2.3/T2.4 read this from the logs). Adaptive stride
    # keeps ~4k sampled rows at any S (S=2048 -> stride 1, 131072 -> 32).
    with torch.no_grad():
        _stride = max(1, h_prev.shape[0] // _OBS_TARGET)
        _obs = float((h_in[::_stride] == h_prev[::_stride])
                     .all(dim=-1).float().mean())
    _LAST_OWN.append(_obs)
    return h_in
