#!/usr/bin/env python
"""T2 NPU smoke harness for V11a HSM — .83 instance (dies 8-15).

Same contract as the .84 harness (docs/V11_HSM_DESIGN.md section 13);
paths under /data/v83work. Die restriction comes from the OUTER docker
exec env (ASCEND_RT_VISIBLE_DEVICES=8..15) or, if that misbehaves, set
V11_SMOKE_DEV_BASE=8 to address npu:(local+8) directly.

Usage (inside the .83 smoke container):
  docker exec -e ASCEND_RT_VISIBLE_DEVICES=8,9,10,11,12,13,14,15 \
      -e PYTHONPATH=/data/v83work/mcore0182-src \
      -e GLM53_V10_TV_W=0.9 -e GLM53_V10_HSM=0 \
      -e V11_SMOKE_TREE=/data/v83work/glm-mtp-lora \
      glm53-train-v83-smoke \
      python3 -m torch.distributed.run --nproc_per_node=8 \
          --master_port=29717 /data/v83work/test_v11_smoke_83.py

Gate matrix (env-driven; the outer driver diffs outputs bitwise):
  T2.1  tag-tree   HSM=0            -> baseline
  T2.1b v11a-tree  HSM=0            -> must equal T2.1 bitwise
  T2.2  v11a-tree  HSM=1 const 1.0  -> must equal T2.1 bitwise
  T2.3  v11a-tree  HSM=1 unif       -> finite loss, own-fraction ~ (k-1)/k
  T2.4  any TP>1 run: identical loss/hsm stats on all ranks
"""
import os
import sys

os.environ.setdefault("TORCHDYNAMO_DISABLE", "1")

TREE = os.environ.get("V11_SMOKE_TREE",
                      "/data/v83work/glm-mtp-lora-v11a")
HERE = os.path.join(TREE, "scripts", "v10")
sys.path.insert(0, HERE)

import torch  # noqa: E402

from launch_ce_gate import npu_shim  # noqa: E402
from v10_config import vendor_config  # noqa: E402
from v10_model import build_v10_model  # noqa: E402

S = int(os.environ.get("V11_SMOKE_S", "2048"))
LAYERS = int(os.environ.get("V11_SMOKE_LAYERS", "4"))
SEED = 1234
DEV_BASE = int(os.environ.get("V11_SMOKE_DEV_BASE", "0"))


class TinyMaskedBatcher:
    """Synthetic batch with the loss_mask contract: last ~1.5% of rows
    trainable (exercises row_sel at B=1 — the production config)."""

    def __init__(self, bsz, seq, vocab, dev, seed=77):
        self.bsz, self.seq, self.vocab, self.dev = bsz, seq, vocab, dev
        self.g = torch.Generator().manual_seed(seed)

    def next_batch(self):
        ids = torch.randint(1, self.vocab, (self.bsz, self.seq),
                            generator=self.g)
        n_mask = max(8, self.seq // 64)
        mask = torch.zeros(self.bsz, self.seq, dtype=torch.bool)
        mask[:, self.seq - n_mask:] = True
        return {"input_ids": ids.to(self.dev),
                "labels": torch.roll(ids, -1, dims=1).to(self.dev),
                "position_ids": torch.zeros_like(ids).to(self.dev),
                "loss_mask": mask.to(self.dev)}


def main():
    local = int(os.environ.get("LOCAL_RANK", "0"))
    torch.npu.set_device(local + DEV_BASE)   # base=0 (mask) | 8 (direct)
    npu_shim()
    import torch.distributed as dist
    world = int(os.environ.get("WORLD_SIZE", "1"))
    rank = int(os.environ.get("RANK", "0"))
    if not dist.is_initialized():
        os.environ.setdefault("MASTER_ADDR", "127.0.0.1")
        os.environ.setdefault("MASTER_PORT", "29717")
        dist.init_process_group(backend="hccl", init_method="env://",
                                world_size=world, rank=rank)
    from megatron.core import parallel_state
    if not parallel_state.model_parallel_is_initialized():
        parallel_state.initialize_model_parallel(
            tensor_model_parallel_size=world)
    from megatron.core.tensor_parallel.random import \
        model_parallel_cuda_manual_seed
    model_parallel_cuda_manual_seed(SEED)
    # ---- mcore :82-104 faithful: dedicated 'mtp-hsm-rng' stream for HSM
    # draws (isolated from the DP stream; TP peers share it). Registered
    # before the loss; HSM=1 runs assert it took — no silent DP fallback.
    if os.environ.get("GLM53_V10_HSM", "0") == "1":
        from v10_hsm import register_hsm_rng_tracker
        try:
            from megatron.core import parallel_state as _mps_hsm
            _dp_rank = _mps_hsm.get_data_parallel_rank()
        except Exception:
            _dp_rank = 0
        assert register_hsm_rng_tracker(SEED, dp_rank=_dp_rank), \
            "mtp-hsm-rng registration failed (tracker.add under shim?)"

    from v10_trainer import _chain_ce_loss  # the production surface

    vc = vendor_config()
    model, cfg = build_v10_model(vc=vc, num_layers=LAYERS, device="npu",
                                 mtp=True, max_seq_len=S, tp_size=world)
    model.eval()
    # fixed random init — fill_model skipped (code gates need identical
    # weights, not trained ones). 2-D normal(0.02); 1-D norm SCALES = 1
    # (zeroing gamma made the teacher output all-zero in v2, which tripped
    # the upstream invalid-row guard and no-opped the mix — T2.3 round-1
    # postmortem); 1-D biases = 0. Nothing left uninitialized.
    torch.manual_seed(SEED + 1)
    with torch.no_grad():
        for name, p in model.named_parameters():
            if p.dim() >= 2:
                p.normal_(0.0, 0.02)
            elif name.endswith("weight"):
                p.fill_(1.0)      # RMSNorm/LayerNorm gamma
            else:
                p.zero_()         # biases

    batcher = TinyMaskedBatcher(1, S, vc["vocab_size"], "npu", seed=99)
    batch = batcher.next_batch()

    loss = _chain_ce_loss(model, batch, cfg)
    lv = loss.item()
    # T2.4 rank-uniformity via allreduce on the EXACT bit pattern — HCCL
    # has no fp64 allreduce, and an int64 view of a positive double
    # preserves order, so min==max==self is a bitwise identity check
    # (immune to stdout interleaving; see round-2 postmortem).
    bits = torch.tensor([lv], dtype=torch.float64).view(torch.int64).to("npu")
    lo, hi = bits.clone(), bits.clone()
    dist.all_reduce(lo, op=dist.ReduceOp.MIN)
    dist.all_reduce(hi, op=dist.ReduceOp.MAX)
    uniform = bool(lo.item() == hi.item() == bits.item())
    ce = getattr(model, "_last_chain_ce", None)
    tv = getattr(model, "_last_chain_tv", None)
    ag = getattr(model, "_last_chain_agreedy", None)
    try:
        from v10_hsm import hsm_stats_line
        hs = hsm_stats_line()
    except ImportError:
        hs = ""             # tag tree (baseline side of the A/B) has no
                            # v10_hsm — nothing mixed by construction
    dist.barrier()
    if rank == 0:           # single writer, post-barrier: no interleaving
        print(f"T2RESULT tree={os.path.basename(TREE)} "
              f"loss={lv!r} rankuniform={int(uniform)} "
              f"ce={[repr(v) for v in (ce or [])]} "
              f"tv={[repr(v) for v in (tv or [])]} "
              f"ag={[repr(v) for v in (ag or [])]} hsm={hs} "
              f"hsm_env={os.environ.get('GLM53_V10_HSM', '0')}/"
              f"{os.environ.get('GLM53_V10_HSM_SCHED', '-')}/"
              f"{os.environ.get('GLM53_V10_HSM_P_OWN', '-')}",
              flush=True)
        ok = (lv == lv and abs(lv) < 1e4 and uniform)
        print(f"T2-VERDICT {'PASS' if ok else 'FAIL'} "
              f"loss_finite={lv == lv} rankuniform={int(uniform)}",
              flush=True)
        print("T2-SMOKE-DONE", flush=True)


if __name__ == "__main__":
    main()
