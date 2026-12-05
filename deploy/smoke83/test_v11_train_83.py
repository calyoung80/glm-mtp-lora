#!/usr/bin/env python
"""V11a multi-step mini-TRAINING smoke on .83 (dies 8-15, TP=8).

Closes the T2.3 deferred item (LoRA grad finite & nonzero — the gate
harness runs bare, no adapters) and proves the full production train
loop on the real loss surface: _chain_ce_loss -> backward -> AdamW
under HSM=1 unif, with the production trainable surface
(GLM53_V10_MTP_LORA=1 -> build_trainable -> mtp.* LoRA only, B
zero-init). model.train() (the gate harness used eval — this run IS
the training mode).

What this is NOT: the real A/B arm — that needs .92 (real ~590G bf16
weights are TP16-only: ~74G/die at TP8 > 64G die; .83 has 8 free
dies). This rig is the 4-layer random-init mini model (code-path
proof at the production surface).

Run (inside the .83 smoke container, from run_t2_gates.sh's env):
  docker exec -e ASCEND_RT_VISIBLE_DEVICES=8,9,...,15 \
      -e PYTHONPATH=/data/v83work/mcore0182-src \
      -e V10_VENDOR_DIR=/data/v83work/vendor_mini \
      -e GLM53_V10_TV_W=0.9 -e GLM53_V10_HSM=1 \
      -e GLM53_V10_HSM_SCHED=unif -e GLM53_V10_HSM_P_OWN=0 \
      -e V11_SMOKE_TREE=/data/v83work/glm-mtp-lora-v11a \
      glm53-train-v83-smoke \
      python3 -m torch.distributed.run --nproc_per_node=8 \
          --master_port=29719 /data/v83work/test_v11_train_83.py

Verdict (rank 0, single writer):
  TRAIN-VERDICT PASS iff EVERY step: loss finite, all local LoRA
  grads finite, grad mass > 0, hsm obs = 4 values within (k-1)/k
  +/- 0.05; hsm lines vary across steps (per-step reset + stream
  advance, no stale _LAST_OWN); reserved memory drift < 2G; loss
  rank-uniform on all 8 ranks; loss strictly decreased over the
  fixed-batch overfit AND the optimizer provably moved the LoRA
  params (sum |dp| > 0).
"""
import os
import sys

os.environ.setdefault("TORCHDYNAMO_DISABLE", "1")

TREE = os.environ.get("V11_SMOKE_TREE",
                      "/data/v83work/glm-mtp-lora-v11a")
sys.path.insert(0, os.path.join(TREE, "scripts", "v10"))

import torch  # noqa: E402

from launch_ce_gate import npu_shim  # noqa: E402
from v10_config import vendor_config  # noqa: E402
from v10_model import build_v10_model  # noqa: E402

S = int(os.environ.get("V11_TRAIN_S", "2048"))
LAYERS = int(os.environ.get("V11_TRAIN_LAYERS", "4"))
STEPS = int(os.environ.get("V11_TRAIN_STEPS", "15"))
LR = float(os.environ.get("V11_TRAIN_LR", "5e-3"))
SEED = 1234
EXPECT = [0.5, 2.0 / 3.0, 0.75, 0.8]          # unif (k-1)/k, k=2..5


class TinyMaskedBatcher:
    """Same contract as the gate harness: last ~1.5% of rows trainable
    (row_sel at B=1 — the production config). FIXED batch: the overfit
    signal for the train loop (loss must come down when it learns)."""

    def __init__(self, bsz, seq, vocab, dev, seed=99):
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
    torch.npu.set_device(local)
    npu_shim()
    import torch.distributed as dist
    world = int(os.environ.get("WORLD_SIZE", "1"))
    rank = int(os.environ.get("RANK", "0"))
    if not dist.is_initialized():
        os.environ.setdefault("MASTER_ADDR", "127.0.0.1")
        os.environ.setdefault("MASTER_PORT", "29719")
        dist.init_process_group(backend="hccl", init_method="env://",
                                world_size=world, rank=rank)
    from megatron.core import parallel_state
    if not parallel_state.model_parallel_is_initialized():
        parallel_state.initialize_model_parallel(
            tensor_model_parallel_size=world)
    from megatron.core.tensor_parallel.random import \
        model_parallel_cuda_manual_seed
    model_parallel_cuda_manual_seed(SEED)
    # dedicated HSM stream — asserted, no silent DP fallback (harness
    # contract; delta-4 NPU fork drives it device-qualified)
    if os.environ.get("GLM53_V10_HSM", "0") == "1":
        from v10_hsm import register_hsm_rng_tracker
        assert register_hsm_rng_tracker(SEED, dp_rank=0), \
            "mtp-hsm-rng registration failed"

    from v10_trainer import _chain_ce_loss, build_trainable

    vc = vendor_config()
    model, cfg = build_v10_model(vc=vc, num_layers=LAYERS, device="npu",
                                 mtp=True, max_seq_len=S, tp_size=world)
    # deterministic random init — same law as the gate harness (2-D
    # normal(0.02); 1-D norm SCALES = 1 — zeroing gamma tripped the
    # upstream invalid-row guard in v2; biases = 0)
    torch.manual_seed(SEED + 1)
    with torch.no_grad():
        for name, p in model.named_parameters():
            if p.dim() >= 2:
                p.normal_(0.0, 0.02)
            elif name.endswith("weight"):
                p.fill_(1.0)
            else:
                p.zero_()
    # production trainable surface: V10.5 MTP-LoRA arm (mutual
    # exclusion with MTP_ONLY is enforced inside build_trainable)
    os.environ["GLM53_V10_MTP_ONLY"] = "0"
    os.environ["GLM53_V10_MTP_LORA"] = "1"
    handled, n_frozen = build_trainable(model)
    lora_params = [p for p in model.parameters() if p.requires_grad]
    model.train()                      # TRAINING mode (gates used eval)
    opt = torch.optim.AdamW(lora_params, lr=LR)
    p0 = [p.detach().clone() for p in lora_params]   # optimizer-proof

    batcher = TinyMaskedBatcher(1, S, vc["vocab_size"], "npu", seed=99)
    batch = batcher.next_batch()       # FIXED batch: overfit signal

    from v10_hsm import hsm_stats_line
    log = []
    ok_all = True
    for step in range(1, STEPS + 1):
        loss = _chain_ce_loss(model, batch, cfg)
        loss.backward()
        gfin = all(p.grad is None or bool(torch.isfinite(p.grad).all())
                   for p in lora_params)
        gmass = 0.0
        for p in lora_params:
            if p.grad is not None:
                gmass += float(p.grad.detach().abs().sum())
        gnonz = gmass > 0.0
        opt.step()
        opt.zero_grad(set_to_none=True)
        lv = loss.item()
        hs = hsm_stats_line()
        vals = [float(v) for v in hs.split("/")] if hs else []
        hsm_ok = (len(vals) == len(EXPECT) and
                  all(abs(v - e) < 0.05 for v, e in zip(vals, EXPECT)))
        # rank-uniform loss (int64 bit trick; HCCL has no fp64 allreduce)
        bits = torch.tensor([lv], dtype=torch.float64).view(torch.int64) \
                   .to("npu")
        lo, hi = bits.clone(), bits.clone()
        dist.all_reduce(lo, op=dist.ReduceOp.MIN)
        dist.all_reduce(hi, op=dist.ReduceOp.MAX)
        uni = bool(lo.item() == hi.item() == bits.item())
        resv = torch.npu.memory_reserved() / 2**30
        step_ok = (lv == lv and abs(lv) < 1e4 and gfin and gnonz
                   and hsm_ok and uni)
        ok_all = ok_all and step_ok
        log.append((step, lv, hs, gmass, resv))
        if rank == 0:
            print(f"TRAINSTEP {step}/{STEPS} loss={lv!r} hsm={hs} "
                  f"gradmass={gmass:.3e} finite={int(gfin)} "
                  f"hsm_ok={int(hsm_ok)} uniform={int(uni)} "
                  f"resv={resv:.1f}G", flush=True)
    # optimizer provably moved the LoRA weights?
    pmove = 0.0
    with torch.no_grad():
        for p, q in zip(lora_params, p0):
            pmove += float((p - q).abs().sum())
    # aggregate the per-rank ok flag (every rank's grads must be sane)
    ok_t = torch.tensor([1 if ok_all else 0], dtype=torch.int64,
                        device="npu")
    dist.all_reduce(ok_t, op=dist.ReduceOp.MIN)
    dist.barrier()
    if rank == 0:
        first, last = log[0][1], log[-1][1]
        hsm_varies = len(set(l[2] for l in log)) > 1
        resv_drift = log[-1][4] - log[0][4]
        verdict = (ok_t.item() == 1 and hsm_varies and resv_drift < 2.0
                   and pmove > 0.0 and last < first)
        print(f"TRAIN-SUMMARY first={first!r} last={last!r} "
              f"delta={last - first:+.6f} hsm_varies={int(hsm_varies)} "
              f"resv_drift={resv_drift:+.1f}G param_move={pmove:.3e} "
              f"lora_params={len(lora_params)} handled={len(handled)} "
              f"n_frozen={n_frozen}", flush=True)
        print(f"TRAIN-VERDICT {'PASS' if verdict else 'FAIL'}",
              flush=True)
        print("TRAIN-SMOKE-DONE", flush=True)


if __name__ == "__main__":
    main()
