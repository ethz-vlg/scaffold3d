"""Pi3X finetuning on Scaffold3D precomputed sample roots.

Faithful-to-upstream training recipe (see scripts/pi3x/loss.py provenance): one
forward pass per step with per-view prior dropout (no separate conditioned/
unconditioned passes), gt_prob mixing of the scaffold source (GT-as-SfM vs
GGPT ffgt payload, H17-filtered), AdamW + warmup/cosine over --max_steps,
grad clip, strict-fp32 loss path, normal loss on the clean-GT dataset tier.

Single GPU:
    python -m scripts.pi3x.train --train_root datasets/.../train_epoch00_h15_3m \
        --sfm_dir .../h15_3m_gtgeo --output_dir logs/pi3x_train/run --max_steps 180000

DDP:
    torchrun --nproc_per_node=4 --module scripts.pi3x.train ...

Overfit one training example:
    python -m scripts.pi3x.train ... --overfit_idx 0 --max_steps 2000
"""

from __future__ import annotations

import argparse
import json
import os
import sys
import time
from datetime import datetime, timedelta
from pathlib import Path

import numpy as np
import torch
import torch.distributed as dist
from torch.utils.data import DataLoader

sys.path.insert(0, "third_party/pi3")

from pi3.models.pi3x import Pi3X

from scripts.pi3x.data import BlockBatchSampler, NORMAL_LOSS_DATASETS, Pi3XViewsDataset, collate_views
from scripts.pi3x.loss import Pi3XLoss
from scripts.pi3x.model_patch import (
    configure_trainable_parameters,
    patch_pi3x_decode_with_checkpointing,
    patch_pi3x_forward_head_for_training,
    strict_fp32_matmul,
)

PRETRAINED_NAME = "yyfz233/Pi3X"


def get_args_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description="Pi3X finetuning on precomputed sample roots")
    # data
    parser.add_argument("--train_root", type=Path, required=True)
    parser.add_argument("--sfm_dir", default="none",
                        help="GGPT ffgt payload flat root with <id_str>/sfm_dlt_outputs.bin "
                             "(relative to train_root or absolute); 'none' disables ggptsfm conditioning")
    parser.add_argument("--gt_prob", type=float, default=0.4,
                        help="probability of using the GT-as-SfM scaffold source instead of ggptsfm (H17: 0.4)")
    parser.add_argument("--sfm_resid_gate", type=float, default=0.0,
                        help="ablation: sample-level scaffold quality gate — drop the whole ggptsfm "
                             "scaffold if more than this fraction of its verifiable points has >10%% "
                             "scale-aligned depth error vs GT (e.g. 0.2); 0 disables (H17 parity)")
    parser.add_argument("--bad_sfm_fallback", choices=("none", "gt"), default="none",
                        help="what a missing/filtered ggptsfm scaffold becomes: 'none' = unconditioned "
                             "(H17 drop_cache parity), 'gt' = fall back to the GT-as-SfM scaffold")
    parser.add_argument("--p_depth", type=float, default=0.3,
                        help="per-view prior-dropout injection probability for sparse depth (upstream 0.3)")
    parser.add_argument("--p_ray", type=float, default=0.5,
                        help="per-view prior-dropout injection probability for rays (upstream 0.5)")
    parser.add_argument("--p_pose", type=float, default=0.2,
                        help="per-view prior-dropout injection probability for poses (upstream 0.2)")
    parser.add_argument("--num_workers", type=int, default=6)
    parser.add_argument("--overfit_idx", type=int, default=-1,
                        help=">=0 trains on this single sample only (pipeline sanity mode)")
    # model
    parser.add_argument("--freeze", choices=("encoder", "none"), default="encoder")
    parser.add_argument("--init", choices=("pi3x", "scratch"), default="pi3x",
                        help="'scratch' ablates Pi3X pretraining: fresh decoder/heads, only the "
                             "DINOv2 encoder weights are copied from the checkpoint (so a frozen "
                             "encoder stays meaningful)")
    # optim
    parser.add_argument("--batch_tokens", type=int, default=22000,
                        help="Per-GPU batch budget in Pi3X patch tokens. A sample with more views or larger images "
                             "uses more tokens, so the dataloader automatically puts fewer samples in that batch.")
    parser.add_argument("--max_steps", type=int, required=True,
                        help="training budget in optimizer steps; the cosine LR schedule spans it")
    parser.add_argument("--lr", type=float, default=1e-5)
    parser.add_argument("--weight_decay", type=float, default=0.05,
                        help="not stated by the Pi3 paper; 0.05 copied from the official VGGT "
                             "training config (third_party/GGPT/vggt/training/config/default.yaml)")
    parser.add_argument("--max_hours", type=float, default=0.0,
                        help="per-launch wall-clock stop so a slurm chunk exits with a clean "
                             "checkpoint before its time limit (resume continues the --max_steps "
                             "budget); 0 disables. This is NOT the training budget.")
    parser.add_argument("--warmup_steps", type=int, default=200)
    parser.add_argument("--clip", type=float, default=10.0)
    parser.add_argument("--conf_weight", type=float, default=0.05)
    parser.add_argument("--bf16", action=argparse.BooleanOptionalAction, default=True,
                        help="bf16 autocast for the encoder/decoder forward only (DEFAULT: upstream Pi3X "
                             "ships fp32 autocast-off islands + official bf16 inference, and it measured "
                             "2.07x faster with clean numerics). The patched heads run under "
                             "autocast(enabled=False) in fp32 and the loss path is fp32 via "
                             "strict_fp32_matmul. --no-bf16 = full fp32 (control).")
    # infra
    parser.add_argument("--output_dir", type=Path, default=None)
    parser.add_argument("--save_every", type=int, default=1000)
    parser.add_argument("--log_every", type=int, default=20)
    parser.add_argument("--resume", type=Path, default=None)
    parser.add_argument("--seed", type=int, default=0)
    # logging/viz (rank 0 only)
    parser.add_argument("--wandb_project", default="", help="empty disables wandb; run name = output_dir name")
    parser.add_argument("--rrd_every", type=int, default=0,
                        help="write an eval RRD of the probe samples every N steps; 0 disables")
    parser.add_argument("--rrd_samples", default="auto",
                        help="comma-separated sample indices for the fixed RRD probe set, or 'auto' "
                             "to pick up to 4 spanning distinct (dataset, views, resolution)")
    return parser


def setup_distributed() -> tuple[int, int, int]:
    if "RANK" in os.environ:
        # 30 min collective timeout (default 10 min): a cluster-wide Lustre
        # stall on 2026-07-11 ~04:47 froze all ranks' data loads past the
        # default watchdog and killed ALL 10 runs simultaneously (~10
        # node-hours lost in one event). A longer timeout rides such outages
        # out; a true hang burns at most 30 min of one run.
        dist.init_process_group(backend="nccl", timeout=timedelta(minutes=30))
        rank = dist.get_rank()
        world_size = dist.get_world_size()
        local_rank = int(os.environ.get("LOCAL_RANK", 0))
        torch.cuda.set_device(local_rank)
    else:
        rank, world_size, local_rank = 0, 1, 0
    return rank, world_size, local_rank


def build_gt_views(batch: dict, device: torch.device, overlap_matrix: torch.Tensor) -> list[dict]:
    num_views = batch["images"].shape[1]
    return [
        {
            "pts3d": batch["gt_world"][:, v].to(device, non_blocking=True),
            "valid_mask": batch["valid"][:, v].to(device, non_blocking=True),
            "camera_pose": batch["c2w"][:, v].to(device, non_blocking=True),
            "camera_intrinsics": batch["intrinsics"][:, v].to(device, non_blocking=True),
            "img": batch["images"][:, v].to(device, non_blocking=True),
            "sparse_depth": batch["cond_depths"][:, v].to(device, non_blocking=True),
            "dataset": batch["dataset_name"],
            "overlap_matrix": overlap_matrix,
        }
        for v in range(num_views)
    ]


def main(args: argparse.Namespace) -> None:
    # Many persistent dataloader workers across concurrent runs exhaust the
    # default fd limit; same bump as train_mast3r.py.
    import resource

    soft, hard = resource.getrlimit(resource.RLIMIT_NOFILE)
    resource.setrlimit(resource.RLIMIT_NOFILE, (min(65536, hard), hard))

    rank, world_size, local_rank = setup_distributed()
    device = torch.device("cuda", local_rank)
    torch.set_float32_matmul_precision("high")
    torch.manual_seed(args.seed + rank)

    output_dir = args.output_dir or Path("logs/pi3x_train") / f"{args.train_root.name}_{datetime.now():%Y%m%d_%H%M%S}"
    if rank == 0:
        output_dir.mkdir(parents=True, exist_ok=True)

    dataset = Pi3XViewsDataset(
        args.train_root,
        sfm_dir=args.sfm_dir,
        gt_prob=args.gt_prob,
        sfm_resid_gate=args.sfm_resid_gate,
        bad_sfm_fallback=args.bad_sfm_fallback,
        p_depth=args.p_depth,
        p_ray=args.p_ray,
        p_pose=args.p_pose,
        seed=args.seed,
    )
    if args.overfit_idx >= 0:
        sampler = None
        loader = None
        steps_per_epoch = 1
    else:
        sampler = BlockBatchSampler(
            dataset.block_bounds, batch_size=1, shuffle=True, seed=args.seed,
            world_size=world_size, rank=rank,
            # drop_last=False: dropping per-block token-budget tails silently
            # excluded 12-18% of the index from EVERY epoch (codex finding);
            # the tail batches are just smaller, which the pipeline handles.
            drop_last=False,
            batch_tokens=args.batch_tokens, block_signatures=dataset.block_signatures,
        )
        loader = DataLoader(
            dataset, batch_sampler=sampler, num_workers=args.num_workers,
            collate_fn=collate_views, pin_memory=True,
            # NOT persistent: persistent workers keep the parent's epoch-0
            # dataset copy forever, freezing the (seed, epoch, idx)
            # conditioning draws across epochs (codex finding). Epochs are
            # ~100k steps here, so worker restart cost is irrelevant.
            persistent_workers=False,
        )
        steps_per_epoch = len(sampler)
    total_steps = args.max_steps

    if args.init == "pi3x":
        model = Pi3X.from_pretrained(PRETRAINED_NAME).to(device)
    else:
        pretrained = Pi3X.from_pretrained(PRETRAINED_NAME)
        model = Pi3X()
        model.encoder.load_state_dict(pretrained.encoder.state_dict())
        del pretrained
        model = model.to(device)
    patch_pi3x_forward_head_for_training(model)
    # Always checkpoint: without it 97 GiB caps at batch 1 on the worst shape
    # and 16-view samples do not fit at all (see I00 plan probe table).
    patch_pi3x_decode_with_checkpointing(model, "all")
    trainable = configure_trainable_parameters(model, args.freeze)
    if world_size > 1:
        # Prior dropout makes branch usage batch-dependent: a rank whose batch
        # has mask_depth all-False never runs depth_encoder (same for the
        # pose-inject blocks), so unused-parameter detection is required.
        model = torch.nn.parallel.DistributedDataParallel(
            model, device_ids=[local_rank], find_unused_parameters=True)
    criterion = Pi3XLoss(
        use_teacher=False, use_pred_normalize=True, conf_weight=args.conf_weight,
        metric_datasets=dataset.metric_dataset_names,
        normal_datasets=NORMAL_LOSS_DATASETS,
    ).to(device)
    if rank == 0:
        print(f"metric datasets: {dataset.metric_dataset_names}", flush=True)
        print(f"normal-loss datasets: {NORMAL_LOSS_DATASETS}", flush=True)

    optimizer = torch.optim.AdamW(trainable, lr=args.lr, weight_decay=args.weight_decay, betas=(0.9, 0.95), foreach=False)

    final_lr_ratio = 0.01

    def lr_lambda(step_idx: int) -> float:
        if args.warmup_steps > 0 and step_idx < args.warmup_steps:
            return (step_idx + 1) / args.warmup_steps
        progress = (step_idx - args.warmup_steps) / max(1, total_steps - args.warmup_steps)
        cosine = 0.5 * (1.0 + np.cos(np.pi * min(1.0, progress)))
        return final_lr_ratio + (1.0 - final_lr_ratio) * cosine

    scheduler = torch.optim.lr_scheduler.LambdaLR(optimizer, lr_lambda)

    start_step = 0
    if args.resume is not None:
        ckpt = torch.load(args.resume, map_location="cpu", weights_only=False)
        (model.module if world_size > 1 else model).load_state_dict(ckpt["model"])
        optimizer.load_state_dict(ckpt["optimizer"])
        scheduler.load_state_dict(ckpt["scheduler"])
        start_step = int(ckpt["step"])
        if rank == 0:
            print(f"resumed from {args.resume} at step {start_step}", flush=True)

    run_config = {k: str(v) if isinstance(v, Path) else v for k, v in vars(args).items()} | {
        "total_steps": total_steps, "steps_per_epoch": steps_per_epoch,
        "world_size": world_size, "num_samples": len(dataset),
    }
    wandb_run = None
    if rank == 0:
        (output_dir / "config.json").write_text(json.dumps(run_config, indent=2), encoding="utf-8")
        if args.wandb_project:
            import wandb

            # Stable id = run name: resumed 12h chunks continue ONE wandb run
            # instead of spawning a same-named new run per chunk. Generation
            # suffixes like ".002" are kept in the display name; ids only
            # allow [A-Za-z0-9_-].
            wandb_run = wandb.init(
                project=args.wandb_project,
                id=output_dir.name.replace(".", "-"),
                name=output_dir.name,
                config=run_config,
                dir=str(output_dir),
                resume="allow",
            )
    log_f = (output_dir / f"metrics_rank{rank}.jsonl").open("a", encoding="utf-8")

    # One-slot handoff of the current training batch + its prediction from
    # run_step to the probe writer (rank 0, probe steps only).
    train_viz_stash: dict = {}

    def is_probe_step(step: int) -> bool:
        # Steps 100 and 1000 always probe so every run has early RRDs to
        # inspect (step 0 is covered by the pre-loop probe on fresh runs).
        return step % args.rrd_every == 0 or step in (100, 1000)

    rrd_probe = None
    if rank == 0 and args.rrd_every > 0:
        # A fixed but diverse probe set: the same samples recur every probe
        # step while spanning datasets/view-counts/resolutions. Each sample and
        # its unconditioned/conditioned variant is logged at its actual
        # wall-clock timestamp on the `time` timeline.
        import rerun as rr

        from scripts.pi3x.viz import (
            RERUN_APP_ID,
            SAMPLE_ENTITY_SUBTREES as _RRD_SUBTREES,
            log_sample_entities as _rrd_log_entities,
        )
        from scripts.pi3x.probe import (
            Conditions as _RRDConditions,
            Sample as _RRDSample,
            compute_loss_and_metrics as _rrd_metrics,
            forward_pi3x as _rrd_forward,
            load_precomputed_sample as _rrd_load,
            loss_edge_masks as _rrd_edges,
            make_payload_conditions as _rrd_payload_conditions,
        )

        _rrd_uncond = _RRDConditions(None, None, None, None, None, None, None)

        if args.rrd_samples == "auto":
            # 4 fixed probes spanning distinct datasets AND, among those,
            # distinct (num_views, resolution) — the earlier dataset-only
            # dedup could pick 4 samples of identical shape (codex finding).
            probe_indices, seen_ds, seen_shape = [], set(), set()
            for i, rec in enumerate(dataset.records):
                ds = rec.get("dataset")
                shape = (int(rec["num_views"]), tuple(rec["view_img_shapes"][0]))
                if ds in seen_ds or shape in seen_shape:
                    continue
                if (
                        dataset.sfm_dir is not None
                        and not (dataset.sfm_dir / Path(rec["sample_path"]).stem / "sfm_dlt_outputs.bin").exists()
                ):
                    continue
                seen_ds.add(ds)
                seen_shape.add(shape)
                probe_indices.append(i)
                if len(probe_indices) >= 4:
                    break
            if len(probe_indices) < 4:  # relax the shape constraint if needed
                for i, rec in enumerate(dataset.records):
                    if len(probe_indices) >= 4:
                        break
                    if rec.get("dataset") in seen_ds or i in probe_indices:
                        continue
                    if (
                            dataset.sfm_dir is None
                            or (dataset.sfm_dir / Path(rec["sample_path"]).stem / "sfm_dlt_outputs.bin").exists()
                    ):
                        seen_ds.add(rec.get("dataset"))
                        probe_indices.append(i)
        else:
            probe_indices = [int(x) for x in str(args.rrd_samples).split(",")]

        probes = []
        for idx in probe_indices:
            sample, raw, id_str = _rrd_load(args.train_root, idx)
            sample = sample.cuda()
            if dataset.sfm_dir is None:
                cond, scaffold = _rrd_uncond, None
            else:
                blob = torch.load(
                    dataset.sfm_dir / id_str / "sfm_dlt_outputs.bin",
                    map_location="cpu",
                    weights_only=False,
                )
                cond, scaffold = _rrd_payload_conditions(sample, blob)
            pn = int(sample.images.shape[0])
            overlap = torch.ones((1, pn, pn), dtype=torch.float32, device=device)
            gt_views_p = [
                {
                    "pts3d": sample.gt_world[v][None],
                    "valid_mask": sample.valid[v][None],
                    "camera_pose": sample.c2w[v][None],
                    "camera_intrinsics": sample.intrinsics[v][None],
                    "img": sample.images[v][None],
                    "sparse_depth": (
                        cond.depths[0][v][None]
                        if cond.depths is not None
                        else torch.zeros_like(sample.depths[v])[None]
                    ),
                    "dataset": [str(dataset.records[idx]["dataset"])],
                    "overlap_matrix": overlap,
                }
                for v in range(pn)
            ]
            tag = f"s{idx:03d}_{str(dataset.records[idx].get('dataset', '?')).replace('/', '_')}"
            probes.append((tag, sample, cond, scaffold, gt_views_p, _rrd_edges(sample)))
        print(f"rrd probe set: {[p[0] for p in probes]}", flush=True)

        def rrd_probe(step: int) -> dict:
            model.eval()
            raw_model = model.module if world_size > 1 else model
            path = output_dir / "rrds" / f"step_{step:07d}.rrd"
            path.parent.mkdir(parents=True, exist_ok=True)
            rr.init(RERUN_APP_ID, recording_id=RERUN_APP_ID, spawn=False)
            rr.save(str(path))
            rr.log("world", rr.ViewCoordinates.RIGHT_HAND_Z_UP, static=True)
            rr.log("world/title",
                   rr.TextDocument(
                       f"# train_pi3x probes\n\nstep `{step}`\n\n"
                       "Each probe sample/variant is logged at its own wall-clock timestamp."),
                   static=True)
            out = {}
            for k, (tag, sample, cond, scaffold, gt_views_p, edges) in enumerate(probes):
                variants = [("uncond", _rrd_uncond, None)]
                if cond.enabled:
                    variants.append(("cond", cond, scaffold))
                for tick_off, (variant, cond_v, scaffold_v) in enumerate(variants):
                    rr.set_time_seconds("time", time.time())
                    for subtree in _RRD_SUBTREES:
                        rr.log(f"world/{subtree}", rr.Clear(recursive=True))
                    rr.log(
                        "world/title",
                        rr.TextDocument(
                            f"# train_pi3x probe\n\n"
                            f"step `{step}`\n\n"
                            f"sample `{k}`: `{tag}`\n\n"
                            f"variant `{variant}`"),
                    )
                    with torch.no_grad():
                        pred = _rrd_forward(raw_model, sample, cond_v)
                        _l, m, parts = _rrd_metrics(
                            pred=pred, sample=sample, conditions=cond_v,
                            gt_views=gt_views_p, criterion=criterion, experiment="full",
                            supervision_valid=sample.valid, edge_masks=edges,
                        )
                    _rrd_log_entities("world", sample, pred, cond_v, scaffold_v, parts)
                    out[(tag, variant)] = {k: v for k, v in m.items() if isinstance(v, float)}
            # Training-batch dump: the first samples of the CURRENT training
            # batch, exactly as the model consumed them this step — dataset
            # pipeline output (gt_prob mix, H17 filters, prior dropout) plus
            # the training forward's own prediction. This is the eyeball/
            # bug-catching view; nothing here goes through a side pipeline.
            stash = train_viz_stash.pop("batch", None)
            for bi in range(0 if stash is None else min(2, int(stash[0]["images"].shape[0]))):
                try:
                    batch_s, pred_s = stash
                    dst_hw = tuple(batch_s["images"].shape[-2:])
                    sample = _RRDSample(
                        images=batch_s["images"][bi].to(device),
                        depths=batch_s["depths"][bi].to(device),
                        intrinsics=batch_s["intrinsics"][bi].to(device),
                        c2w=batch_s["c2w"][bi].to(device),
                        gt_local=batch_s["gt_local"][bi].to(device),
                        gt_world=batch_s["gt_world"][bi].to(device),
                        valid=batch_s["valid"][bi].to(device),
                        src_hw=dst_hw,
                        dst_hw=dst_hw,
                    )
                    cond = _RRDConditions(
                        depths=batch_s["cond_depths"][bi][None].to(device),
                        intrinsics=batch_s["intrinsics"][bi][None].to(device),
                        poses=batch_s["cond_poses"][bi][None].to(device),
                        mask_depth=batch_s["mask_depth"][bi][None].to(device),
                        mask_ray=batch_s["mask_ray"][bi][None].to(device),
                        mask_pose=batch_s["mask_pose"][bi][None].to(device),
                        depth_support=batch_s["cond_support"][bi].to(device),
                    )
                    pred_i = {k: v[bi:bi + 1].to(device) for k, v in pred_s.items()}
                    pn = int(sample.images.shape[0])
                    overlap = torch.ones((1, pn, pn), dtype=torch.float32, device=device)
                    gt_views_b = [
                        {
                            "pts3d": sample.gt_world[v][None],
                            "valid_mask": sample.valid[v][None],
                            "camera_pose": sample.c2w[v][None],
                            "camera_intrinsics": sample.intrinsics[v][None],
                            "img": sample.images[v][None],
                            "sparse_depth": cond.depths[0][v][None],
                            "dataset": [batch_s["dataset_name"][bi]],
                            "overlap_matrix": overlap,
                        }
                        for v in range(pn)
                    ]
                    with torch.no_grad():
                        _l, m, parts = _rrd_metrics(
                            pred=pred_i, sample=sample, conditions=cond,
                            gt_views=gt_views_b, criterion=criterion, experiment="full",
                            supervision_valid=sample.valid, edge_masks=_rrd_edges(sample),
                        )
                    rr.set_time_seconds("time", time.time())
                    for subtree in _RRD_SUBTREES:
                        rr.log(f"world/{subtree}", rr.Clear(recursive=True))
                    rr.log(
                        "world/title",
                        rr.TextDocument(
                            f"# train_pi3x TRAINING BATCH sample\n\nstep `{step}`\n\n"
                            f"`{batch_s['dataset_name'][bi]}` id `{batch_s['id_str'][bi]}`\n\n"
                            f"cond source `{batch_s['cond_source'][bi]}`\n\n"
                            f"masks d/r/p `{batch_s['mask_depth'][bi].tolist()}` "
                            f"`{batch_s['mask_ray'][bi].tolist()}` `{batch_s['mask_pose'][bi].tolist()}`"),
                    )
                    _rrd_log_entities("world", sample, pred_i, cond, None, parts)
                    out[(f"train_{batch_s['dataset_name'][bi]}_{batch_s['id_str'][bi]}", "trainbatch")] = {
                        k: v for k, v in m.items() if isinstance(v, float)}
                except Exception as exc:
                    print(f"WARNING: train-batch dump {bi} failed at step {step}: {exc}", flush=True)
            # Full per-sample detail goes to disk; wandb gets ONLY a small
            # summary (per-variant means + cond-vs-uncond deltas) — the full
            # fan-out produced 100s of charts and was unusable.
            with (output_dir / "probe_metrics.jsonl").open("a", encoding="utf-8") as pf:
                pf.write(json.dumps(
                    {"step": step} | {f"{t}/{v}": d for (t, v), d in out.items()}) + "\n")
            summary = {}
            for key in ("loss", "local_l1_m", "local_rmse_m"):
                for variant in ("uncond", "cond"):
                    vals = [d[key] for (t, v), d in out.items() if v == variant and key in d]
                    if vals:
                        summary[f"probe/{variant}/{key}"] = float(np.mean(vals))
                if f"probe/uncond/{key}" in summary and f"probe/cond/{key}" in summary:
                    summary[f"probe/cond_gain/{key}"] = (
                        summary[f"probe/uncond/{key}"] - summary[f"probe/cond/{key}"])
            model.train()
            return summary

    def run_step(batch: dict, step: int) -> dict:
        model.train()
        if args.freeze == "encoder":
            # The frozen encoder should keep eval semantics: model.train()
            # above would re-enable any stochastic layers (dropout/drop-path)
            # inside a module we deliberately do not train.
            (model.module if world_size > 1 else model).encoder.eval()
        optimizer.zero_grad(set_to_none=True)
        images = batch["images"].to(device, non_blocking=True)
        b, n = images.shape[:2]
        with torch.autocast(device_type="cuda", dtype=torch.bfloat16, enabled=args.bf16):
            pred = model(
                images,
                depths=batch["cond_depths"].to(device, non_blocking=True),
                intrinsics=batch["intrinsics"].to(device, non_blocking=True),
                poses=batch["cond_poses"].to(device, non_blocking=True),
                with_prior=True,
                mask_add_depth=batch["mask_depth"].to(device, non_blocking=True),
                mask_add_ray=batch["mask_ray"].to(device, non_blocking=True),
                mask_add_pose=batch["mask_pose"].to(device, non_blocking=True),
            )
        overlap_matrix = torch.ones((b, n, n), dtype=torch.float32, device=device)
        gt_views = build_gt_views(batch, device, overlap_matrix)
        loss_pred = {
            "local_points": pred["local_points"],
            "camera_poses": pred["camera_poses"].clone(),
            "metric": pred["metric"],
            "conf": pred["conf"],
            "xy": pred["xy"],
            "use_depth_mask": batch["mask_depth"].to(device),
            "use_pose_mask": batch["mask_pose"].to(device),
        }
        with strict_fp32_matmul():
            loss, details = criterion(loss_pred, gt_views)

        if rrd_probe is not None and is_probe_step(step):
            # Stash CPU copies for the probe's training-batch dump; retaining
            # dense predictions on GPU until after backward can cause a probe-
            # only memory spike.
            train_viz_stash["batch"] = (
                {k: (v[:2].detach().cpu().clone() if isinstance(v, torch.Tensor) else list(v[:2]))
                 for k, v in batch.items()},
                {k: pred[k][:2].detach().to(device="cpu", dtype=torch.float32).clone()
                 for k in ("local_points", "camera_poses", "conf", "xy", "metric")},
            )

        loss.backward()
        grad_norm = float(torch.nn.utils.clip_grad_norm_(trainable, args.clip))
        optimizer.step()
        scheduler.step()

        row = {
            "step": step,
            "loss": float(loss.detach()),
            "batch_samples": b,
            "grad_norm_pre_clip": grad_norm,
            "lr": float(optimizer.param_groups[0]["lr"]),
            "batch_views": n,
            "batch_hw": list(batch["images"].shape[-2:]),
            "cond_sources": list(batch["cond_source"]),
            "datasets": list(batch["dataset_name"]),
            "mask_depth_frac": float(batch["mask_depth"].float().mean()),
            "mask_pose_frac": float(batch["mask_pose"].float().mean()),
        }
        for key, value in details.items():
            row[f"pi3x_{key}"] = float(value.detach()) if isinstance(value, torch.Tensor) else float(value)
        return row

    def post_step(row: dict, step: int) -> None:
        # No logging/probing failure may kill a multi-day run: metrics lines,
        # wandb, and RRD probes are best-effort (arm d died 212 steps before
        # its cycle end on a transient ENOSPC in exactly this path).
        try:
            log_f.write(json.dumps(row) + "\n")
        except OSError as exc:
            print(f"WARNING: metrics write failed at step {step}: {exc}", flush=True)
        if wandb_run is not None:
            try:
                wandb_run.log({k: v for k, v in row.items() if isinstance(v, (int, float))}, step=step)
            except Exception as exc:
                print(f"WARNING: wandb log failed at step {step}: {exc}", flush=True)
        if rrd_probe is not None and is_probe_step(step):
            try:
                probe_metrics = rrd_probe(step)
                if wandb_run is not None:
                    wandb_run.log(probe_metrics, step=step)
            except Exception as exc:
                # No probe failure of any kind may kill a multi-day run.
                print(f"WARNING: rrd probe failed at step {step}: {exc}", flush=True)
                model.train()
        if rank == 0 and args.save_every > 0 and step % args.save_every == 0:
            save_checkpoint(model, optimizer, scheduler, step, world_size, output_dir)

    step = start_step
    t0 = time.time()
    if rrd_probe is not None and start_step == 0:
        probe_metrics = rrd_probe(0)
        if wandb_run is not None:
            wandb_run.log(probe_metrics, step=0)

    def timeup() -> bool:
        # Wall-clock stop must be rank-synchronized or DDP deadlocks on the
        # rank that keeps stepping; use rank 0's clock for everyone.
        if args.max_hours <= 0:
            return False
        flag = torch.tensor([time.time() - t0 > args.max_hours * 3600.0], device=device)
        if world_size > 1:
            dist.broadcast(flag, src=0)
        return bool(flag.item())

    if args.overfit_idx >= 0:
        item = dataset[args.overfit_idx]
        batch = collate_views([item])
        while step < total_steps and not timeup():
            step += 1
            row = run_step(batch, step)
            post_step(row, step)
            if step % args.log_every == 0 or step == start_step + 1:
                log_f.flush()
                print(f"step={step:06d} loss={row['loss']:.5f} lr={row['lr']:.2e} "
                      f"({(time.time() - t0) / max(1, step - start_step):.2f}s/it)", flush=True)
    else:
        epoch = start_step // max(1, steps_per_epoch)
        # Resume must CONTINUE the epoch, not replay it: convert
        # steps-into-epoch to a sampler skip for the first resumed epoch
        # (without this, every 12h chunk re-trained on the first chunk's
        # batches with identical conditioning draws — codex finding).
        resume_skip = start_step % max(1, steps_per_epoch) if start_step > 0 else 0
        if rank == 0 and resume_skip:
            print(f"resume: skipping {resume_skip} batches into epoch {epoch}", flush=True)
        stopped = False
        while step < total_steps and not stopped:
            dataset.set_epoch(epoch)
            sampler.set_epoch(epoch)
            sampler.set_skip(resume_skip)
            resume_skip = 0
            for batch in loader:
                step += 1
                row = run_step(batch, step)
                row["epoch"] = epoch
                post_step(row, step)
                if step % args.log_every == 0 or step == start_step + 1:
                    log_f.flush()
                    print(f"epoch={epoch} step={step:06d} loss={row['loss']:.5f} "
                          f"lr={row['lr']:.2e} views={row['batch_views']} hw={row['batch_hw']} "
                          f"src={row['cond_sources']} "
                          f"({(time.time() - t0) / max(1, step - start_step):.2f}s/it)", flush=True)
                if step >= total_steps or timeup():
                    stopped = True
                    break
            epoch += 1

    print(f"rank {rank} peak cuda mem: {torch.cuda.max_memory_allocated() / 2 ** 30:.1f} GiB", flush=True)
    if rank == 0:
        save_checkpoint(model, optimizer, scheduler, step, world_size, output_dir, name="checkpoint_final.pth")
        write_trainer_curves(output_dir)
    log_f.close()
    if wandb_run is not None:
        wandb_run.finish()
    if world_size > 1:
        dist.destroy_process_group()
    if rank == 0:
        print(f"wrote {output_dir}", flush=True)


def write_trainer_curves(output_dir: Path) -> None:
    """Loss/lr/grad-norm curves from the rank-0 metrics log."""
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    rows = []
    for line in (output_dir / "metrics_rank0.jsonl").open():
        # Crash-interrupted writes leave torn lines (learned in I00_02);
        # skip them instead of failing the whole teardown.
        try:
            if line.strip():
                rows.append(json.loads(line))
        except json.JSONDecodeError:
            continue
    if not rows:
        return
    steps = [r["step"] for r in rows]
    fig, axes = plt.subplots(3, 1, figsize=(12, 9), sharex=True)
    axes[0].plot(steps, [r["loss"] for r in rows], lw=0.7)
    axes[0].set_yscale("log")
    axes[0].set_ylabel("loss")
    for key in ["pi3x_depth_loss", "pi3x_sparse_depth_loss", "pi3x_rays_loss",
                "pi3x_rot_loss_prior", "pi3x_rot_loss", "pi3x_local_conf_loss"]:
        vals = [r.get(key) for r in rows]
        if any(v is not None and v > 0 for v in vals):
            axes[1].plot(steps, [v if v else float("nan") for v in vals], lw=0.7, label=key)
    axes[1].set_yscale("log")
    axes[1].set_ylabel("terms")
    axes[1].legend(fontsize=7)
    axes[2].plot(steps, [r["grad_norm_pre_clip"] for r in rows], lw=0.7, label="grad_norm_pre_clip")
    axes[2].plot(steps, [r["lr"] * 1e5 for r in rows], lw=0.7, label="lr x 1e5")
    axes[2].set_ylabel("optim")
    axes[2].set_xlabel("step")
    axes[2].legend(fontsize=8)
    for ax in axes:
        ax.grid(True, alpha=0.3)
    fig.tight_layout()
    fig.savefig(output_dir / "train_curves.png", dpi=160)
    plt.close(fig)


def save_checkpoint(model, optimizer, scheduler, step, world_size, output_dir: Path,
                    name: str | None = None) -> None:
    payload = {
        "model": (model.module if world_size > 1 else model).state_dict(),
        "optimizer": optimizer.state_dict(),
        "scheduler": scheduler.state_dict(),
        "step": step,
    }
    path = output_dir / (name or "checkpoint_last.pth")
    tmp = path.with_suffix(".tmp")
    try:
        torch.save(payload, tmp)
        tmp.rename(path)
        print(f"saved {path} (step {step})", flush=True)
    # Not just OSError: torch's PytorchStreamWriter surfaces disk-full and
    # short writes as RuntimeError (codex finding). Kept narrow so programming
    # errors still crash.
    except (OSError, RuntimeError) as exc:
        # A failed save (e.g. ENOSPC on a shared disk) must not kill a
        # multi-hour run; the previous checkpoint stays valid and the next
        # interval retries. Learned the hard way in the I00_02 sweep.
        tmp.unlink(missing_ok=True)
        print(f"WARNING: checkpoint save failed at step {step}: {exc}; keeping previous checkpoint", flush=True)


if __name__ == "__main__":
    main(get_args_parser().parse_args())
