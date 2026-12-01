# Copyright (C) 2024-present Naver Corporation. All rights reserved.
# Licensed under CC BY-NC-SA 4.0 (non-commercial use only).
#
# --------------------------------------------------------
# training code for DUSt3R
# --------------------------------------------------------
# References:
# MAE: https://github.com/facebookresearch/mae
# DeiT: https://github.com/facebookresearch/deit
# BEiT: https://github.com/microsoft/unilm/tree/master/beit
# --------------------------------------------------------
import argparse
import datetime
import json
import os
import random
import sys
import time
from collections import defaultdict
from pathlib import Path
from typing import Sized

import math
import numpy as np
import torch
import torch.backends.cudnn as cudnn
import wandb
from torch.utils.tensorboard import SummaryWriter

import croco.utils.misc as croco_misc

torch.backends.cuda.matmul.allow_tf32 = True  # for gpu >= Ampere and pytorch >= 1.12

from dust3r.model import AsymmetricCroCo3DStereo, inf  # noqa: F401, needed when loading the model
from dust3r.datasets import get_data_loader  # noqa
from dust3r.validation import validation_datasets, validation_statistics
from dust3r.losses import *  # noqa: F401, needed when loading the model
from dust3r.inference import SFM_BACKENDS, loss_of_one_batch  # noqa
import dust3r.utils.path_to_croco  # noqa: F401
import croco.utils.misc as misc  # noqa
from croco.utils.misc import NativeScalerWithGradNormCount as NativeScaler  # noqa


def get_args_parser():
    parser = argparse.ArgumentParser('DUST3R training', add_help=False)
    # model and criterion
    parser.add_argument('--model', default="AsymmetricCroCo3DStereo(patch_embed_cls='ManyAR_PatchEmbed')",
                        type=str, help="string containing the model to build")
    parser.add_argument('--pretrained', default=None, help='path of a starting checkpoint')
    parser.add_argument('--strict_pretrained', action='store_true', help='require complete Scaffold3D weights, not a partial backbone initialization')
    parser.add_argument('--freeze', type=str, default='none',
                        choices=['none', 'encoder', 'encoder+heads', 'encoder+decoder', 'encoder+decoder+heads'],
                        help='What to freeze during training')
    parser.add_argument('--train_criterion', default=None,
                        type=str, help="train criterion (required)")
    parser.add_argument('--test_criterion', default=None, type=str, help="test criterion")

    # dataset
    parser.add_argument('--train_dataset', required=True, type=str, help="training set")
    parser.add_argument('--test_dataset', default='[None]', type=str, help="testing set")

    # training
    parser.add_argument('--seed', default=0, type=int, help="Random seed")
    parser.add_argument('--batch_size', default=64, type=int,
                        help="Batch size per GPU (effective batch size is batch_size * accum_iter * # gpus")
    parser.add_argument('--accum_iter', default=1, type=int,
                        help="Accumulate gradient iterations (for increasing the effective batch size under memory constraints)")
    parser.add_argument('--epochs', default=800, type=int, help="Maximum number of epochs for the scheduler")

    parser.add_argument('--weight_decay', type=float, default=0.05, help="weight decay (default: 0.05)")
    parser.add_argument('--lr', type=float, default=None, metavar='LR', help='learning rate (absolute lr)')
    parser.add_argument('--blr', type=float, default=1.5e-4, metavar='LR',
                        help='base learning rate: absolute_lr = base_lr * total_batch_size / 256')
    parser.add_argument('--min_lr', type=float, default=0., metavar='LR',
                        help='lower lr bound for cyclic schedulers that hit 0')
    parser.add_argument('--warmup_epochs', type=float, default=40.0, metavar='N', help='epochs to warmup LR (supports fractional values)')
    parser.add_argument('--lr_schedule_units', default='epochs', choices=('epochs', 'updates'),
                        help=("Interpret the LR schedule over epoch fraction or over absolute optimizer updates. "
                              "The 'updates' mode requires max_train_updates > 0 and converts warmup_epochs with "
                              "len(train_loader)."))

    parser.add_argument('--amp', type=int, default=0,
                        choices=[0, 1], help="Use Automatic Mixed Precision for pretraining")
    parser.add_argument("--disable_cudnn_benchmark", action='store_true', default=False,
                        help="set cudnn.benchmark = False")
    parser.add_argument('--sfm_iters', type=int, default=2,
                        help="Number of iterative forward passes (>=1). Iter>0 can inject SfM points.")
    parser.add_argument('--iter_loss_weights', type=str, default="",
                        help=("Comma-separated per-iteration loss weights (e.g. '0,1'). "
                              "Must have exactly sfm_iters entries. Empty means all ones."))
    parser.add_argument('--sfm_points_n', type=int, default=1024,
                        help="SfM points: number of GT points to inject per view (0 disables).")
    parser.add_argument('--sfm_points_pct', type=float, default=0.0,
                        help="SfM points: percent of valid GT points per view (used if sfm_points_n==0).")
    parser.add_argument('--sfm_points_n_min', type=int, default=-1,
                        help="Train-only random SfM points lower bound (inclusive). -1 disables range mode.")
    parser.add_argument('--sfm_points_n_max', type=int, default=-1,
                        help="Train-only random SfM points upper bound (inclusive). -1 disables range mode.")
    parser.add_argument('--sfm_points_n_div10_prob', type=float, default=0.0,
                        help="Train-only probability to reduce sampled sfm_points_n by //10 (range mode only).")
    parser.add_argument('--sfm_backend', type=str, default="none",
                        choices=SFM_BACKENDS,
                        help="Use no scaffold, ground-truth points, or precomputed GGPT-SfM points.")
    parser.add_argument('--sfm_gt_overlap_mode', type=str, default="all_views",
                        choices=["all_views", "all_views_dense", "pair_only"],
                        help=("GT sparse SfM overlap seed mode: "
                              "'all_views' uses overlap seeds from all view-pairs involving each view; "
                              "'all_views_dense' recomputes dense reciprocal GT overlap across all selected views; "
                              "'pair_only' uses overlap seeds from only the active pair (i,j)."))
    parser.add_argument('--sfm_min_point_score', type=float, default=0.0,
                        help="SfM points: minimum per-point score (0 disables).")
    parser.add_argument('--sfm_scale_mode', type=str, default="pred",
                        choices=["pred", "gt", "gt2"],
                        help=("Scale rule for sparse scaffold point injection: "
                              "'pred' aligns SfM points to current prediction scale; "
                              "'gt' assumes SfM points are already GT-scale then applies GT norm; "
                              "'gt2' aligns SfM points to GT-normalized depth via per-point median ratio."))
    parser.add_argument('--sfm_train_gt_prob', type=float, default=0.0,
                        help=("Train-only probability to override sfm_backend with 'gt' on a batch. "
                              "Useful for mixing ground-truth and GGPT-SfM scaffolds."))
    parser.add_argument('--sfm_eval_backends', type=str, default="",
                        help=("Comma-separated eval backends (e.g. 'gt,ggptsfm-precomputed'). "
                              "Empty uses args.sfm_backend only."))
    parser.add_argument('--grad_audit', action='store_true', default=False,
                        help="Train-only: log gradient-norm audit for point/decoder/head groups.")
    parser.add_argument('--grad_audit_freq', type=int, default=0,
                        help="Train-only: audit every N optimizer updates (0 uses print_freq).")
    # others
    parser.add_argument('--num_workers', default=8, type=int)
    parser.add_argument('--dist_url', default='env://', help='url used to set up distributed training')

    parser.add_argument('--eval_freq', type=int, default=1, help='Test loss evaluation frequency')
    parser.add_argument("--eval_at_start", action='store_true', default=False, help="evaluate at epoch 0")
    parser.add_argument("--eval_only", action="store_true", help="Evaluate validation loss once and exit.")
    parser.add_argument('--save_freq', default=1, type=int,
                        help='frequence (number of epochs) to save checkpoint in checkpoint-last.pth')
    parser.add_argument('--keep_freq', default=20, type=int,
                        help='frequence (number of epochs) to save checkpoint in checkpoint-%d.pth')
    parser.add_argument('--save_every_updates', default=0, type=int,
                        help='save checkpoint-last every N optimizer updates (0 disables).')
    parser.add_argument('--max_train_updates', default=0, type=int,
                        help='Stop training once global optimizer updates reach this value (0 disables).')
    parser.add_argument('--print_freq', default=20, type=int,
                        help='frequence (number of iterations) to print infos while training')
    parser.add_argument('--rerun_train_freq', default=0, type=int,
                        help='Save training captures every N batches on local rank 0 (N <= 0 disables; requires rerun-sdk and pyinstrument).')
    parser.add_argument('--wandb_project', type=str, default='mast3r', help='wandb project name')

    # output dir
    parser.add_argument('--output_dir', default='./output/', type=str, help="path where to save the output")
    return parser


def _validate_sfm_points_range_args(args):
    has_min = args.sfm_points_n_min >= 0
    has_max = args.sfm_points_n_max >= 0
    if has_min != has_max:
        raise ValueError("sfm_points_n_min and sfm_points_n_max must be set together (or both -1).")
    if has_min is False:
        return False
    if args.sfm_points_n_max < args.sfm_points_n_min:
        raise ValueError(
            f"sfm_points_n_max ({args.sfm_points_n_max}) must be >= sfm_points_n_min ({args.sfm_points_n_min})."
        )
    if args.sfm_points_n_div10_prob < 0.0 or args.sfm_points_n_div10_prob > 1.0:
        raise ValueError(
            f"sfm_points_n_div10_prob must be in [0,1], got {args.sfm_points_n_div10_prob}."
        )
    return True


def _sample_train_sfm_points_n(seed, epoch, data_iter_step, min_n, max_n, div10_prob):
    key = (int(seed) << 32) ^ (int(epoch) * 1000003) ^ int(data_iter_step)
    rng = random.Random(key)
    val = int(rng.randint(int(min_n), int(max_n)))
    if float(div10_prob) > 0.0 and rng.random() < float(div10_prob):
        val = max(1, val // 10)
    return val


def _sample_train_sfm_backend(seed, epoch, data_iter_step, base_backend, gt_prob):
    if float(gt_prob) <= 0.0:
        return base_backend
    if base_backend != "ggptsfm-precomputed":
        return base_backend
    key = (int(seed) << 33) ^ (int(epoch) * 2654435761) ^ (int(data_iter_step) * 1000003)
    rng = random.Random(key)
    if rng.random() < float(gt_prob):
        return "gt"
    return base_backend


def _parse_eval_sfm_backends(arg_backends, default_backend):
    vals = [x.strip() for x in (arg_backends or "").split(",") if x.strip()] or [default_backend]
    out = []
    for b in vals:
        if b not in SFM_BACKENDS:
            raise ValueError(
                f"Unknown sfm_eval_backends entry {b!r}. "
                f"Allowed: {SFM_BACKENDS}"
            )
        if b not in out:
            out.append(b)
    return out


def _parse_iter_loss_weights(arg_weights, sfm_iters):
    n = int(sfm_iters)
    if n < 1:
        raise ValueError(f"sfm_iters must be >= 1, got {sfm_iters}.")
    txt = "" if arg_weights is None else str(arg_weights).strip()
    if txt == "":
        return [1.0] * n
    raw = [x.strip() for x in txt.split(",") if x.strip() != ""]
    vals = []
    for x in raw:
        try:
            v = float(x)
        except ValueError as e:
            raise ValueError(f"Invalid iter_loss_weights entry {x!r}; expected float.") from e
        if not np.isfinite(v):
            raise ValueError(f"iter_loss_weights entry {x!r} is not finite.")
        if v < 0.0:
            raise ValueError(f"iter_loss_weights entry {x!r} must be >= 0.")
        vals.append(v)
    if len(vals) != n:
        raise ValueError(
            f"iter_loss_weights must contain exactly sfm_iters={n} entries, got {len(vals)}: {vals}"
        )
    return vals


def _group_name_for_grad_audit(param_name):
    if param_name.startswith("module."):
        param_name = param_name[len("module."):]

    if (
            "point_encoder" in param_name
            or "point_blocks" in param_name
            or "point_force_" in param_name
            or "iter_adapter_" in param_name
    ):
        return "point"
    if (
            param_name.startswith("decoder_embed")
            or param_name.startswith("dec_blocks")
            or param_name.startswith("dec_blocks2")
            or param_name.startswith("dec_norm")
            or param_name.startswith("mask_token")
    ):
        return "decoder"
    if (
            param_name.startswith("downstream_head1")
            or param_name.startswith("downstream_head2")
    ):
        return "head"
    return "other"


def _collect_grad_audit(model):
    groups = {
        "point": 0.0,
        "decoder": 0.0,
        "head": 0.0,
        "other": 0.0,
    }
    counts = {
        "point": 0,
        "decoder": 0,
        "head": 0,
        "other": 0,
    }
    total_sq = 0.0
    total_count = 0
    for name, p in model.named_parameters():
        if p.grad is None:
            continue
        g = p.grad.detach()
        sq = float((g.float() * g.float()).sum().item())
        grp = _group_name_for_grad_audit(name)
        groups[grp] += sq
        counts[grp] += 1
        total_sq += sq
        total_count += 1
    out = {}
    out["grad_norm_total"] = math.sqrt(total_sq) if total_sq > 0.0 else 0.0
    out["grad_count_total"] = float(total_count)
    for grp in ("point", "decoder", "head", "other"):
        out[f"grad_norm_{grp}"] = math.sqrt(groups[grp]) if groups[grp] > 0.0 else 0.0
        out[f"grad_count_{grp}"] = float(counts[grp])
    return out


def _short_debug_value(value, max_items=4):
    if torch.is_tensor(value):
        with torch.no_grad():
            x = value.detach()
            shape = tuple(x.shape)
            if x.numel() == 0:
                return f"Tensor(shape={shape}, empty)"
            finite = torch.isfinite(x) if x.is_floating_point() or x.is_complex() else torch.ones_like(x, dtype=torch.bool)
            text = f"Tensor(shape={shape}, dtype={x.dtype}, finite={bool(finite.all().item())}"
            if x.is_floating_point() and bool(finite.any().item()):
                xf = x[finite]
                text += (
                    f", min={float(xf.min().item()):.6g}, "
                    f"max={float(xf.max().item()):.6g}, mean={float(xf.mean().item()):.6g}"
                )
            return text + ")"
    if isinstance(value, (list, tuple)):
        vals = list(value[:max_items])
        suffix = ", ..." if len(value) > max_items else ""
        return f"{type(value).__name__}([{', '.join(map(str, vals))}{suffix}])"
    return repr(value)


def _iter_debug_views(obj, prefix="batch"):
    if isinstance(obj, dict):
        if "img" in obj:
            yield prefix, obj
        else:
            for key, value in obj.items():
                yield from _iter_debug_views(value, f"{prefix}.{key}")
    elif isinstance(obj, (list, tuple)):
        for idx, value in enumerate(obj):
            yield from _iter_debug_views(value, f"{prefix}[{idx}]")


def _format_nonfinite_loss_debug(
        *,
        batch,
        details,
        loss_scalar,
        data_iter_step,
        global_rank,
        local_rank,
        term_idx,
        n_terms,
        sfm_backend,
        sfm_points_n,
):
    lines = [
        "NONFINITE_LOSS_DEBUG",
        (
            f"rank={global_rank} local_rank={local_rank} data_iter_step={data_iter_step} "
            f"term={term_idx}/{n_terms} loss={loss_scalar} "
            f"sfm_backend={sfm_backend} sfm_points_n={sfm_points_n}"
        ),
    ]
    if isinstance(details, dict):
        for key in sorted(details):
            lines.append(f"detail[{key}]={_short_debug_value(details[key])}")
    else:
        lines.append(f"details={_short_debug_value(details)}")

    for view_idx, (prefix, view) in enumerate(_iter_debug_views(batch)):
        if view_idx >= 8:
            lines.append("... additional views omitted ...")
            break
        lines.append(f"{prefix}.keys={sorted(map(str, view.keys()))}")
        for key in ("instance", "label", "dataset", "true_shape", "idx", "sample_id"):
            if key in view:
                lines.append(f"{prefix}.{key}={_short_debug_value(view[key])}")
        for key in sorted(k for k in view.keys() if "sfm" in str(k).lower()):
            lines.append(f"{prefix}.{key}={_short_debug_value(view[key])}")
    return "\n".join(lines)


def train(args):
    misc.init_distributed_mode(args)
    global_rank = misc.get_rank()
    world_size = misc.get_world_size()

    print("output_dir: " + args.output_dir)
    if args.output_dir:
        Path(args.output_dir).mkdir(parents=True, exist_ok=True)

    # auto resume
    last_ckpt_fname = os.path.join(args.output_dir, f'checkpoint-last.pth')
    args.resume = last_ckpt_fname if os.path.isfile(last_ckpt_fname) else None
    args.sfm_points_n_range_enabled = _validate_sfm_points_range_args(args)
    if args.sfm_train_gt_prob < 0.0 or args.sfm_train_gt_prob > 1.0:
        raise ValueError(f"sfm_train_gt_prob must be in [0,1], got {args.sfm_train_gt_prob}")
    if args.sfm_train_gt_prob > 0.0 and args.sfm_backend != "ggptsfm-precomputed":
        raise ValueError("Mixing ground truth into training requires --sfm_backend ggptsfm-precomputed.")
    if global_rank == 0 and args.sfm_points_n_range_enabled:
        print(
            f"Train SfM points range enabled: [{args.sfm_points_n_min}, {args.sfm_points_n_max}] "
            f"with div10_prob={args.sfm_points_n_div10_prob} "
            f"(eval/ggpt still use sfm_points_n={args.sfm_points_n})."
        )
    if global_rank == 0 and args.sfm_train_gt_prob > 0:
        print(
            f"Train SfM backend mixing enabled: base={args.sfm_backend}, "
            f"gt_prob={args.sfm_train_gt_prob}."
        )
    eval_sfm_backends = _parse_eval_sfm_backends(args.sfm_eval_backends, args.sfm_backend)
    args.iter_loss_weights_list = _parse_iter_loss_weights(args.iter_loss_weights, args.sfm_iters)
    if global_rank == 0:
        print(f"Eval SfM backends: {eval_sfm_backends}")
        print(f"Iter loss weights: {args.iter_loss_weights_list}")

    print('job dir: {}'.format(os.path.dirname(os.path.realpath(__file__))))
    print("{}".format(args).replace(', ', ',\n'))

    device = "cuda" if torch.cuda.is_available() else "cpu"
    device = torch.device(device)

    # fix the seed
    seed = args.seed + misc.get_rank()
    torch.manual_seed(seed)
    np.random.seed(seed)

    cudnn.benchmark = not args.disable_cudnn_benchmark

    # training dataset and loader
    print('Building train dataset {:s}'.format(args.train_dataset))
    if args.train_dataset in ("None", "[None]", "'[None]'", "[]", ""):
        if args.eval_only:
            data_loader_train = None
        else:
            raise ValueError("train_dataset cannot be [None]. Provide a valid dataset expression.")
    else:
        #  dataset and loader
        data_loader_train = build_dataset(args.train_dataset, args.batch_size, args.num_workers, test=False)
    print('Building test dataset {:s}'.format(args.test_dataset))
    data_loader_test = {}
    for test_name, dataset in validation_datasets(args.test_dataset):
        if test_name in data_loader_test:
            raise ValueError(f"Duplicate test dataset log name {test_name!r} from {dataset!r}")
        data_loader_test[test_name] = build_dataset(dataset, args.batch_size, args.num_workers, test=True)

    # model
    print('Loading model: {:s}'.format(args.model))
    model = eval(args.model)

    # === FREEZING ===
    if args.freeze != 'none':
        # Always freeze encoder if in the choice
        if 'encoder' in args.freeze:
            print(">>> Freezing encoder (patch_embed + enc_blocks + enc_norm + mask_token)")
            for p in model.patch_embed.parameters():
                p.requires_grad = False
            for p in model.enc_blocks.parameters():
                p.requires_grad = False
            for p in model.enc_norm.parameters():
                p.requires_grad = False
            model.mask_token.requires_grad = False

        # Freeze decoders if needed
        if 'decoder' in args.freeze:
            print(">>> Freezing decoders (dec_blocks + dec_blocks2 + decoder_embed + dec_norm)")
            for p in model.decoder_embed.parameters():
                p.requires_grad = False
            for p in model.dec_blocks.parameters():
                p.requires_grad = False
            for p in model.dec_blocks2.parameters():
                p.requires_grad = False
            for p in model.dec_norm.parameters():
                p.requires_grad = False

        # Freeze heads + point_encoder if needed
        if 'heads' in args.freeze:
            print(">>> Freezing downastream heads (downstream_head1 + downstream_head2)")
            for p in model.downstream_head1.parameters():
                p.requires_grad = False
            for p in model.downstream_head2.parameters():
                p.requires_grad = False

    else:
        print(">>> No freezing")

    if not isinstance(args.train_criterion, str) or len(args.train_criterion.strip()) == 0:
        raise ValueError("--train_criterion must be explicitly provided.")

    print(f'>> Creating train criterion = {args.train_criterion}')
    train_criterion = eval(args.train_criterion).to(device)
    print(f'>> Creating test criterion = {args.test_criterion or args.train_criterion}')
    test_criterion = eval(args.test_criterion or args.train_criterion).to(device)

    model.to(device)
    model_without_ddp = model
    print("Model = %s" % str(model_without_ddp))

    if args.pretrained and not args.resume:
        print('Loading pretrained: ', args.pretrained)
        if args.strict_pretrained or str(args.pretrained).lower().endswith(".safetensors"):
            from ggpt_evaluation.utils.scaffold_checkpoint import load_scaffold_weights
            load_scaffold_weights(model, args.pretrained)
        else:
            # Historical backbone ablations deliberately started with partial weights.
            ckpt = torch.load(args.pretrained, map_location="cpu", weights_only=False)
            state = ckpt["model"] if isinstance(ckpt, dict) and "model" in ckpt else ckpt
            print(model.load_state_dict(state, strict=False))
            del ckpt, state

    eff_batch_size = args.batch_size * args.accum_iter * misc.get_world_size()
    if args.lr is None:  # only base_lr is specified
        args.lr = args.blr * eff_batch_size / 256
    print("base lr: %.2e" % (args.lr * 256 / eff_batch_size))
    print("actual lr: %.2e" % args.lr)
    print("accumulate grad iterations: %d" % args.accum_iter)
    print("effective batch size: %d" % eff_batch_size)

    if args.distributed:
        model = torch.nn.parallel.DistributedDataParallel(
            model, device_ids=[args.gpu], find_unused_parameters=True, static_graph=False)
        model_without_ddp = model.module

    # following timm: set wd as 0 for bias and norm layers
    param_groups = misc.get_parameter_groups(model_without_ddp, args.weight_decay)
    optimizer = torch.optim.AdamW(param_groups, lr=args.lr, betas=(0.9, 0.95))
    print(optimizer)
    loss_scaler = NativeScaler()

    def write_log_stats(epoch, train_stats, test_stats):
        if misc.is_main_process():
            if log_writer is not None:
                log_writer.flush()

            log_stats = dict(epoch=epoch, **{f'train_{k}': v for k, v in train_stats.items()})
            for test_name, stats in test_stats.items():
                log_stats.update({test_name + '_' + k: v for k, v in stats.items()})

            with open(os.path.join(args.output_dir, "log.txt"), mode="a", encoding="utf-8") as f:
                f.write(json.dumps(log_stats) + "\n")

    def save_model(epoch, fname, best_so_far, resume_data_iter_step=0, global_update_step=0):
        output_dir = Path(args.output_dir)
        checkpoint_path = output_dir / f"checkpoint-{fname}.pth"
        if misc.is_main_process():
            to_save = {
                'model': model_without_ddp.state_dict(),
                'optimizer': optimizer.state_dict(),
                'scaler': loss_scaler.state_dict(),
                'args': args,
                'epoch': int(epoch),
                'resume_data_iter_step': int(resume_data_iter_step),
                'global_update_step': int(global_update_step),
            }
            if best_so_far is not None:
                to_save['best_so_far'] = best_so_far
            print(f'>> Saving model to {checkpoint_path} ...')
            tmp_path = output_dir / f".checkpoint-{fname}.pth.tmp"
            torch.save(to_save, tmp_path)
            os.replace(tmp_path, checkpoint_path)

    best_so_far = misc.load_model(args=args, model_without_ddp=model_without_ddp,
                                  optimizer=optimizer, loss_scaler=loss_scaler)
    resume_data_iter_step = 0
    global_update_step = 0
    if args.resume and not args.resume.startswith('https'):
        checkpoint_meta = torch.load(args.resume, map_location='cpu', weights_only=False)
        resume_data_iter_step = int(checkpoint_meta.get('resume_data_iter_step', 0))
        global_update_step = int(checkpoint_meta.get('global_update_step', 0))
        if resume_data_iter_step > 0:
            args.start_epoch = int(checkpoint_meta['epoch'])
        del checkpoint_meta
    if best_so_far is None:
        best_so_far = float('inf')
    if args.save_every_updates < 0:
        raise ValueError("save_every_updates must be >= 0.")
    if args.max_train_updates < 0:
        raise ValueError("max_train_updates must be >= 0.")
    if args.lr_schedule_units == 'updates' and args.max_train_updates <= 0:
        raise ValueError("lr_schedule_units='updates' requires max_train_updates > 0.")
    if data_loader_train is not None and resume_data_iter_step >= len(data_loader_train):
        args.start_epoch += 1
        resume_data_iter_step = 0
    if resume_data_iter_step > 0:
        print(f"Resuming mid-epoch: start_epoch={args.start_epoch}, start_data_iter_step={resume_data_iter_step}, "
              f"global_update_step={global_update_step}")
    if global_rank == 0 and args.output_dir is not None:
        log_writer = SummaryWriter(log_dir=args.output_dir)
    else:
        log_writer = None

    if global_rank == 0:
        wandb.init(
            project=args.wandb_project,
            name=args.output_dir.replace("./", "").replace("logs/", "").replace("mast3r/", "").replace("/", "__"),
            config=vars(args),
            dir=args.output_dir,
        )

    if data_loader_train is not None and len(data_loader_train) > 0:
        eval_start_epoch_f = args.start_epoch + (resume_data_iter_step / len(data_loader_train))
    else:
        eval_start_epoch_f = float(args.start_epoch)
    eval_start_step_1000 = int(eval_start_epoch_f * 1000)

    if args.eval_only:
        test_stats = {}
        for test_dataset_idx, (test_name, testset) in enumerate(data_loader_test.items()):
            for sfm_backend_eval in eval_sfm_backends:
                if len(eval_sfm_backends) == 1:
                    test_name_eval = test_name
                else:
                    test_name_eval = f"{test_name}__sfm_{sfm_backend_eval}"
                stats = test_one_epoch(
                    model, test_criterion, testset, test_dataset_idx,
                    device, args.start_epoch, log_writer=log_writer, args=args, prefix=test_name_eval,
                    log_step_1000=eval_start_step_1000, sfm_backend_eval=sfm_backend_eval,
                )
                test_stats[test_name_eval] = stats
        write_log_stats(args.start_epoch, {}, test_stats)
        return

    print(f"Start training for {args.epochs} epochs")
    if data_loader_train is not None and len(data_loader_train) > 0 and args.lr_schedule_units == 'updates':
        warmup_updates = float(args.warmup_epochs) * float(len(data_loader_train))
        print(
            f"LR schedule: units=updates total_updates={args.max_train_updates} "
            f"warmup_updates={warmup_updates:.2f} updates_per_epoch={len(data_loader_train)}"
        )
    start_time = time.time()
    train_stats = test_stats = {}
    for epoch in range(args.start_epoch, args.epochs + 1):
        start_data_iter_step = 0
        if epoch == args.start_epoch:
            start_data_iter_step = resume_data_iter_step
        if data_loader_train is not None and len(data_loader_train) > 0:
            eval_epoch_f = epoch + (start_data_iter_step / len(data_loader_train))
        else:
            eval_epoch_f = float(epoch)
        eval_step_1000 = int(eval_epoch_f * 1000)

        # Save immediately the last checkpoint
        if epoch > args.start_epoch:
            if args.save_freq and epoch % args.save_freq == 0 or epoch == args.epochs:
                save_model(epoch - 1, 'last', best_so_far, resume_data_iter_step=0, global_update_step=global_update_step)

        # Test on multiple datasets
        new_best = False
        if (epoch > 0 or args.eval_at_start) and args.eval_freq > 0 and epoch % args.eval_freq == 0:
            test_stats = {}
            for test_dataset_idx, (test_name, testset) in enumerate(data_loader_test.items()):
                for sfm_backend_eval in eval_sfm_backends:
                    if len(eval_sfm_backends) == 1:
                        test_name_eval = test_name
                    else:
                        test_name_eval = f"{test_name}__sfm_{sfm_backend_eval}"
                    stats = test_one_epoch(
                        model, test_criterion, testset, test_dataset_idx,
                        device, epoch, log_writer=log_writer, args=args, prefix=test_name_eval,
                        log_step_1000=eval_step_1000, sfm_backend_eval=sfm_backend_eval,
                    )
                    test_stats[test_name_eval] = stats
                    if stats['loss_med'] < best_so_far:
                        best_so_far = stats['loss_med']
                        new_best = True

        # Save more stuff
        write_log_stats(epoch, train_stats, test_stats)

        if epoch > args.start_epoch:
            if args.keep_freq and epoch % args.keep_freq == 0:
                save_model(epoch - 1, str(epoch), best_so_far, resume_data_iter_step=0, global_update_step=global_update_step)
            if new_best:
                save_model(epoch - 1, 'best', best_so_far, resume_data_iter_step=0, global_update_step=global_update_step)
        if epoch >= args.epochs:
            break  # exit after writing last test to disk

        def save_step_checkpoint(epoch_idx, next_data_iter_step, current_global_update_step):
            save_model(
                epoch_idx,
                'last',
                best_so_far,
                resume_data_iter_step=next_data_iter_step,
                global_update_step=current_global_update_step,
            )

        # Train
        train_stats, global_update_step = train_one_epoch(
            model, train_criterion, data_loader_train,
            optimizer, device, epoch, loss_scaler,
            log_writer=log_writer,
            args=args,
            start_data_iter_step=start_data_iter_step,
            global_update_step=global_update_step,
            save_step_callback=save_step_checkpoint,
        )
        if args.max_train_updates > 0 and global_update_step >= args.max_train_updates:
            break

    total_time = time.time() - start_time
    total_time_str = str(datetime.timedelta(seconds=int(total_time)))
    print('Training time {}'.format(total_time_str))

    save_final_model(args, args.epochs, model_without_ddp, best_so_far=best_so_far)


def save_final_model(args, epoch, model_without_ddp, best_so_far=None):
    output_dir = Path(args.output_dir)
    checkpoint_path = output_dir / 'checkpoint-final.pth'
    to_save = {
        'args': args,
        'model': model_without_ddp if isinstance(model_without_ddp, dict) else model_without_ddp.cpu().state_dict(),
        'epoch': epoch
    }
    if best_so_far is not None:
        to_save['best_so_far'] = best_so_far
    print(f'>> Saving model to {checkpoint_path} ...')
    misc.save_on_master(to_save, checkpoint_path)


def build_dataset(dataset, batch_size, num_workers, test=False):
    split = ['Train', 'Test'][test]
    print(f'Building {split} Data loader for dataset: ', dataset)
    loader = get_data_loader(dataset,
                             batch_size=batch_size,
                             num_workers=num_workers,
                             pin_mem=True,
                             shuffle=not (test),
                             drop_last=not (test))

    print(f"{split} dataset length: ", len(loader))
    return loader


def train_one_epoch(
        model: torch.nn.Module,
        criterion: torch.nn.Module,
        data_loader: Sized,
        optimizer: torch.optim.Optimizer,
        device: torch.device,
        epoch: int,
        loss_scaler,
        args,
        log_writer=None,
        start_data_iter_step=0,
        global_update_step=0,
        save_step_callback=None,
):
    assert torch.backends.cuda.matmul.allow_tf32 == True

    model.train(True)
    metric_logger = misc.MetricLogger(delimiter="  ")
    metric_logger.add_meter('lr', misc.SmoothedValue(window_size=1, fmt='{value:.6f}'))
    header = 'Epoch: [{}]'.format(epoch)
    accum_iter = args.accum_iter
    if start_data_iter_step < 0:
        raise ValueError("start_data_iter_step must be >= 0.")
    if start_data_iter_step % accum_iter != 0:
        raise ValueError(f"start_data_iter_step ({start_data_iter_step}) must be divisible by accum_iter ({accum_iter}).")

    if log_writer is not None:
        print('log_dir: {}'.format(log_writer.log_dir))

    if hasattr(data_loader, 'dataset') and hasattr(data_loader.dataset, 'set_epoch'):
        data_loader.dataset.set_epoch(epoch)
    if hasattr(data_loader, 'sampler') and hasattr(data_loader.sampler, 'set_epoch'):
        data_loader.sampler.set_epoch(epoch)
    sampler_can_resume_directly = hasattr(data_loader, 'sampler') and hasattr(data_loader.sampler, 'set_start_iter')
    if sampler_can_resume_directly:
        data_loader.sampler.set_start_iter(start_data_iter_step)
        if start_data_iter_step > 0 and croco_misc.get_rank() == 0:
            print(f"Direct sampler resume at data_iter_step={start_data_iter_step}; "
                  "no dataloader replay/skip pass is needed.")

    optimizer.zero_grad()

    global_rank = croco_misc.get_rank()
    local_rank = int(getattr(args, "gpu", 0))
    batches = metric_logger.log_every(data_loader, args.print_freq, header)
    current_base_lr = None
    sfm_points_range_enabled = bool(getattr(args, "sfm_points_n_range_enabled", False))
    grad_audit_every_updates = int(args.grad_audit_freq)
    if grad_audit_every_updates <= 0:
        grad_audit_every_updates = int(args.print_freq)
    if grad_audit_every_updates <= 0:
        grad_audit_every_updates = 1
    enumerate_start = start_data_iter_step if sampler_can_resume_directly else 0
    for data_iter_step, batch in enumerate(batches, start=enumerate_start):
        if not sampler_can_resume_directly and data_iter_step < start_data_iter_step:
            continue

        epoch_f = epoch + data_iter_step / len(data_loader)

        # we use a per iteration (instead of per epoch) lr scheduler
        if data_iter_step % accum_iter == 0:
            if args.lr_schedule_units == 'updates':
                current_base_lr = misc.adjust_learning_rate_by_updates(
                    optimizer,
                    global_update_step,
                    len(data_loader),
                    args,
                )
            else:
                current_base_lr = misc.adjust_learning_rate(optimizer, epoch_f, args)

        rerun_train_freq = int(args.rerun_train_freq)
        log_to_rerun_i = rerun_train_freq > 0 and local_rank == 0 and data_iter_step % rerun_train_freq == 0
        if sfm_points_range_enabled:
            sfm_points_n_i = _sample_train_sfm_points_n(
                args.seed,
                epoch,
                data_iter_step,
                args.sfm_points_n_min,
                args.sfm_points_n_max,
                args.sfm_points_n_div10_prob,
            )
        else:
            sfm_points_n_i = int(args.sfm_points_n)
        sfm_backend_i = _sample_train_sfm_backend(
            args.seed,
            epoch,
            data_iter_step,
            args.sfm_backend,
            args.sfm_train_gt_prob,
        )
        sfm_backend_is_gt_i = float(sfm_backend_i == "gt")

        loss_iter, n_terms = loss_of_one_batch(
            batch,
            model,
            criterion,
            device,
            symmetrize_batch=True,
            use_amp=bool(args.amp),
            ret='losses',
            log_to_rerun=log_to_rerun_i,
            rerun_save_path=(
                f"{args.output_dir}/rerun_train_logs/"
                f"rerun_epoch{epoch:04d}_iter{data_iter_step:06d}_rank{global_rank:04d}.rrd"
            ) if log_to_rerun_i else None,
            sfm_iters=args.sfm_iters,
            iter_loss_weights=args.iter_loss_weights_list,
            sfm_points_n=sfm_points_n_i,
            sfm_points_pct=args.sfm_points_pct,
            sfm_min_point_score=args.sfm_min_point_score,
            sfm_scale_mode=args.sfm_scale_mode,
            sfm_backend=sfm_backend_i,
            sfm_gt_overlap_mode=args.sfm_gt_overlap_mode,
            iteration_idx=data_iter_step,
        )
        loss_value = 0.0
        loss_details_sum = defaultdict(float)
        loss_details_count = defaultdict(int)
        num_terms = 0

        for loss_term, details in loss_iter:
            if loss_term is None:
                continue
            num_terms += 1
            loss_scalar = float(loss_term.detach())
            if not math.isfinite(loss_scalar):
                print(
                    _format_nonfinite_loss_debug(
                        batch=batch,
                        details=details,
                        loss_scalar=loss_scalar,
                        data_iter_step=data_iter_step,
                        global_rank=global_rank,
                        local_rank=local_rank,
                        term_idx=num_terms,
                        n_terms=n_terms,
                        sfm_backend=sfm_backend_i,
                        sfm_points_n=sfm_points_n_i,
                    ),
                    force=True,
                )
                print("Loss is {}, stopping training".format(loss_scalar), force=True)
                sys.exit(1)
            loss_value += loss_scalar
            if isinstance(details, dict):
                for k, v in details.items():
                    loss_details_sum[k] += float(v)
                    loss_details_count[k] += 1

            do_update = ((data_iter_step + 1) % accum_iter == 0) and (num_terms == n_terms)
            loss_scaler(loss_term / accum_iter, optimizer, parameters=model.parameters(),
                        update_grad=do_update)
            if do_update:
                if args.grad_audit and (global_update_step + 1) % grad_audit_every_updates == 0:
                    grad_stats = _collect_grad_audit(model)
                    for k, v in grad_stats.items():
                        loss_details_sum[k] += float(v)
                        loss_details_count[k] += 1
                optimizer.zero_grad()
                global_update_step += 1
                if args.save_every_updates > 0 and global_update_step % args.save_every_updates == 0:
                    if save_step_callback is not None:
                        save_step_callback(epoch, data_iter_step + 1, global_update_step)
                if args.max_train_updates > 0 and global_update_step >= args.max_train_updates:
                    break
            del loss_term

        if num_terms == 0:
            raise ValueError("No loss terms yielded for multi-view batch.")

        loss_details = {}
        for k, v in loss_details_sum.items():
            count = loss_details_count.get(k, 0) or n_terms
            loss_details[k] = v / float(count)

        del batch

        if args.max_train_updates > 0 and global_update_step >= args.max_train_updates:
            break

        lr_group0 = optimizer.param_groups[0]["lr"]
        if current_base_lr is None:
            current_base_lr = lr_group0
        lr_base = float(current_base_lr)
        lr_group_min = float(min(pg["lr"] for pg in optimizer.param_groups))
        lr_group_max = float(max(pg["lr"] for pg in optimizer.param_groups))
        metric_logger.update(epoch=epoch_f)
        metric_logger.update(lr=lr_base)
        metric_logger.update(sfm_points_n=float(sfm_points_n_i))
        metric_logger.update(sfm_backend_gt=sfm_backend_is_gt_i)
        metric_logger.update(sfm_train_gt_prob=args.sfm_train_gt_prob)
        metric_logger.update(loss=loss_value, **loss_details)

        if (data_iter_step + 1) % accum_iter == 0 and ((data_iter_step + 1) % (accum_iter * args.print_freq)) == 0:
            loss_value_reduce = misc.all_reduce_mean(loss_value)  # MUST BE EXECUTED BY ALL NODES
            loss_details_reduce = {name: misc.all_reduce_mean(val) for name, val in loss_details.items()}
            if log_writer is None:
                continue
            """ We use epoch_1000x as the x-axis in tensorboard.
            This calibrates different curves when batch size changes.
            """
            epoch_1000x = int(epoch_f * 1000)
            log_writer.add_scalar('train_loss', loss_value_reduce, epoch_1000x)
            log_writer.add_scalar('train_lr', lr_base, epoch_1000x)
            log_writer.add_scalar('train_lr_group0', lr_group0, epoch_1000x)
            log_writer.add_scalar('train_lr_group_min', lr_group_min, epoch_1000x)
            log_writer.add_scalar('train_lr_group_max', lr_group_max, epoch_1000x)
            log_writer.add_scalar('train_iter', epoch_1000x, epoch_1000x)
            wandb.log({
                "train/train_loss": loss_value_reduce,
                "train/train_lr": lr_base,
                "train/train_lr_group0": lr_group0,
                "train/train_lr_group_min": lr_group_min,
                "train/train_lr_group_max": lr_group_max,
                "train/train_iter": epoch_1000x,
            }, step=epoch_1000x)
            for name, val in loss_details_reduce.items():
                log_writer.add_scalar('train_' + name, val, epoch_1000x)
                wandb.log({f"train/train_{name}": val}, step=epoch_1000x)

    # gather the stats from all processes
    metric_logger.synchronize_between_processes()
    print("Averaged stats:", metric_logger)
    return {k: meter.global_avg for k, meter in metric_logger.meters.items()}, global_update_step


@torch.no_grad()
def test_one_epoch(
        model: torch.nn.Module,
        criterion: torch.nn.Module,
        data_loader: Sized,
        test_dataset_idx: int,
        device: torch.device,
        epoch: int,
        args,
        log_writer=None,
        prefix='test',
        log_step_1000=None,
        sfm_backend_eval=None,
):
    model.eval()
    metric_logger = misc.MetricLogger(delimiter="  ")
    metric_logger.meters = defaultdict(lambda: misc.SmoothedValue(window_size=None))
    header = 'Test Epoch: [{}]'.format(epoch)

    if log_writer is not None:
        print('log_dir: {}'.format(log_writer.log_dir))

    if hasattr(data_loader, 'dataset') and hasattr(data_loader.dataset, 'set_epoch'):
        data_loader.dataset.set_epoch(epoch)
    if hasattr(data_loader, 'sampler') and hasattr(data_loader.sampler, 'set_epoch'):
        data_loader.sampler.set_epoch(epoch)

    sfm_backend_i = args.sfm_backend if sfm_backend_eval is None else str(sfm_backend_eval)
    for data_iter_step, batch in enumerate(metric_logger.log_every(data_loader, args.print_freq, header)):
        epoch_f = epoch + data_iter_step / len(data_loader) + test_dataset_idx * 10
        loss_tuple = loss_of_one_batch(
            batch,
            model,
            criterion,
            device,
            symmetrize_batch=True,
            use_amp=bool(args.amp),
            ret='loss',
            sfm_iters=args.sfm_iters,
            iter_loss_weights=args.iter_loss_weights_list,
            sfm_points_n=args.sfm_points_n,
            sfm_points_pct=args.sfm_points_pct,
            sfm_backend=sfm_backend_i,
            sfm_gt_overlap_mode=args.sfm_gt_overlap_mode,
            sfm_min_point_score=args.sfm_min_point_score,
            sfm_scale_mode=args.sfm_scale_mode,
            iteration_idx=data_iter_step,
        )
        loss_value, loss_details = loss_tuple  # criterion returns two values
        metric_logger.update(loss=float(loss_value), **loss_details)

    results = validation_statistics({name: list(meter.deque) for name, meter in metric_logger.meters.items()})
    print("Validation stats:", results)

    if log_writer is not None:
        if log_step_1000 is None:
            eval_step_1000 = int(1000 * epoch)
        else:
            eval_step_1000 = int(log_step_1000)
        for name, val in results.items():
            log_writer.add_scalar(prefix + '_' + name, val, eval_step_1000)
            wandb.log({f"test/{prefix}_{name}": val}, step=eval_step_1000)

    return results
