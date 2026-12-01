# !/usr/bin/env python3
import argparse
import json
import os
import time
import uuid
from concurrent.futures import ThreadPoolExecutor, as_completed
from pathlib import Path
import sys
from typing import Any, Dict, List, Tuple

import numpy as np
import torch
from tqdm import tqdm


def _prepend_import_path(path: Path) -> None:
    path_str = os.path.realpath(os.path.abspath(str(path)))
    if not os.path.isdir(path_str):
        return
    if path_str in sys.path:
        sys.path.remove(path_str)
    sys.path.insert(0, path_str)


_THIS_FILE = Path(__file__).resolve()
_REPO_ROOT = _THIS_FILE.parents[2]
_prepend_import_path(_REPO_ROOT)

import dust3r.datasets as dsets
import mast3r.datasets as mast_datasets
from croco.utils.misc import get_rank
from dust3r.datasets import get_data_loader
from dust3r.datasets.base.base_stereo_view_dataset import view_name
from scripts.precompute.final_mix_expression import check_final_counts, final_mix_expression, final_mix_indices


def _patch_dataset_registry() -> None:
    for name in dir(mast_datasets):
        if name.startswith("_"):
            continue
        value = getattr(mast_datasets, name)
        if isinstance(value, type):
            setattr(dsets, name, value)


def _assert_fp32(val: Any, key: str) -> None:
    if torch.is_tensor(val) and val.is_floating_point():
        assert val.dtype == torch.float32, f"{key} must be float32"


def _slice_tensor(val: torch.Tensor, b: int, batch_size: int, key: str) -> torch.Tensor:
    if val.shape[0] != batch_size:
        return val
    out = val[b].clone()
    assert out.ndim == val.ndim - 1, f"{key} wrong ndim after slicing"
    return out


def _slice_idx(val: Any, b: int, batch_size: int) -> Any:
    if not isinstance(val, (list, tuple)):
        return val
    out = []
    for item in val:
        if torch.is_tensor(item) and item.shape[0] == batch_size:
            sliced = item[b].clone()
            assert sliced.ndim == item.ndim - 1, "idx wrong ndim after slicing"
            out.append(sliced)
        else:
            out.append(item)
    return out


def _slice_value(val: Any, b: int, batch_size: int, key: str | None = None) -> Any:
    if key == "idx":
        return _slice_idx(val, b, batch_size)
    if torch.is_tensor(val):
        return _slice_tensor(val, b, batch_size, key or "tensor")
    if isinstance(val, (list, tuple)) and len(val) == batch_size:
        return val[b]
    return val


def _sanitize_view(view: Dict[str, Any], b: int, batch_size: int) -> Dict[str, Any]:
    out: Dict[str, Any] = {}
    for key, val in view.items():
        v = _slice_value(val, b, batch_size, key=key)
        if torch.is_tensor(val) and val.shape[0] == batch_size:
            assert torch.is_tensor(v), f"{key} expected tensor after slicing"
            assert v.ndim == val.ndim - 1, f"{key} wrong ndim after slicing"
        if isinstance(val, (list, tuple)) and len(val) == batch_size:
            assert not (isinstance(v, (list, tuple)) and len(v) == batch_size), (
                f"{key} still has batch length after slicing"
            )
        if key == "idx" and isinstance(val, (list, tuple)):
            for item, out_item in zip(val, v):
                if torch.is_tensor(item) and item.shape[0] == batch_size:
                    assert torch.is_tensor(out_item), f"{key} expected tensor slice"
                    assert out_item.ndim == item.ndim - 1, f"{key} wrong ndim after slicing"
        _assert_fp32(v, key)
        out[key] = v
    return out


def _slice_pair_corres(pair_corres: Dict[Tuple[int, int], Any] | None, b: int, batch_size: int):
    if pair_corres is None:
        return None
    out = {}
    for key, entry in pair_corres.items():
        if not isinstance(entry, (list, tuple)):
            out[key] = _slice_value(entry, b, batch_size)
            continue
        if len(entry) == 2:
            pos_i, pos_j = entry
            valid = None
        else:
            pos_i, pos_j, valid = entry[:3]
        pos_i = _slice_value(pos_i, b, batch_size)
        pos_j = _slice_value(pos_j, b, batch_size)
        _assert_fp32(pos_i, "pair_pos_i")
        _assert_fp32(pos_j, "pair_pos_j")
        if valid is None:
            out[key] = (pos_i, pos_j)
        else:
            valid = _slice_value(valid, b, batch_size)
            _assert_fp32(valid, "pair_valid")
            out[key] = (pos_i, pos_j, valid)
    return out


def _is_skippable_loader_error(exc: RuntimeError) -> bool:
    msg = str(exc)
    return "not enough valid views" in msg or "all views invalid" in msg


def _pair_list(pair_corres: Dict[Tuple[int, int], Any]) -> List[Dict[str, Any]]:
    if pair_corres is None:
        return []
    out = []
    for (i, j), entry in pair_corres.items():
        if isinstance(entry, (list, tuple)) and len(entry) >= 1:
            pos_i = entry[0]
            n = int(pos_i.shape[0]) if hasattr(pos_i, "shape") else None
        else:
            n = None
        out.append({"i": int(i), "j": int(j), "n": n})
    out.sort(key=lambda x: (x["i"], x["j"]))
    return out


def _safe_slug(text: str) -> str:
    return (
        text.replace("/", "_")
        .replace(" ", "_")
        .replace(":", "_")
        .replace("__", "_")
    )


def _format_idx(idx_val: Any) -> str:
    if isinstance(idx_val, (list, tuple)):
        parts = [_format_idx(item) for item in idx_val]
        return "-".join(p for p in parts if p)
    if torch.is_tensor(idx_val):
        if idx_val.ndim == 0:
            return str(int(idx_val.item()))
        if idx_val.numel() == 1:
            return str(int(idx_val.view(-1)[0].item()))
        return "x".join(str(int(x)) for x in idx_val.view(-1)[:4].tolist())
    if isinstance(idx_val, (int, np.integer)):
        return str(int(idx_val))
    return ""


def _shape_hw_from_tensor(x: Any) -> List[int] | None:
    if not torch.is_tensor(x):
        return None
    if x.ndim == 1 and x.numel() >= 2:
        return [int(x[0].item()), int(x[1].item())]
    if x.ndim >= 2:
        return [int(x.shape[-2]), int(x.shape[-1])]
    return None


def _to_bool_scalar(x: Any) -> bool | None:
    if isinstance(x, bool):
        return x
    if torch.is_tensor(x):
        if x.ndim == 0:
            return bool(x.item())
        if x.numel() == 1:
            return bool(x.view(-1)[0].item())
    return None


def _atomic_torch_save(obj: Any, path: Path) -> None:
    tmp_name = f".{path.name}.tmp.{os.getpid()}.{uuid.uuid4().hex}"
    tmp_path = path.with_name(tmp_name)
    torch.save(obj, tmp_path)
    os.replace(tmp_path, path)


def _make_part_loader(dataset: Any, args: argparse.Namespace) -> tuple[Any, int, int]:
    base_world_size = 1
    base_rank = 0
    if torch.distributed.is_initialized():
        base_world_size = int(torch.distributed.get_world_size())
        base_rank = int(torch.distributed.get_rank())

    effective_world_size = int(base_world_size * args.num_parts)
    effective_rank = int(base_rank * args.num_parts + args.part_id)

    if args.final_mix is not None:
        dataset.set_epoch(args.seed)
        native = dataset.make_sampler(args.batch_size)
        native.set_epoch(args.seed)
        indices = final_mix_indices(native, dataset._resolution_num_views_pair, args.seed)
        return (torch.utils.data.DataLoader(dataset, batch_size=args.batch_size, sampler=indices,
                                            num_workers=args.num_workers, pin_memory=True,
                                            collate_fn=dsets.custom_collate), 1, 0)

    if effective_world_size == 1:
        loader = get_data_loader(
            dataset,
            batch_size=args.batch_size,
            num_workers=args.num_workers,
            pin_mem=True,
            shuffle=True,
            drop_last=True,
        )
        if hasattr(loader, "dataset") and hasattr(loader.dataset, "set_epoch"):
            loader.dataset.set_epoch(args.seed)
        if hasattr(loader, "sampler") and hasattr(loader.sampler, "set_epoch"):
            loader.sampler.set_epoch(args.seed)
        return loader, effective_world_size, effective_rank

    sampler = None
    try:
        sampler = dataset.make_sampler(
            args.batch_size,
            shuffle=True,
            world_size=effective_world_size,
            rank=effective_rank,
            drop_last=True,
        )
    except (AttributeError, NotImplementedError):
        pass

    if sampler is None:
        if torch.distributed.is_initialized():
            sampler = torch.utils.data.DistributedSampler(
                dataset,
                num_replicas=effective_world_size,
                rank=effective_rank,
                shuffle=True,
                drop_last=True,
            )
        else:
            full_indices = np.arange(len(dataset), dtype=np.int64)
            part_indices = full_indices[effective_rank::effective_world_size]
            assert len(part_indices) > 0, (
                f"empty part shard for rank={effective_rank} world_size={effective_world_size} "
                f"on dataset of size {len(dataset)}"
            )
            sampler = torch.utils.data.SubsetRandomSampler(part_indices.tolist())

    loader = torch.utils.data.DataLoader(
        dataset,
        sampler=sampler,
        batch_size=args.batch_size,
        num_workers=args.num_workers,
        pin_memory=True,
        drop_last=True,
        collate_fn=dsets.custom_collate,
    )
    if hasattr(dataset, "set_epoch"):
        dataset.set_epoch(args.seed)
    if hasattr(sampler, "set_epoch"):
        sampler.set_epoch(args.seed)
    return loader, effective_world_size, effective_rank


def main() -> None:
    parser = argparse.ArgumentParser(description="Build multi-view manifest for offline precompute.")
    source = parser.add_mutually_exclusive_group(required=True)
    source.add_argument("--dataset", help="Dataset string, same format as training.")
    source.add_argument("--final-mix", type=Path, metavar="PREPARED", help="Prepare the 11-source Table B2 training mixture.")
    parser.add_argument("--out_root", default="datasets/mast3r_precomputed_epoch0", help="Output directory root.")
    parser.add_argument("--batch_size", type=int, default=32)
    parser.add_argument("--num_workers", type=int, default=64)
    parser.add_argument("--batch_workers", type=int, default=64, help="Threads processing batches concurrently.")
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument("--max_samples", type=int, default=0, help="0 means no limit.")
    parser.add_argument("--num_parts", type=int, default=1, help="Split one deterministic stream into N disjoint parts.")
    parser.add_argument("--part_id", type=int, default=0, help="Part id in [0, num_parts).")
    parser.add_argument("--index_name", default="index.jsonl", help="Index filename to write under out_root.")
    parser.add_argument("--meta_name", default="index_meta.json", help="Meta filename to write under out_root.")
    parser.add_argument("--id_offset", type=int, default=0, help="Optional integer offset added to saved sample ids.")
    args = parser.parse_args()

    if args.final_mix is not None:
        if (args.batch_size != 32 or args.num_parts != 1 or args.max_samples or
                int(os.environ.get("WORLD_SIZE", "1")) != 1):
            parser.error("--final-mix builds the full mixture in blocks of 32 with one process")
        try:
            args.dataset = final_mix_expression(args.final_mix)
            Path(args.out_root).mkdir(parents=True, exist_ok=False)
        except (OSError, ValueError) as exc:
            parser.error(str(exc))

    if args.num_parts <= 0:
        raise ValueError("--num_parts must be >= 1")
    if args.part_id < 0 or args.part_id >= args.num_parts:
        raise ValueError(f"--part_id must be in [0, {args.num_parts - 1}]")

    torch.multiprocessing.set_sharing_strategy("file_system")
    _patch_dataset_registry()

    torch.manual_seed(args.seed)
    np.random.seed(args.seed)

    root_dir = Path(args.out_root)
    if args.num_parts == 1 and root_dir.is_dir() and any(root_dir.iterdir()):
        parser.error(f"Output directory is not empty: {root_dir}; use a new directory for each draw")
    samples_dir = root_dir / "samples"
    samples_dir.mkdir(parents=True, exist_ok=True)
    index_path = root_dir / args.index_name
    meta_path = root_dir / args.meta_name

    if index_path.exists() or meta_path.exists():
        parser.error("An index or metadata file already exists for this part; choose new output paths")
    index_path.touch(exist_ok=False)
    init_meta = {
        "status": "running",
        "dataset": args.dataset,
        "seed": args.seed,
        "num_parts": args.num_parts,
        "part_id": args.part_id,
        "id_offset": args.id_offset,
        "index_name": args.index_name,
        "meta_name": args.meta_name,
        "created_at": time.strftime("%Y-%m-%d %H:%M:%S"),
    }
    meta_path.write_text(json.dumps(init_meta, indent=2), encoding="utf-8")

    t_dataset_build = time.time()
    print("build_manifest: dataset construction start", flush=True)
    if isinstance(args.dataset, str):
        eval_globals = dict(dsets.__dict__)
        eval_globals.update(globals())
        dataset = eval(args.dataset, eval_globals)
    else:
        dataset = args.dataset
    print(
        f"build_manifest: dataset construction done in {time.time() - t_dataset_build:.2f}s",
        flush=True,
    )

    t_loader_build = time.time()
    print("build_manifest: dataloader construction start", flush=True)
    loader, effective_world_size, effective_rank = _make_part_loader(dataset, args)
    print(
        f"build_manifest: dataloader construction done in {time.time() - t_loader_build:.2f}s",
        flush=True,
    )
    if get_rank() == 0:
        print(
            "Manifest shard config: "
            f"effective_world_size={effective_world_size}, "
            f"effective_rank={effective_rank}, "
            f"loader_batches={len(loader)}, "
            f"batch_size={args.batch_size}"
        )

    total = 0
    part_capacity = int(len(loader) * args.batch_size)
    assert part_capacity > 0, "part_capacity must be > 0"
    counts_by_dataset: Dict[str, int] = {}
    counts_by_views: Dict[int, int] = {}
    batch_workers = max(1, args.batch_workers)

    all_records: List[Dict[str, Any]] = []
    load_time = 0.0
    consume_wait_time = 0.0
    worker_time = 0.0
    num_batches_loaded = 0
    num_consumes = 0
    with index_path.open("w", encoding="utf-8") as index_f:
        def _process_batch(
                views: List[Dict[str, Any]],
                pair_corres: Dict[Tuple[int, int], Tuple[torch.Tensor, torch.Tensor, torch.Tensor]],
                selected_indices: List[int],
                sample_ids: List[int],
                batch_size: int,
                num_views: int,
        ) -> Dict[str, Any]:
            t_start = time.time()
            records: List[Dict[str, Any]] = []
            local_counts_by_dataset: Dict[str, int] = {}
            local_counts_by_views: Dict[int, int] = {}
            for b, sample_id_int in zip(selected_indices, sample_ids):
                sample_views = [_sanitize_view(view, b, batch_size) for view in views]
                sample_pair_corres = _slice_pair_corres(pair_corres, b, batch_size)
                pair_list = _pair_list(sample_pair_corres)

                view_names = [view_name(v) for v in sample_views]
                view_true_shapes = [_shape_hw_from_tensor(v.get("true_shape")) for v in sample_views]
                view_img_shapes = [_shape_hw_from_tensor(v.get("img")) for v in sample_views]
                view_metric_flags = [_to_bool_scalar(v.get("is_metric_scale")) for v in sample_views]
                dataset_name = sample_views[0].get("dataset", "unknown")
                label = sample_views[0].get("label", "unknown")
                instance = sample_views[0].get("instance", "unknown")
                idx_val = sample_views[0].get("idx", "")
                idx_str = _format_idx(idx_val)

                dataset_slug = _safe_slug(str(dataset_name))
                label_slug = _safe_slug(str(label))
                instance_slug = _safe_slug(str(instance))

                detail = f"nv{num_views:02d}_b{b:02d}_{dataset_slug}"
                sample_id_v2 = f"{sample_id_int:06d}__{detail}"

                if idx_str:
                    detail += f"__idx{idx_str}"
                if label_slug:
                    detail += f"__{label_slug}"
                if instance_slug:
                    detail += f"__{instance_slug}"

                sample_id = sample_id_v2

                sample = {
                    "id": sample_id_int,
                    "id_str": sample_id,
                    "views": sample_views,
                    "pair_corres": sample_pair_corres,
                    "pair_list": pair_list,
                    "meta": {
                        "dataset": dataset_name,
                        "label": label,
                        "instance": instance,
                        "view_names": view_names,
                        "view_true_shapes": view_true_shapes,
                        "view_img_shapes": view_img_shapes,
                        "view_is_metric_scale": view_metric_flags,
                        "num_views": num_views,
                        "created_at": time.strftime("%Y-%m-%d %H:%M:%S"),
                    },
                }

                sample_path = samples_dir / f"{sample_id}.pt"
                _atomic_torch_save(sample, sample_path)

                records.append(
                    {
                        "id": sample_id_int,
                        "id_str": sample_id,
                        "dataset": dataset_name,
                        "label": label,
                        "instance": instance,
                        "num_views": num_views,
                        "num_pairs": len(pair_list),
                        "sample_path": str(sample_path.relative_to(root_dir)),
                        "view_names": view_names,
                        "view_true_shapes": view_true_shapes,
                        "view_img_shapes": view_img_shapes,
                        "view_is_metric_scale": view_metric_flags,
                    }
                )
                local_counts_by_dataset[dataset_name] = local_counts_by_dataset.get(dataset_name, 0) + 1
                local_counts_by_views[num_views] = local_counts_by_views.get(num_views, 0) + 1
            return {
                "records": records,
                "counts_by_dataset": local_counts_by_dataset,
                "counts_by_views": local_counts_by_views,
                "elapsed": time.time() - t_start,
            }

        def _consume_one(pending: List[Any]) -> Tuple[float, float]:
            if not pending:
                return 0.0, 0.0
            t_wait = time.time()
            for fut in as_completed(pending):
                pending.remove(fut)
                result = fut.result()
                all_records.extend(result["records"])
                for name, count in result["counts_by_dataset"].items():
                    counts_by_dataset[name] = counts_by_dataset.get(name, 0) + count
                for nviews, count in result["counts_by_views"].items():
                    counts_by_views[nviews] = counts_by_views.get(nviews, 0) + count
                return time.time() - t_wait, float(result.get("elapsed", 0.0))
            return time.time() - t_wait, 0.0

        pending: List[Any] = []
        with ThreadPoolExecutor(max_workers=batch_workers) as executor:
            loader_iter = iter(loader)
            pbar = tqdm(
                total=len(loader) if get_rank() == 0 else None,
                desc="manifest",
                unit="batch",
                disable=get_rank() != 0,
            )
            local_seen = 0
            stop_early = False
            skipped_loader_errors = 0
            while True:
                if stop_early:
                    break
                if args.max_samples and total >= args.max_samples:
                    break
                t_load = time.time()
                try:
                    batch = next(loader_iter)
                except StopIteration:
                    break
                except RuntimeError as exc:
                    if args.final_mix is not None or not _is_skippable_loader_error(exc):
                        raise
                    skipped_loader_errors += 1
                    if get_rank() == 0:
                        print(
                            "build_manifest: skipping loader fetch failure "
                            f"({skipped_loader_errors}): {exc}"
                        )
                    continue
                load_time += time.time() - t_load
                num_batches_loaded += 1
                views, pair_corres = batch
                batch_size = int(views[0]["img"].shape[0])
                num_views = len(views)

                keep = batch_size
                if args.max_samples:
                    keep = min(keep, int(args.max_samples - total))
                if keep <= 0:
                    stop_early = True
                    break

                selected_indices: List[int] = list(range(keep))
                sample_ids: List[int] = []
                for _ in range(keep):
                    if local_seen >= part_capacity:
                        raise AssertionError(
                            f"part_capacity exhausted: effective_rank={effective_rank} local_seen={local_seen} "
                            f"part_capacity={part_capacity}"
                        )
                    stream_idx = int(effective_rank * part_capacity + local_seen)
                    sample_ids.append(int(args.id_offset + stream_idx))
                    local_seen += 1
                    total += 1

                pending.append(
                    executor.submit(
                        _process_batch,
                        views,
                        pair_corres,
                        selected_indices,
                        sample_ids,
                        batch_size,
                        num_views,
                    )
                )

                if len(pending) >= batch_workers:
                    waited, worked = _consume_one(pending)
                    consume_wait_time += waited
                    worker_time += worked
                    num_consumes += 1
                if num_batches_loaded:
                    pbar.set_postfix(
                        load=f"{load_time/num_batches_loaded:.2f}s",
                        wait=f"{consume_wait_time/max(1, num_consumes):.2f}s",
                        work=f"{worker_time/max(1, num_consumes):.2f}s",
                    )
                pbar.update(1)

            while pending:
                waited, worked = _consume_one(pending)
                consume_wait_time += waited
                worker_time += worked
                num_consumes += 1
            pbar.close()

        all_records.sort(key=lambda rec: rec["id"])
        for record in all_records:
            index_f.write(json.dumps(record) + "\n")

    if args.final_mix is not None:
        check_final_counts(counts_by_dataset)
    meta = {
        "dataset": args.dataset,
        "seed": args.seed,
        "total_samples": total,
        "batch_size": args.batch_size,
        "num_parts": args.num_parts,
        "part_id": args.part_id,
        "effective_world_size": effective_world_size,
        "effective_rank": effective_rank,
        "id_offset": args.id_offset,
        "id_assignment": "part_contiguous_auto",
        "part_capacity": part_capacity,
        "index_name": args.index_name,
        "meta_name": args.meta_name,
        "counts_by_dataset": counts_by_dataset,
        "counts_by_views": counts_by_views,
        "skipped_loader_errors": skipped_loader_errors,
        "created_at": time.strftime("%Y-%m-%d %H:%M:%S"),
    }
    meta_path.write_text(json.dumps(meta, indent=2), encoding="utf-8")

    if get_rank() == 0:
        print(f"Saved {total} samples to {samples_dir}")
        print(f"Index: {index_path}")
        print(f"Meta: {meta_path}")


if __name__ == "__main__":
    main()
