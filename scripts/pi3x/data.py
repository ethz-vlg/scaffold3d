"""N-view training dataset over Scaffold3D precomputed sample roots.

Reads the same `samples/<id>.pt` files that back `PrecomputedDataset` (which
consumes them as pairs for MASt3R) but returns ALL views, resized to the Pi3X
14-px grid, plus scaffold conditioning built by `pi3x.conditioning`.

Batching: samples within one manifest block share (num_views, H, W) — the
manifest writer guarantees it — so batches are drawn as consecutive chunks of
a block (`BlockBatchSampler`), exactly like PrecomputedDataset.make_sampler.

Loss gating: samples carry their real dataset name (`dataset_name`).
`metric_dataset_names` is derived from the index's `view_is_metric_scale`
(verified perfectly dataset-consistent over the 3M index) and passed to
Pi3XLoss(metric_datasets=...); `NORMAL_LOSS_DATASETS` is the audited clean-GT
tier for Pi3XLoss(normal_datasets=...).
"""

from __future__ import annotations

import json
import time
import warnings
from pathlib import Path

import numpy as np
import torch
import torch.nn.functional as F

from scripts.pi3x.conditioning import build_conditioning
from scripts.pi3x.geometry import depth_to_local_points, homogenize, resize_intrinsics, target_hw

# Datasets whose GT depth yields clean normal maps, per our GT-normal audit
# (development normal checks and Pi3X author guidance, issue #101):
# rendered/synthetic depth or high-quality MVS. ARKitScenes/MegaDepth/WildRGBD/
# Waymo/Co3d have noisy/reprojected depth -> normal loss off there.
NORMAL_LOSS_DATASETS = (
    "StaticThings3D",
    "ScanNet++",
    "BlendedMVS",
    "Habitat",
    "OmniWorldGame",
    "VirtualKitti2",
)


class Pi3XViewsDataset(torch.utils.data.Dataset):
    # Per-worker tolerance for existing-but-unreadable payload files before
    # declaring systemic corruption and aborting the run.
    MAX_UNREADABLE_PAYLOADS = 50

    def __init__(
            self,
            root: str | Path,
            *,
            sfm_dir: str | None,
            gt_prob: float = 0.4,
            sfm_resid_gate: float = 0.0,
            bad_sfm_fallback: str = "none",
            p_depth: float = 0.3,
            p_ray: float = 0.5,
            p_pose: float = 0.2,
            seed: int = 0,
            target_long: int = 518,
    ) -> None:
        """sfm_dir: flat root of GGPT ffgt payloads,
        `<sfm_dir>/<id_str>/sfm_dlt_outputs.bin` (absolute or relative to
        root), e.g. .../ggpt_preprocessed_data/h15_3m_gtgeo. None disables the
        SfM conditioning source (GT-or-nothing per gt_prob).
        """
        self.root = Path(root)
        index_path = self.root / "index.jsonl"
        self.records = [json.loads(line) for line in index_path.open() if line.strip()]
        meta = json.loads((self.root / "index_meta.json").read_text(encoding="utf-8"))
        self.block_size = int(meta["batch_size"])
        if sfm_dir in (None, "", "none"):
            self.sfm_dir = None
        else:
            sfm_path = Path(sfm_dir)
            self.sfm_dir = sfm_path if sfm_path.is_absolute() else self.root / sfm_path
        self.gt_prob = float(gt_prob)
        self.sfm_resid_gate = float(sfm_resid_gate)
        self.bad_sfm_fallback = str(bad_sfm_fallback)
        self.p_depth = float(p_depth)
        self.p_ray = float(p_ray)
        self.p_pose = float(p_pose)
        self.seed = int(seed)
        self.target_long = int(target_long)
        self.epoch = 0
        self._unreadable_payloads = 0

        self.block_bounds = [
            (b * self.block_size, (b + 1) * self.block_size)
            for b in range(len(self.records) // self.block_size)
        ]
        self.block_signatures = []
        for start, end in self.block_bounds:
            sig0 = self._signature(self.records[start])
            for i in range(start + 1, end):
                if self._signature(self.records[i]) != sig0:
                    raise AssertionError(f"mixed shapes within manifest block [{start}, {end})")
            self.block_signatures.append(sig0)

        # Metric-ness is dataset-level in practice; derive the name set from
        # the index rather than hardcoding (flag verified consistent per
        # dataset over the full 3M index). Feed to Pi3XLoss(metric_datasets=).
        metric_by_name: dict[str, set] = {}
        for rec in self.records:
            metric_by_name.setdefault(str(rec["dataset"]), set()).add(all(rec["view_is_metric_scale"]))
        inconsistent = sorted(n for n, flags in metric_by_name.items() if len(flags) > 1)
        if inconsistent:
            raise AssertionError(f"is_metric_scale inconsistent within datasets: {inconsistent}")
        self.metric_dataset_names = tuple(sorted(n for n, flags in metric_by_name.items() if True in flags))

    @staticmethod
    def _signature(rec: dict) -> tuple:
        shapes = tuple(tuple(s) for s in rec["view_img_shapes"])
        return (int(rec["num_views"]), shapes[0])

    def set_epoch(self, epoch: int) -> None:
        self.epoch = int(epoch)

    def __len__(self) -> int:
        return len(self.records)

    @staticmethod
    def _load_with_retry(path: Path, attempts: int = 4):
        """Networked sample roots (NFS here, Lustre on clariden) throw
        transient OSErrors (e.g. ESTALE) that killed multi-hour runs; retrying
        with backoff rides them out."""
        for attempt in range(attempts):
            try:
                return torch.load(path, map_location="cpu", weights_only=False)
            except OSError as exc:
                if attempt == attempts - 1:
                    raise
                wait = 5.0 * (2 ** attempt)
                warnings.warn(f"retrying {path} after OSError ({exc}); attempt {attempt + 1}, wait {wait:.0f}s")
                time.sleep(wait)

    def __getitem__(self, idx: int) -> dict:
        rec = self.records[idx]
        raw = self._load_with_retry(self.root / rec["sample_path"])
        views = raw["views"]
        id_str = str(raw["id_str"])

        src_h, src_w = int(views[0]["depthmap"].shape[0]), int(views[0]["depthmap"].shape[1])
        dst_h, dst_w = target_hw(src_h, src_w, self.target_long)

        intrinsics_src = np.stack([v["camera_intrinsics"].numpy() for v in views])
        intrinsics = torch.from_numpy(resize_intrinsics(intrinsics_src, (src_h, src_w), (dst_h, dst_w)))

        images, depths, valids, skys = [], [], [], []
        for v in views:
            img01 = (v["img"].float() * 0.5 + 0.5).clamp(0, 1)
            # bicubic: sharpest tensor-native kernel (torch has no Lanczos for
            # tensors; a PIL roundtrip is not worth it for this ~1% upscale —
            # and the omega-native 518-grid export will remove this resize).
            images.append(
                F.interpolate(img01[None], size=(dst_h, dst_w), mode="bicubic", antialias=True)[0].clamp(0, 1))
            depth_r = F.interpolate(v["depthmap"][None, None].float(), size=(dst_h, dst_w), mode="nearest")[0, 0]
            depths.append(
                torch.where(torch.isfinite(depth_r) & (depth_r > 0.0), depth_r, torch.zeros_like(depth_r)))
            valids.append(
                F.interpolate(v["valid_mask"][None, None].float(), size=(dst_h, dst_w), mode="nearest")[0, 0] > 0.5)
            skys.append(
                F.interpolate(v["sky_mask"][None, None].float(), size=(dst_h, dst_w), mode="nearest")[0, 0] > 0.5
                if "sky_mask" in v else torch.zeros(dst_h, dst_w, dtype=torch.bool))

        images_t = torch.stack(images)
        depths_t = torch.stack(depths)
        c2w_t = torch.stack([v["camera_pose"].float() for v in views])
        valid_t = torch.stack(valids) & (depths_t > 0.0)
        sky_t = torch.stack(skys)

        gt_local = depth_to_local_points(depths_t, intrinsics)
        gt_world = torch.einsum("vij,vhwj->vhwi", c2w_t, homogenize(gt_local))[..., :3]

        payload_blob = None
        if self.sfm_dir is not None:
            blob_path = self.sfm_dir / id_str / "sfm_dlt_outputs.bin"
            if blob_path.exists():
                try:
                    payload_blob = self._load_with_retry(blob_path, attempts=2)
                except Exception as exc:
                    # A payload that EXISTS but cannot be read is a data bug
                    # (truncated file, schema change, permissions), not the
                    # expected missing-payload case. Warn loudly but keep the
                    # multi-day run alive for ISOLATED files (a single
                    # bit-rotted blob would otherwise crash-loop the resumed
                    # chain forever at the same deterministic batch); if it
                    # looks SYSTEMIC, fail the run rather than silently
                    # training mostly unconditioned (codex review).
                    self._unreadable_payloads += 1
                    warnings.warn(f"UNREADABLE payload {blob_path}: {type(exc).__name__}: {exc} "
                                  f"({self._unreadable_payloads} so far in this worker)")
                    if self._unreadable_payloads > self.MAX_UNREADABLE_PAYLOADS:
                        raise RuntimeError(
                            f"{self._unreadable_payloads} unreadable payloads in one worker "
                            f"(> {self.MAX_UNREADABLE_PAYLOADS}): systemic payload corruption, aborting"
                        ) from exc
                    payload_blob = None

        rng = np.random.default_rng((self.seed, self.epoch, idx))
        cond = build_conditioning(
            rng=rng,
            gt_world=gt_world,
            depths=depths_t,
            intrinsics_pi3x=intrinsics,
            c2w=c2w_t,
            valid=valid_t,
            payload_blob=payload_blob,
            gt_prob=self.gt_prob,
            sfm_resid_gate=self.sfm_resid_gate,
            bad_sfm_fallback=self.bad_sfm_fallback,
            p_depth=self.p_depth,
            p_ray=self.p_ray,
            p_pose=self.p_pose,
        )

        return {
            "images": images_t,
            "depths": depths_t,
            "intrinsics": intrinsics,
            "c2w": c2w_t,
            "gt_local": gt_local,
            "gt_world": gt_world,
            "valid": valid_t,
            "sky": sky_t,
            "cond_depths": cond.depths,
            "cond_poses": cond.poses,
            "cond_support": cond.support,
            "mask_depth": cond.mask_depth,
            "mask_ray": cond.mask_ray,
            "mask_pose": cond.mask_pose,
            "cond_source": cond.source,
            "dataset_name": str(rec["dataset"]),
            "id_str": id_str,
        }


def collate_views(items: list[dict]) -> dict:
    out = {}
    for key in items[0]:
        vals = [it[key] for it in items]
        out[key] = torch.stack(vals) if isinstance(vals[0], torch.Tensor) else vals
    return out


class BlockBatchSampler(torch.utils.data.Sampler[list[int]]):
    """Yield same-shape batches: consecutive chunks within manifest blocks.

    Batch size is either fixed (`batch_size`) or token-budgeted
    (`batch_tokens` > 0): per block, the chunk size becomes
    `batch_tokens // (num_views * H * W / patch_area)`, clamped to
    [1, block size]. Token budgeting is what makes wide view-count ranges
    (2..16) batchable — a 2-view block then gets a large batch and a 16-view
    block a small one at roughly constant activation memory.

    Supports DDP by striding chunks across ranks. Reshuffled per epoch via
    set_epoch (chunk order only; within-chunk order is fixed, matching how the
    manifest was materialized).
    """

    def __init__(self, block_bounds, batch_size: int, *, shuffle: bool = True,
                 seed: int = 0, world_size: int = 1, rank: int = 0, drop_last: bool = True,
                 batch_tokens: int = 0, block_signatures=None, patch_area: int = 14 * 14):
        if batch_tokens > 0 and block_signatures is None:
            raise ValueError("batch_tokens requires block_signatures")
        self.chunks = []
        for block_idx, (start, end) in enumerate(block_bounds):
            if batch_tokens > 0:
                num_views, (h, w) = block_signatures[block_idx]
                sample_tokens = num_views * (h * w) / patch_area
                block_batch = max(1, min(end - start, int(batch_tokens // sample_tokens)))
            else:
                block_batch = batch_size
            i = start
            while i + block_batch <= end:
                self.chunks.append(list(range(i, i + block_batch)))
                i += block_batch
            if not drop_last and i < end:
                self.chunks.append(list(range(i, end)))
        self.shuffle = shuffle
        self.seed = int(seed)
        self.world_size = int(world_size)
        self.rank = int(rank)
        self.epoch = 0
        self.skip = 0

    def set_epoch(self, epoch: int) -> None:
        self.epoch = int(epoch)

    def set_skip(self, skip: int) -> None:
        """Skip the first `skip` batches of this rank's next epoch iteration.

        Resume support: checkpoints record the optimizer step, and the trainer
        converts steps-into-epoch to a sampler skip so a resumed chunk
        CONTINUES the epoch instead of replaying its start (which silently
        limited a chained run to the first chunk's data over and over)."""
        self.skip = int(skip)

    def __len__(self) -> int:
        return len(self.chunks) // self.world_size

    def __iter__(self):
        order = list(range(len(self.chunks)))
        if self.shuffle:
            rng = np.random.default_rng((self.seed, self.epoch))
            rng.shuffle(order)
        usable = (len(order) // self.world_size) * self.world_size
        positions = range(self.rank, usable, self.world_size)
        for k, pos in enumerate(positions):
            if k < self.skip:
                continue
            yield self.chunks[order[pos]]
