"""Prepare one real cached FF/DLT chunk or run the unmodified public GGPT on that chunk."""
import argparse
import hashlib
import json
from pathlib import Path
import sys
import zlib

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[2]
GGPT = ROOT / "third_party/GGPT"
sys.path[:0] = [str(HERE), str(GGPT), str(GGPT / "Pointcept"), str(ROOT)]
import numpy as np
import torch
from post_weights import FILENAME, verify

KEYS = ("ff_pts", "ff_pts_conf", "geo_pts", "geo_msks")


def checked(chunk):
    n = len(chunk["ff_pts"])
    expected = {"ff_pts": (n, 3), "ff_pts_conf": (n,), "geo_pts": (n, 3), "geo_msks": (n,)}
    if any(tuple(chunk[k].shape) != shape for k, shape in expected.items()):
        raise ValueError("FF/scaffold chunk shapes do not match")
    mask = chunk["geo_msks"]
    if mask.dtype != torch.bool or not mask.any() or mask.all() or n == 0:
        raise ValueError("This propagation smoke needs both supported and unsupported FF points")
    if not all(torch.isfinite(v).all() for v in (chunk["ff_pts"], chunk["ff_pts_conf"], chunk["geo_pts"][mask])):
        raise ValueError("Nonfinite FF/scaffold inputs")


def prepare(args):
    from ggpt.dataloader.base_dataset import BaseDataset
    from utils.points import umeyama_alignment
    if not 1 <= args.max_points <= 400000:
        raise ValueError("Expected a positive bounded smoke chunk")
    ff, geo = [torch.load(p, map_location="cpu", weights_only=True, mmap=True) for p in (args.ff, args.geom)]
    if ff["_cache_settings"]["init_backend"] != geo["_cache_settings"]["init_backend"]:
        raise ValueError("Use FF and geometry from the same baseline for this smoke")
    mask = geo["dlt_mask_internal"].bool()
    xyz = geo["dlt_points_internal"].float()
    if xyz.shape != ff["ff_points_dev"].shape or mask.shape != xyz.shape[:-1] or mask.sum() < 3:
        raise ValueError("Incompatible cached geometry or insufficient scaffold")
    aligned, _ = umeyama_alignment(B=xyz, A=ff["ff_points_dev"].float(), mask=mask)
    scene = dict(ff_pts=aligned, ff_msks=ff["ff_mask_dev"].bool(), ff_conf=ff["ff_conf_dev"],
                 geo_pts=xyz, geo_msks=mask, images=ff["images_ff_dev"])
    scene["radius"] = aligned[scene["ff_msks"]].std(0).mean().item() * 3
    if not 0 < scene["radius"] < float("inf"):
        raise ValueError("Degenerate or nonfinite scene extent")
    ds = BaseDataset(max_ff_pts_perchunk=args.max_points)
    ds.mode = "demo"  # No GT loaded into the chunk.
    rng = np.random.default_rng(zlib.crc32(args.scene.encode("utf-8")))
    # Only inspect the input mask, never a prediction or a GT error, when selecting the case.
    for attempt in range(1, 33):
        chunk = ds.sample_a_chunk(scene, mask, ds.min_geo_pts_perchunk, ds.min_ff_pts_perchunk, rng)
        if chunk["geo_msks"].any() and not chunk["geo_msks"].all():
            break
    else:
        raise ValueError("No mixed-support real chunk in the first 32 seeded draws")
    chunk = ds.normalize_a_chunk(chunk)
    checked(chunk)
    with args.out.open("xb") as f:
        np.savez(f, **{k: chunk[k].cpu().numpy() for k in KEYS})
    print(json.dumps(dict(scene=args.scene, backend=ff["_cache_settings"]["init_backend"],
                          ff_points=len(chunk["ff_pts"]), support=int(chunk["geo_msks"].sum()),
                          views=int(xyz.shape[0]), draw=attempt, chunk_radius=float(chunk["chunk_radius"]))))


def forward(args):
    from hydra.utils import instantiate
    from omegaconf import OmegaConf
    verify(args.weights)
    with np.load(args.chunk, allow_pickle=False) as a:
        if set(a.files) != set(KEYS):
            raise ValueError("Expected exactly the four GGPT input fields (no GT)")
        chunk = {k: torch.from_numpy(a[k].copy()) for k in KEYS}
    checked(chunk)
    if not torch.cuda.is_available():
        raise RuntimeError("Native PTv3 benchmark requires CUDA; no CPU or substitute model fallback")
    torch.manual_seed(42)
    cfg = OmegaConf.load(GGPT / "configs/benchmark_ggpt.yaml").ggptmodel_config
    if cfg._target_ != "ggpt.model.base.BasePredictor" or cfg.backbone_type != "ptv3" or not cfg.ptv3_config.enable_flash:
        raise RuntimeError("Not the native flash-attention GGPT benchmark configuration")
    model = instantiate(cfg)
    for name, mod in list(sys.modules.items()):
        pkg = name.split(".")[0]
        if pkg in {"ggpt", "pointcept"} and getattr(mod, "__file__", None):
            prefix = GGPT / ("ggpt" if pkg == "ggpt" else "Pointcept/pointcept")
            if not Path(mod.__file__).resolve().is_relative_to(prefix):
                raise RuntimeError(f"Wrong {name} imported from {mod.__file__}")
    state = torch.load(args.weights, map_location="cpu", weights_only=True, mmap=True)
    model.load_state_dict(state, strict=True)
    model.cuda().eval()
    with torch.inference_mode():
        out = model([{k: t.cuda() for k, t in chunk.items()}])
        points, conf = out["ff_pts_out"].cpu(), out["ff_pts_conf_out"].cpu()
    if points.shape != chunk["ff_pts"].shape or conf.shape != chunk["ff_pts_conf"].shape:
        raise RuntimeError("Unexpected native output geometry or confidence shape")
    if not torch.isfinite(points).all() or not torch.isfinite(conf).all() or torch.equal(points, chunk["ff_pts"]):
        raise RuntimeError("Native propagation produced invalid or unchanged output")
    movement = (points-chunk["ff_pts"]).norm(dim=1)
    if not (movement[~chunk["geo_msks"]] > 0).any():
        raise RuntimeError("No unsupported FF point changed")
    print(json.dumps(dict(torch=str(torch.__version__), cuda=torch.version.cuda, device=torch.cuda.get_device_name(),
                          checkpoint_entries=len(state), count=len(points), support=int(chunk["geo_msks"].sum()),
                          mean_xyz_displacement=float(movement.mean()),
                          mean_unsupported_displacement=float(movement[~chunk["geo_msks"]].mean()),
                          points_sha256=hashlib.sha256(points.contiguous().numpy().tobytes()).hexdigest(),
                          confidence_sha256=hashlib.sha256(conf.contiguous().numpy().tobytes()).hexdigest())))


def main():
    p = argparse.ArgumentParser(description=__doc__)
    sub = p.add_subparsers(required=True)
    a = sub.add_parser("prepare")
    for key in ("ff", "geom", "out"):
        a.add_argument("--"+key, required=True, type=Path)
    a.add_argument("--scene", required=True)
    a.add_argument("--max-points", type=int, default=8192)
    a.set_defaults(fn=prepare)
    a = sub.add_parser("forward")
    a.add_argument("--chunk", type=Path, required=True)
    a.add_argument("--weights", type=Path, default=GGPT / "ckpts" / FILENAME)
    a.set_defaults(fn=forward)
    args=p.parse_args()
    args.fn(args)


if __name__ == "__main__":
    main()
