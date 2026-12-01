"""Bridge between the public RGB-only MAtCha process and H16's tensor contract."""
import hashlib
import json
import os
from pathlib import Path
import subprocess
import sys
import tempfile

import cv2
import numpy as np
import torch

from ggpt_evaluation.utils.geometry import closed_form_inverse_se3
from scripts.release.mast3rsfm import worker


def mast3rsfm_runtime_key(*, config_name="unposed"):
    if config_name != "unposed":
        raise ValueError("Only the unposed Table 1 configuration is supported")
    identity = [worker.PIN, worker.WEIGHTS, worker.digest(Path(worker.__file__)), worker.digest(Path(__file__))]
    if root := os.environ.get("SCAFFOLD3D_MAST3RSFM_REPLAY"):
        graphs = sorted(Path(root).glob("*/graph.json"))
        if not graphs:
            raise ValueError("Replay directory contains no recorded graphs")
        identity.append([(p.parent.name, worker.digest(p)) for p in graphs])
    return hashlib.sha256(json.dumps(identity).encode()).hexdigest()[:24]


def run_mast3rsfm_scene(*, images_vhw3, cache_dir, config_name, device):
    images = images_vhw3.detach().cpu().float().contiguous()
    v, h, w, channels = images.shape
    if channels != 3 or v < 2:
        raise ValueError("Expected at least two RGB images")
    rgb = (images.clamp(0, 1) * 255).round().byte().numpy()
    ids = [hashlib.sha256(im.tobytes()).hexdigest() for im in rgb]
    key = worker.image_key(ids)
    root = Path(cache_dir).resolve() / "mast3rsfm" / mast3rsfm_runtime_key(config_name=config_name)
    root.mkdir(parents=True, exist_ok=True)
    out = root / key
    replay = os.environ.get("SCAFFOLD3D_MAST3RSFM_REPLAY")
    graph = Path(replay) / key / "graph.json" if replay else None
    if graph and not graph.is_file():
        raise FileNotFoundError(f"No graph for this ordered RGB input: {graph}")
    if not out.exists():
        with tempfile.TemporaryDirectory(dir=root) as tmp:
            stage = Path(tmp)
            for i, im in enumerate(rgb):
                if not cv2.imwrite(str(stage / f"{i:06d}.png"), im[..., ::-1]):
                    raise OSError("Could not write RGB input")
            gpu = torch.device(device)
            if gpu.type != "cuda":
                raise ValueError("The Table 1 MASt3R-SfM worker requires CUDA")
            index = torch.cuda.current_device() if gpu.index is None else gpu.index
            cmd = [sys.executable, "-s", "-B", worker.__file__, "--images", str(stage),
                   "--out", str(stage / "out"), "--gpu", str(index)]
            if graph:
                cmd.extend(["--replay-graph", str(graph)])
            # Do not import evaluator modules into MAtCha; preserve the caller's
            # PYTHONHASHSEED (unlike -I) and CUDA/runtime settings.
            env = {k: val for k, val in os.environ.items() if k != "PYTHONPATH"}
            subprocess.run(cmd, cwd=tmp, check=True, env=env)
            worker.verify_outputs(stage / "out")
            (stage / "out").rename(out)
    info = worker.verify_outputs(out)
    stored = json.loads((out / "graph.json").read_text())
    if (stored["images"] != ids or stored["raster"] != [h, w]
            or info["graph_mode"] != ("replayed" if graph else "generated")
            or (graph and stored != json.loads(graph.read_text()))):
        raise ValueError("Stored MASt3R-SfM result does not match requested input/graph")
    with np.load(out / "result.npz", allow_pickle=False) as raw:
        points, poses, fovx, fovy = [torch.from_numpy(raw[k]).float() for k in ("points", "c2w", "fovx", "fovy")]
    if (points.shape != (v, h, w, 3) or poses.shape != (v, 4, 4)
            or fovx.shape != (v,) or fovy.shape != (v,)):
        raise ValueError("Unexpected dense prediction or camera dimensions")
    finite = points.isfinite().all(dim=-1)
    intr = torch.eye(3).repeat(v, 1, 1)
    intr[:, 0, 0] = (w / 2) / torch.tan(torch.deg2rad(fovx) / 2)
    intr[:, 1, 1] = (h / 2) / torch.tan(torch.deg2rad(fovy) / 2)
    intr[:, 0, 2], intr[:, 1, 2] = (w - 1) / 2, (h - 1) / 2
    return dict(images_ff=images, points=points.masked_fill(~finite[..., None], float("nan")),
                points_conf=finite.float(), extrinsics=closed_form_inverse_se3(poses), intrinsics=intr)
