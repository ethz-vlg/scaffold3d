from __future__ import annotations

import os
import subprocess
import sys
import tempfile
from pathlib import Path

import torch

from .cache_fingerprint import runtime_cache_fingerprint
from .torch_cache import save_torch_atomic


def _default_omnidc_repo_root() -> Path:
    sibling_repo = Path(__file__).resolve().parents[3] / "OMNI-DC"
    if sibling_repo.is_dir():
        return sibling_repo
    legacy_repo = Path(__file__).resolve().parents[2] / "third_party" / "OMNI-DC"
    return legacy_repo


def resolve_omnidc_repo_root(repo_root: str | Path | None = None) -> Path:
    if repo_root is None:
        env_repo_root = os.environ.get("OMNIDC_REPO_ROOT", "").strip()
        repo_root = Path(env_repo_root) if env_repo_root else _default_omnidc_repo_root()
    path = Path(repo_root).resolve()
    if path.is_dir() is False:
        raise FileNotFoundError(
            f"OMNI-DC repo not found at {path}. Clone it to ../OMNI-DC, "
            "set OMNIDC_REPO_ROOT, or pass repo_root explicitly."
        )
    return path


def resolve_omnidc_python(repo_root: str | Path | None = None) -> Path:
    _ = resolve_omnidc_repo_root(repo_root)
    env_python = os.environ.get("OMNIDC_PYTHON", "").strip()
    if env_python:
        python_path = Path(env_python).expanduser()
    else:
        python_path = Path(sys.executable).expanduser()
    if python_path.is_file() is False:
        raise FileNotFoundError(
            f"OMNI-DC Python not found at {python_path}. Set OMNIDC_PYTHON explicitly."
        )
    return python_path


def run_omnidc_scene(
        *,
        rgb_n3hw: torch.Tensor,
        depth_condition_nhw: torch.Tensor,
        mask_condition_nhw: torch.Tensor,
        cache_dir: str | Path,
        repo_root: str | Path | None = None,
        device: str | None = None,
        load_dav2: bool = True,
) -> torch.Tensor:
    rgb = torch.as_tensor(rgb_n3hw).detach().cpu().float().contiguous()
    depth_condition = torch.as_tensor(depth_condition_nhw).detach().cpu().float().contiguous()
    mask_condition = torch.as_tensor(mask_condition_nhw).detach().cpu().bool().contiguous()
    if rgb.ndim != 4 or rgb.shape[1] != 3:
        raise AssertionError(f"OMNI-DC rgb must be [N,3,H,W], got {tuple(rgb.shape)}")
    if depth_condition.ndim != 3:
        raise AssertionError(f"OMNI-DC depth_condition must be [N,H,W], got {tuple(depth_condition.shape)}")
    if mask_condition.shape != depth_condition.shape:
        raise AssertionError(
            f"OMNI-DC mask_condition must match depth_condition, got {tuple(mask_condition.shape)} vs "
            f"{tuple(depth_condition.shape)}"
        )
    if rgb.shape[0] != depth_condition.shape[0] or tuple(rgb.shape[-2:]) != tuple(depth_condition.shape[-2:]):
        raise AssertionError(
            f"OMNI-DC rgb/depth shape mismatch: rgb={tuple(rgb.shape)} depth_condition={tuple(depth_condition.shape)}"
        )

    repo = resolve_omnidc_repo_root(repo_root)
    python_exe = resolve_omnidc_python(repo)
    runner_script = Path(__file__).resolve().with_name("_run_omnidc_scene.py")
    runtime_fp = runtime_cache_fingerprint(
        repo_root=repo,
        code_paths=[Path(__file__).resolve(), runner_script],
        extra={"load_dav2": bool(load_dav2)},
    )
    cache_root = (
        Path(cache_dir).resolve()
        / ("omnidc_v11" if load_dav2 else "omnidc_v10")
        / f"rt_{runtime_fp}"
    )
    cache_root.mkdir(parents=True, exist_ok=True)
    cache_path = cache_root / "depth_pred.pt"
    if cache_path.is_file():
        cached = torch.load(str(cache_path), map_location="cpu", weights_only=False)
        if isinstance(cached, dict) and "depth_pred_nhw" in cached:
            depth_pred = torch.as_tensor(cached["depth_pred_nhw"]).detach().cpu().float()
            if tuple(depth_pred.shape) == tuple(depth_condition.shape):
                return depth_pred

    run_log_path = cache_root / "omnidc_stdout.log"
    input_payload = {
        "rgb_nv3hw": rgb,
        "depth_condition_nvhw": depth_condition,
        "mask_condition_nvhw": mask_condition,
        "load_dav2": bool(load_dav2),
    }
    device_name = "cuda" if (device is None and torch.cuda.is_available()) else str(device or "cpu")

    with tempfile.TemporaryDirectory(prefix="omnidc_scene_", dir=str(cache_root)) as tmp_dir_name:
        tmp_dir = Path(tmp_dir_name)
        input_path = tmp_dir / "scene_input.pt"
        output_path = tmp_dir / "scene_output.pt"
        torch.save(input_payload, str(input_path))
        cmd = [
            str(python_exe),
            str(runner_script),
            "--repo_root",
            str(repo),
            "--input",
            str(input_path),
            "--output",
            str(output_path),
            "--device",
            device_name,
        ]
        env = dict(os.environ)
        env.setdefault("PYTHONUNBUFFERED", "1")
        proc = subprocess.run(
            cmd,
            cwd=str(Path(__file__).resolve().parents[2]),
            env=env,
            stdout=subprocess.PIPE,
            stderr=subprocess.STDOUT,
            text=True,
            check=False,
        )
        run_log_path.write_text(proc.stdout or "", encoding="utf-8")
        if proc.returncode != 0:
            raise RuntimeError(
                f"OMNI-DC subprocess failed with exit code {proc.returncode}. See {run_log_path}."
            )
        if output_path.is_file() is False:
            raise FileNotFoundError(
                f"OMNI-DC finished without writing {output_path}. See {run_log_path}."
            )
        pred_payload = torch.load(str(output_path), map_location="cpu", weights_only=False)
        if not isinstance(pred_payload, dict) or "depth_pred_nhw" not in pred_payload:
            raise KeyError(
                f"OMNI-DC output at {output_path} is missing 'depth_pred_nhw'. See {run_log_path}."
            )
        depth_pred = torch.as_tensor(pred_payload["depth_pred_nhw"]).detach().cpu().float().contiguous()

    if tuple(depth_pred.shape) != tuple(depth_condition.shape):
        raise AssertionError(
            f"OMNI-DC depth prediction shape mismatch: expected {tuple(depth_condition.shape)}, "
            f"got {tuple(depth_pred.shape)}"
        )
    save_torch_atomic(cache_path, {"depth_pred_nhw": depth_pred})
    return depth_pred
