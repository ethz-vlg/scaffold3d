from __future__ import annotations

import os
import subprocess
import sys
import tempfile
from pathlib import Path
from typing import Final

import torch

from .benchmark_weights import VGGT_REVISION
from .cache_fingerprint import runtime_cache_fingerprint
from .torch_cache import save_torch_atomic


_CAPA_SUPPORTED_BACKBONES: Final[tuple[str, ...]] = ("vggt", "moge", "unidepth")


def _default_capa_repo_root() -> Path:
    sibling_repo = Path(__file__).resolve().parents[3] / "capa"
    legacy_repo = Path(__file__).resolve().parents[2] / "third_party" / "capa"
    if sibling_repo.is_dir():
        return sibling_repo
    return legacy_repo


def resolve_capa_repo_root(repo_root: str | Path | None = None) -> Path:
    if repo_root is None:
        env_repo_root = os.environ.get("CAPA_REPO_ROOT", "").strip()
        repo_root = Path(env_repo_root) if env_repo_root else _default_capa_repo_root()
    path = Path(repo_root).resolve()
    if path.is_dir() is False:
        raise FileNotFoundError(
            f"CAPA repo not found at {path}. Clone it to ../capa, set CAPA_REPO_ROOT, "
            "or pass repo_root explicitly."
        )
    return path


def resolve_capa_python(backbone: str, *, repo_root: str | Path | None = None) -> Path:
    repo = resolve_capa_repo_root(repo_root)
    env_key = f"CAPA_{str(backbone).upper()}_PYTHON"
    env_python = os.environ.get(env_key, "").strip()
    if env_python:
        python_path = Path(env_python).expanduser()
    else:
        python_path = repo / "venv" / f"{backbone}_env" / "bin" / "python"
        if python_path.is_file() is False:
            python_path = Path(sys.executable)
    if python_path.is_file() is False:
        raise FileNotFoundError(
            f"CAPA Python for backbone={backbone!r} not found at {python_path}. "
            f"Run `bash {repo / 'scripts' / 'setup_env.sh'} {backbone}`, activate the intended venv before launch, "
            f"or set {env_key}."
        )
    return python_path


def resolve_capa_config(
        backbone: str,
        *,
        tuning_mode: str,
        repo_root: str | Path | None = None,
) -> Path:
    repo = resolve_capa_repo_root(repo_root)
    config_path = (repo / "config" / f"{backbone}_{tuning_mode}.yaml").resolve()
    if config_path.is_file() is False:
        raise FileNotFoundError(
            f"CAPA config for backbone={backbone!r} tuning_mode={tuning_mode!r} not found at {config_path}. "
            f"Provide the expected config under {repo / 'config'}."
        )
    return config_path


def pinned_capa_vggt_config(config_path: Path, tmp_dir: Path) -> Path:
    """Resolve the upstream YAML's floating VGGT name without editing its checkout."""
    import yaml
    from huggingface_hub import hf_hub_download

    config = yaml.safe_load(config_path.read_text(encoding="utf-8"))
    if config["ckpt_path"] != "facebook/VGGT-1B":
        return config_path  # An explicitly supplied custom checkpoint is not the paper baseline.
    paths = [Path(hf_hub_download("facebook/VGGT-1B", name, revision=VGGT_REVISION))
             for name in ("config.json", "model.safetensors")]
    snapshot = paths[0].parent
    if not all(path.parent == snapshot and path.is_file() for path in paths):
        raise FileNotFoundError("Expected config.json and model.safetensors in the same pinned VGGT snapshot")
    config["ckpt_path"] = str(snapshot.resolve())
    dst = tmp_dir / "pinned_vggt_lora.yaml"
    dst.write_text(yaml.safe_dump(config, sort_keys=False), encoding="utf-8")
    return dst


def run_capa_scene(
        *,
        backbone: str,
        rgb_n3hw: torch.Tensor,
        depth_condition_nhw: torch.Tensor,
        mask_condition_nhw: torch.Tensor,
        cache_dir: str | Path,
        repo_root: str | Path | None = None,
        tuning_mode: str = "vpt",
        device: str | None = None,
) -> torch.Tensor:
    backbone_name = str(backbone).strip().lower()
    if backbone_name not in _CAPA_SUPPORTED_BACKBONES:
        raise ValueError(
            f"Unsupported CAPA backbone {backbone!r}; expected one of {_CAPA_SUPPORTED_BACKBONES}."
        )
    tuning_mode_name = str(tuning_mode).strip().lower()
    if tuning_mode_name not in {"vpt", "lora"}:
        raise ValueError(f"Unsupported CAPA tuning_mode {tuning_mode!r}; expected 'vpt' or 'lora'.")

    rgb = torch.as_tensor(rgb_n3hw).detach().cpu().float().contiguous()
    depth_condition = torch.as_tensor(depth_condition_nhw).detach().cpu().float().contiguous()
    mask_condition = torch.as_tensor(mask_condition_nhw).detach().cpu().bool().contiguous()
    if rgb.ndim != 4 or rgb.shape[1] != 3:
        raise AssertionError(f"CAPA rgb must be [N,3,H,W], got {tuple(rgb.shape)}")
    if depth_condition.ndim != 3:
        raise AssertionError(f"CAPA depth_condition must be [N,H,W], got {tuple(depth_condition.shape)}")
    if mask_condition.shape != depth_condition.shape:
        raise AssertionError(
            f"CAPA mask_condition must match depth_condition, got {tuple(mask_condition.shape)} vs "
            f"{tuple(depth_condition.shape)}"
        )
    if rgb.shape[0] != depth_condition.shape[0] or tuple(rgb.shape[-2:]) != tuple(depth_condition.shape[-2:]):
        raise AssertionError(
            f"CAPA rgb/depth shape mismatch: rgb={tuple(rgb.shape)} depth_condition={tuple(depth_condition.shape)}"
        )

    repo = resolve_capa_repo_root(repo_root)
    python_exe = resolve_capa_python(backbone_name, repo_root=repo)
    config_path = resolve_capa_config(backbone_name, tuning_mode=tuning_mode_name, repo_root=repo)
    pin_vggt = backbone_name == "vggt" and tuning_mode_name == "lora"
    runtime_fp = runtime_cache_fingerprint(
        repo_root=repo,
        code_paths=[Path(__file__).resolve(), config_path],
        extra={"backbone": backbone_name, "tuning_mode": tuning_mode_name,
               **({"default_weight_revision": VGGT_REVISION} if pin_vggt else {})},
    )
    cache_root = Path(cache_dir).resolve() / config_path.stem / f"rt_{runtime_fp}"
    cache_root.mkdir(parents=True, exist_ok=True)
    cache_path = cache_root / "depth_pred.pt"
    if cache_path.is_file():
        cached = torch.load(str(cache_path), map_location="cpu", weights_only=False)
        if isinstance(cached, dict) and "depth_pred_nhw" in cached:
            depth_pred = torch.as_tensor(cached["depth_pred_nhw"]).detach().cpu().float()
            if tuple(depth_pred.shape) == tuple(depth_condition.shape):
                return depth_pred

    run_log_path = cache_root / "capa_stdout.log"
    input_payload = {
        "rgb_nv3hw": rgb,
        "depth_condition_nvhw": depth_condition,
        "mask_condition_nvhw": mask_condition,
    }
    if device is None:
        device_name = "cuda" if torch.cuda.is_available() else "cpu"
    else:
        device_name = str(device)

    with tempfile.TemporaryDirectory(prefix="capa_scene_", dir=str(cache_root)) as tmp_dir_name:
        tmp_dir = Path(tmp_dir_name)
        input_path = tmp_dir / "scene_input.pt"
        output_dir = tmp_dir / "out"
        torch.save(input_payload, str(input_path))
        cmd = [
            str(python_exe),
            "run.py",
            "--config",
            str(pinned_capa_vggt_config(config_path, tmp_dir) if pin_vggt else config_path),
            "--input",
            str(input_path),
            "--output",
            str(output_dir),
            "--device",
            device_name,
        ]
        env = dict(os.environ)
        env.setdefault("PYTHONUNBUFFERED", "1")
        env.setdefault("CAPA_REPO_ROOT", str(repo))
        deps_nane = repo / ".deps_nane"
        # The shim dir back-fills deps only when CAPA runs on the CALLER'S
        # interpreter (no per-backbone venv). A real venv ships its own deps;
        # injecting the shim there shadows them with ABI-incompatible builds.
        if deps_nane.is_dir() and Path(python_exe) == Path(sys.executable):
            old_pythonpath = env.get("PYTHONPATH", "")
            if old_pythonpath:
                env["PYTHONPATH"] = f"{deps_nane}:{old_pythonpath}"
            else:
                env["PYTHONPATH"] = str(deps_nane)
        proc = subprocess.run(
            cmd,
            cwd=str(repo),
            env=env,
            stdout=subprocess.PIPE,
            stderr=subprocess.STDOUT,
            text=True,
            check=False,
        )
        run_log_path.write_text(proc.stdout or "", encoding="utf-8")
        if proc.returncode != 0:
            raise RuntimeError(
                f"CAPA subprocess failed for backbone={backbone_name!r} with exit code {proc.returncode}. "
                f"See {run_log_path}."
            )
        pred_path = output_dir / f"{input_path.stem}_pred.pt"
        if pred_path.is_file() is False:
            raise FileNotFoundError(
                f"CAPA finished without writing {pred_path}. See {run_log_path}."
            )
        pred_payload = torch.load(str(pred_path), map_location="cpu", weights_only=False)
        if not isinstance(pred_payload, dict) or "depth_pred_nhw" not in pred_payload:
            raise KeyError(
                f"CAPA output at {pred_path} is missing 'depth_pred_nhw'. See {run_log_path}."
            )
        depth_pred = torch.as_tensor(pred_payload["depth_pred_nhw"]).detach().cpu().float().contiguous()

    if tuple(depth_pred.shape) != tuple(depth_condition.shape):
        raise AssertionError(
            f"CAPA depth prediction shape mismatch: expected {tuple(depth_condition.shape)}, "
            f"got {tuple(depth_pred.shape)}"
        )
    save_torch_atomic(cache_path, {"depth_pred_nhw": depth_pred})
    return depth_pred
