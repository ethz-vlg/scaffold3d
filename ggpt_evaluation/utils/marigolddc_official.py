from __future__ import annotations

import json
import os
import subprocess
import sys
import tempfile
from pathlib import Path
from typing import Any

import torch

from .cache_fingerprint import runtime_cache_fingerprint
from .torch_cache import save_torch_atomic


def _checkpoint_revision(checkpoint: str) -> str | None:
    if checkpoint == "prs-eth/marigold-depth-v1-0":
        return "f4fc453d7d217cbe30ddcad3eb311d1ad9a11c4c"
    return None  # A user-supplied local or alternative checkpoint has its own provenance.


def _default_marigolddc_repo_root() -> Path:
    sibling_repo = Path(__file__).resolve().parents[3] / "Marigold-DC"
    if sibling_repo.is_dir():
        return sibling_repo
    legacy_repo = Path(__file__).resolve().parents[2] / "third_party" / "Marigold-DC"
    return legacy_repo


def resolve_marigolddc_repo_root(repo_root: str | Path | None = None) -> Path:
    if repo_root is None:
        env_repo_root = os.environ.get("MARIGOLDDC_REPO_ROOT", "").strip()
        repo_root = Path(env_repo_root) if env_repo_root else _default_marigolddc_repo_root()
    path = Path(repo_root).resolve()
    if path.is_dir() is False:
        raise FileNotFoundError(
            f"Marigold-DC repo not found at {path}. Clone it to ../Marigold-DC, "
            "set MARIGOLDDC_REPO_ROOT, or pass repo_root explicitly."
        )
    return path


def resolve_marigolddc_python(repo_root: str | Path | None = None) -> Path:
    repo = resolve_marigolddc_repo_root(repo_root)
    env_python = os.environ.get("MARIGOLDDC_PYTHON", "").strip()
    if env_python:
        python_path = Path(env_python).expanduser()
    else:
        venv_python = repo / "venv" / "marigold_dc" / "bin" / "python"
        python_path = venv_python if venv_python.is_file() else Path(sys.executable).expanduser()
    if python_path.is_file() is False:
        raise FileNotFoundError(
            f"Marigold-DC Python not found at {python_path}. Set MARIGOLDDC_PYTHON explicitly."
        )
    return python_path


class MarigoldDCWorkerSession:
    def __init__(
            self,
            *,
            repo_root: str | Path | None = None,
            device: str | None = None,
            checkpoint: str = "prs-eth/marigold-depth-v1-0",
            num_inference_steps: int = 50,
            ensemble_size: int = 1,
            processing_resolution: int = 768,
            use_full_precision: bool = False,
            use_tiny_vae: bool = False,
    ):
        self.repo = resolve_marigolddc_repo_root(repo_root)
        self.python_exe = resolve_marigolddc_python(self.repo)
        self.worker_script = Path(__file__).resolve().with_name("_run_marigolddc_worker.py")
        self.device_name = "cuda" if (device is None and torch.cuda.is_available()) else str(device or "cpu")
        self.checkpoint = str(checkpoint)
        self.num_inference_steps = int(num_inference_steps)
        self.ensemble_size = int(ensemble_size)
        self.processing_resolution = int(processing_resolution)
        self.use_full_precision = bool(use_full_precision)
        self.use_tiny_vae = bool(use_tiny_vae)
        self.proc: subprocess.Popen[str] | None = None
        self.stderr_fh = None

    def _spawn(self, *, log_path: Path) -> None:
        if self.proc is not None and self.proc.poll() is None:
            return
        log_path.parent.mkdir(parents=True, exist_ok=True)
        self.stderr_fh = open(log_path, "a", encoding="utf-8")
        cmd = [
            str(self.python_exe),
            str(self.worker_script),
            "--repo_root", str(self.repo),
            "--device", self.device_name,
            "--checkpoint", self.checkpoint,
            "--num_inference_steps", str(self.num_inference_steps),
            "--ensemble_size", str(self.ensemble_size),
            "--processing_resolution", str(self.processing_resolution),
        ]
        revision = _checkpoint_revision(self.checkpoint)
        if revision is not None:
            cmd.extend(["--revision", revision])
        if self.use_full_precision:
            cmd.append("--use_full_precision")
        if self.use_tiny_vae:
            cmd.append("--use_tiny_vae")
        env = dict(os.environ)
        env.setdefault("PYTHONUNBUFFERED", "1")
        self.proc = subprocess.Popen(
            cmd,
            cwd=str(Path(__file__).resolve().parents[2]),
            env=env,
            stdin=subprocess.PIPE,
            stdout=subprocess.PIPE,
            stderr=self.stderr_fh,
            text=True,
            bufsize=1,
        )

    def run_scene(
            self,
            *,
            input_payload: dict[str, object],
            cache_root: Path,
    ) -> torch.Tensor:
        log_path = cache_root / "marigolddc_worker_stderr.log"
        self._spawn(log_path=log_path)
        assert self.proc is not None
        assert self.proc.stdin is not None
        assert self.proc.stdout is not None
        with tempfile.TemporaryDirectory(prefix="marigolddc_scene_", dir=str(cache_root)) as tmp_dir_name:
            tmp_dir = Path(tmp_dir_name)
            input_path = tmp_dir / "scene_input.pt"
            output_path = tmp_dir / "scene_output.pt"
            torch.save(input_payload, str(input_path))
            self.proc.stdin.write(json.dumps({"input": str(input_path), "output": str(output_path)}) + "\n")
            self.proc.stdin.flush()
            line = self.proc.stdout.readline()
            if line == "":
                returncode = self.proc.poll()
                raise RuntimeError(
                    f"Marigold-DC worker exited unexpectedly (returncode={returncode}). See {log_path}."
                )
            reply = json.loads(line)
            if not bool(reply.get("ok", False)):
                raise RuntimeError(
                    f"Marigold-DC worker failed: {reply.get('error', 'unknown error')}. See {log_path}."
                )
            if output_path.is_file() is False:
                raise FileNotFoundError(
                    f"Marigold-DC worker reported success without writing {output_path}. See {log_path}."
                )
            pred_payload = torch.load(str(output_path), map_location="cpu", weights_only=False)
            if not isinstance(pred_payload, dict) or "depth_pred_nhw" not in pred_payload:
                raise KeyError(
                    f"Marigold-DC output at {output_path} is missing 'depth_pred_nhw'. See {log_path}."
                )
            return torch.as_tensor(pred_payload["depth_pred_nhw"]).detach().cpu().float().contiguous()

    def close(self) -> None:
        if self.proc is not None:
            try:
                if self.proc.stdin is not None:
                    self.proc.stdin.close()
            except Exception:
                pass
            if self.proc.poll() is None:
                self.proc.terminate()
                try:
                    self.proc.wait(timeout=5.0)
                except subprocess.TimeoutExpired:
                    self.proc.kill()
                    self.proc.wait(timeout=5.0)
        self.proc = None
        if self.stderr_fh is not None:
            self.stderr_fh.close()
            self.stderr_fh = None


def _run_marigolddc_scene_one_shot(
        *,
        input_payload: dict[str, Any],
        cache_root: Path,
        repo: Path,
        device: str | None,
) -> torch.Tensor:
    python_exe = resolve_marigolddc_python(repo)
    oneshot_script = Path(__file__).resolve().with_name("_run_marigolddc_scene.py")
    stderr_path = cache_root / "marigolddc_scene_stderr.log"
    with tempfile.TemporaryDirectory(prefix="marigolddc_scene_", dir=str(cache_root)) as tmp_dir_name:
        tmp_dir = Path(tmp_dir_name)
        input_path = tmp_dir / "scene_input.pt"
        output_path = tmp_dir / "scene_output.pt"
        torch.save(input_payload, str(input_path))
        cmd = [
            str(python_exe),
            str(oneshot_script),
            "--repo_root", str(repo),
            "--input", str(input_path),
            "--output", str(output_path),
            "--device", "cuda" if device is None else str(device),
        ]
        env = dict(os.environ)
        env.setdefault("PYTHONUNBUFFERED", "1")
        stderr_path.parent.mkdir(parents=True, exist_ok=True)
        with open(stderr_path, "a", encoding="utf-8") as stderr_fh:
            proc = subprocess.run(
                cmd,
                cwd=str(Path(__file__).resolve().parents[2]),
                env=env,
                stdout=subprocess.DEVNULL,
                stderr=stderr_fh,
                text=True,
                check=False,
            )
        if int(proc.returncode) != 0:
            raise RuntimeError(
                f"Marigold-DC one-shot scene subprocess failed (returncode={proc.returncode}). See {stderr_path}."
            )
        if output_path.is_file() is False:
            raise FileNotFoundError(
                f"Marigold-DC one-shot scene subprocess finished without writing {output_path}. See {stderr_path}."
            )
        pred_payload = torch.load(str(output_path), map_location="cpu", weights_only=False)
        if not isinstance(pred_payload, dict) or "depth_pred_nhw" not in pred_payload:
            raise KeyError(
                f"Marigold-DC one-shot output at {output_path} is missing 'depth_pred_nhw'. See {stderr_path}."
            )
        return torch.as_tensor(pred_payload["depth_pred_nhw"]).detach().cpu().float().contiguous()


def run_marigolddc_scene(
        *,
        rgb_n3hw: torch.Tensor,
        depth_condition_nhw: torch.Tensor,
        mask_condition_nhw: torch.Tensor,
        cache_dir: str | Path,
        repo_root: str | Path | None = None,
        device: str | None = None,
        checkpoint: str = "prs-eth/marigold-depth-v1-0",
        num_inference_steps: int = 50,
        ensemble_size: int = 1,
        processing_resolution: int = 768,
        use_full_precision: bool = False,
        use_tiny_vae: bool = False,
        worker_session: MarigoldDCWorkerSession | None = None,
) -> torch.Tensor:
    rgb = torch.as_tensor(rgb_n3hw).detach().cpu().float().contiguous()
    depth_condition = torch.as_tensor(depth_condition_nhw).detach().cpu().float().contiguous()
    mask_condition = torch.as_tensor(mask_condition_nhw).detach().cpu().bool().contiguous()
    if rgb.ndim != 4 or rgb.shape[1] != 3:
        raise AssertionError(f"Marigold-DC rgb must be [N,3,H,W], got {tuple(rgb.shape)}")
    if depth_condition.ndim != 3:
        raise AssertionError(
            f"Marigold-DC depth_condition must be [N,H,W], got {tuple(depth_condition.shape)}"
        )
    if mask_condition.shape != depth_condition.shape:
        raise AssertionError(
            f"Marigold-DC mask_condition must match depth_condition, got {tuple(mask_condition.shape)} vs "
            f"{tuple(depth_condition.shape)}"
        )
    if rgb.shape[0] != depth_condition.shape[0] or tuple(rgb.shape[-2:]) != tuple(depth_condition.shape[-2:]):
        raise AssertionError(
            f"Marigold-DC rgb/depth shape mismatch: rgb={tuple(rgb.shape)} "
            f"depth_condition={tuple(depth_condition.shape)}"
        )

    repo = resolve_marigolddc_repo_root(repo_root)
    _ = resolve_marigolddc_python(repo)
    worker_script = Path(__file__).resolve().with_name("_run_marigolddc_worker.py")
    runtime_fp = runtime_cache_fingerprint(
        repo_root=repo,
        code_paths=[Path(__file__).resolve(), worker_script, repo / "marigold_dc.py"],
        extra={
            "checkpoint": str(checkpoint),
            "revision": _checkpoint_revision(str(checkpoint)),
            "num_inference_steps": int(num_inference_steps),
            "ensemble_size": int(ensemble_size),
            "processing_resolution": int(processing_resolution),
            "use_full_precision": bool(use_full_precision),
            "use_tiny_vae": bool(use_tiny_vae),
        },
    )
    cache_root = Path(cache_dir).resolve() / "marigolddc" / f"rt_{runtime_fp}"
    cache_root.mkdir(parents=True, exist_ok=True)
    cache_path = cache_root / "depth_pred.pt"
    if cache_path.is_file():
        cached = torch.load(str(cache_path), map_location="cpu", weights_only=False)
        if isinstance(cached, dict) and "depth_pred_nhw" in cached:
            depth_pred = torch.as_tensor(cached["depth_pred_nhw"]).detach().cpu().float()
            if tuple(depth_pred.shape) == tuple(depth_condition.shape):
                return depth_pred

    input_payload = {
        "rgb_nv3hw": rgb,
        "depth_condition_nvhw": depth_condition,
        "mask_condition_nvhw": mask_condition,
        "checkpoint": str(checkpoint),
        "revision": _checkpoint_revision(str(checkpoint)),
        "num_inference_steps": int(num_inference_steps),
        "ensemble_size": int(ensemble_size),
        "processing_resolution": int(processing_resolution),
        "use_full_precision": bool(use_full_precision),
        "use_tiny_vae": bool(use_tiny_vae),
    }
    owns_session = worker_session is None
    if worker_session is None:
        worker_session = MarigoldDCWorkerSession(
            repo_root=repo,
            device=device,
            checkpoint=checkpoint,
            num_inference_steps=num_inference_steps,
            ensemble_size=ensemble_size,
            processing_resolution=processing_resolution,
            use_full_precision=use_full_precision,
            use_tiny_vae=use_tiny_vae,
        )
    try:
        try:
            depth_pred = worker_session.run_scene(
                input_payload=input_payload,
                cache_root=cache_root,
            )
        except RuntimeError:
            # A dead persistent worker should not kill the whole eval row. The
            # common failure mode here is an external process death with no
            # Python traceback, so respawn once and retry the same scene.
            worker_session.close()
            try:
                depth_pred = worker_session.run_scene(
                    input_payload=input_payload,
                    cache_root=cache_root,
                )
            except RuntimeError:
                # Fall back to a one-shot subprocess for this scene so the row
                # can keep progressing even if the persistent worker remains
                # unstable for a specific scene.
                worker_session.close()
                depth_pred = _run_marigolddc_scene_one_shot(
                    input_payload=input_payload,
                    cache_root=cache_root,
                    repo=repo,
                    device=device,
                )
    finally:
        if owns_session:
            worker_session.close()

    if tuple(depth_pred.shape) != tuple(depth_condition.shape):
        raise AssertionError(
            f"Marigold-DC depth prediction shape mismatch: expected {tuple(depth_condition.shape)}, "
            f"got {tuple(depth_pred.shape)}"
        )
    save_torch_atomic(cache_path, {"depth_pred_nhw": depth_pred})
    return depth_pred
