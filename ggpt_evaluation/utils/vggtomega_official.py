from __future__ import annotations

import hashlib
import math
import os
import sys
from pathlib import Path
from typing import Any

import torch


def vggtomega_image_resolution() -> int | None:
    """Opt in to the official balanced pixel budget without changing old runs."""
    value = os.environ.get("VGGT_OMEGA_IMAGE_RESOLUTION", "").strip()
    if not value:
        return None
    resolution = int(value)
    if resolution <= 0 or resolution % 16:
        raise ValueError("VGGT_OMEGA_IMAGE_RESOLUTION must be a positive multiple of 16")
    return resolution


def vggtomega_target_shape(height: int, width: int, resolution: int) -> tuple[int, int]:
    """Official load_fn.py balanced shape, retaining the evaluation field of view."""
    aspect = float(height) / float(width)
    if not 0.5 <= aspect <= 2.0:
        raise ValueError("Omega balanced preprocessing requires an evaluation aspect ratio in [0.5, 2]")
    if resolution <= 0 or resolution % 16:
        raise ValueError("Omega resolution must be a positive multiple of 16")
    tokens = (resolution // 16) ** 2
    width_patches = math.sqrt(tokens / aspect)
    height_patches = tokens / width_patches
    return max(1, round(height_patches)) * 16, max(1, round(width_patches)) * 16


def resize_vggtomega_images(images: torch.Tensor, height: int, width: int) -> torch.Tensor:
    """Match the official RGB/PIL BICUBIC preprocessing on the common eval crop."""
    import numpy as np
    from PIL import Image

    if images.ndim != 4 or images.shape[-1] != 3:
        raise ValueError("Omega images must have shape [V,H,W,3]")
    if not torch.isfinite(images).all() or float(images.min()) < 0 or float(images.max()) > 1:
        raise ValueError("Omega images must be finite RGB values in [0,1]")
    arrays = (images.detach().cpu().numpy() * 255.0).round().astype(np.uint8)
    resized = [
        np.asarray(Image.fromarray(array).resize((width, height), Image.Resampling.BICUBIC), dtype=np.float32) / 255.0
        for array in arrays
    ]
    return torch.from_numpy(np.stack(resized)).to(device=images.device, dtype=images.dtype).contiguous()


def resolve_vggtomega_repo_root(repo_root: str | Path | None = None) -> Path:
    env_root = os.environ.get("VGGT_OMEGA_REPO_ROOT", "").strip()
    candidates = []
    if repo_root is not None:
        candidates.append(Path(repo_root))
    if env_root:
        candidates.append(Path(env_root))
    candidates.extend(
        [
            Path(__file__).resolve().parents[2] / "third_party" / "vggt-omega",
            Path(__file__).resolve().parents[3] / "vggt-omega",
        ]
    )
    for candidate in candidates:
        path = candidate.expanduser().resolve()
        if (path / "vggt_omega" / "models" / "vggt_omega.py").is_file():
            return path
    raise FileNotFoundError(
        "VGGT-Omega repo checkout not found. Clone facebookresearch/vggt-omega and set "
        "VGGT_OMEGA_REPO_ROOT, or place it at third_party/vggt-omega in this checkout."
    )


def resolve_vggtomega_checkpoint(ckpt_path: str | Path | None = None) -> Path:
    env_ckpt = os.environ.get("VGGT_OMEGA_CKPT", "").strip()
    explicit = ckpt_path if ckpt_path is not None else env_ckpt
    if explicit:
        path = Path(explicit).expanduser()
        if not path.is_file():
            raise FileNotFoundError(f"Explicit VGGT-Omega checkpoint does not exist: {path}")
        return path.resolve()
    try:
        from huggingface_hub import hf_hub_download

        downloaded = hf_hub_download(
            "facebook/VGGT-Omega", filename="vggt_omega_1b_512.pt",
            revision="05654241adc2f218dfb089c373a011f8a7040576",
        )
        return Path(downloaded).resolve()
    except Exception as exc:  # pragma: no cover - depends on external gated access.
        raise FileNotFoundError(
            "VGGT-Omega checkpoint vggt_omega_1b_512.pt is missing and Hugging Face download failed. "
            "The official checkpoint is gated; request access to facebook/VGGT-Omega, then either cache it "
            "with huggingface_hub or set VGGT_OMEGA_CKPT=/path/to/vggt_omega_1b_512.pt."
        ) from exc


def vggtomega_runtime_key(
        *,
        repo_root: str | Path | None = None,
        ckpt_path: str | Path | None = None,
) -> str:
    repo = resolve_vggtomega_repo_root(repo_root)
    ckpt = resolve_vggtomega_checkpoint(ckpt_path)
    digest = hashlib.sha1()
    digest.update(str(repo).encode("utf-8"))
    digest.update(str(ckpt).encode("utf-8"))
    resolution = vggtomega_image_resolution()
    if resolution is not None:
        digest.update(f"official-balanced-pil-bicubic-v1:{resolution}".encode("ascii"))
    try:
        stat = ckpt.stat()
        digest.update(str(int(stat.st_mtime_ns)).encode("ascii"))
        digest.update(str(int(stat.st_size)).encode("ascii"))
    except OSError:
        pass
    return digest.hexdigest()[:16]


def load_vggtomega_model(
        *,
        device: torch.device,
        repo_root: str | Path | None = None,
        ckpt_path: str | Path | None = None,
) -> torch.nn.Module:
    repo = resolve_vggtomega_repo_root(repo_root)
    if str(repo) not in sys.path:
        sys.path.insert(0, str(repo))

    from vggt_omega.models import VGGTOmega

    ckpt = resolve_vggtomega_checkpoint(ckpt_path)
    model = VGGTOmega().to(device).eval()
    blob: Any = torch.load(str(ckpt), map_location="cpu", weights_only=False)
    if isinstance(blob, dict) and "model" in blob and isinstance(blob["model"], dict):
        state = blob["model"]
    elif isinstance(blob, dict) and "state_dict" in blob and isinstance(blob["state_dict"], dict):
        state = blob["state_dict"]
    else:
        state = blob
    missing, unexpected = model.load_state_dict(state, strict=False)
    if len(unexpected) > 0:
        raise RuntimeError(f"Unexpected VGGT-Omega checkpoint keys: {unexpected[:20]}")
    critical_missing = [key for key in missing if not key.startswith("text_alignment_head.")]
    if len(critical_missing) > 0:
        raise RuntimeError(f"Missing VGGT-Omega checkpoint keys: {critical_missing[:20]}")
    return model.to(device).eval()
