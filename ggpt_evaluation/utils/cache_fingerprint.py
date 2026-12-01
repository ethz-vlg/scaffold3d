from __future__ import annotations

import hashlib
import json
import subprocess
from pathlib import Path
from typing import Any


def checkpoint_version(path: Path) -> str:
    stat = path.stat()
    return f"{stat.st_size}:{stat.st_mtime_ns}:{stat.st_ctime_ns}"


def pair_model_cache_key(model) -> tuple[str, str]:
    for attr in ("_checkpoint_path", "_checkpoint_scaffold_score_variant_ckpt"):
        value = getattr(model, attr, None)
        if isinstance(value, str) and value.strip():
            path = Path(value).resolve()
            return str(path), checkpoint_version(path)
    return f"<override_model_id:{id(model)}>", ""


def _file_sha1(path: Path) -> str:
    h = hashlib.sha1()
    with path.open("rb") as f:
        while True:
            chunk = f.read(1 << 20)
            if not chunk:
                break
            h.update(chunk)
    return h.hexdigest()


def repo_git_head(repo_root: str | Path) -> str:
    root = Path(repo_root).resolve()
    try:
        proc = subprocess.run(
            ["git", "-C", str(root), "rev-parse", "HEAD"],
            stdout=subprocess.PIPE,
            stderr=subprocess.DEVNULL,
            text=True,
            check=False,
        )
    except Exception:
        return "nogit"
    if proc.returncode != 0:
        return "nogit"
    return str(proc.stdout).strip() or "nogit"


def runtime_cache_fingerprint(
        *,
        repo_root: str | Path,
        code_paths: list[str | Path],
        extra: dict[str, Any] | None = None,
) -> str:
    payload = {
        "repo_head": repo_git_head(repo_root),
        "code_sha1": {
            str(Path(p).resolve()): _file_sha1(Path(p).resolve())
            for p in code_paths
        },
        "extra": dict(extra or {}),
    }
    blob = json.dumps(payload, sort_keys=True, separators=(",", ":")).encode("utf-8")
    return hashlib.sha1(blob).hexdigest()[:16]
