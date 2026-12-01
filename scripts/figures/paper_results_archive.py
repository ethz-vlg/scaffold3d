from __future__ import annotations

import hashlib
from pathlib import Path
import subprocess
import tempfile


SCRIPT_DIR = Path(__file__).resolve().parent
REPO_ROOT = SCRIPT_DIR.parents[1]
PAPER_DIR = REPO_ROOT / "paper/GGPT2_NIPS2026"
RESULTS_DIR = PAPER_DIR / "results"
RESULTS_ARCHIVE_STEM = "ggpt_results_jsons.tar.zst"
RESULTS_ARCHIVE_SHA = RESULTS_DIR / f"{RESULTS_ARCHIVE_STEM}.sha256"


def _sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as f:
        for chunk in iter(lambda: f.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def extract_results_archive() -> tuple[Path, tempfile.TemporaryDirectory[str]]:
    parts = sorted(RESULTS_DIR.glob(f"{RESULTS_ARCHIVE_STEM}.part-*"))
    if not parts:
        raise FileNotFoundError(f"Missing {RESULTS_ARCHIVE_STEM}.part-* archive parts under {RESULTS_DIR}.")

    tmpdir = tempfile.TemporaryDirectory(prefix="scaffold3d_results_")
    archive = Path(tmpdir.name) / RESULTS_ARCHIVE_STEM
    with archive.open("wb") as out:
        for part in parts:
            out.write(part.read_bytes())

    if RESULTS_ARCHIVE_SHA.exists():
        expected = RESULTS_ARCHIVE_SHA.read_text(encoding="utf-8").split()[0]
        actual = _sha256(archive)
        if actual != expected:
            raise RuntimeError(f"Checksum mismatch for {RESULTS_ARCHIVE_STEM}: {actual} != {expected}")

    zstd = subprocess.Popen(["zstd", "--long=31", "-dc", str(archive)], stdout=subprocess.PIPE)
    try:
        tar = subprocess.run(["tar", "-xf", "-", "-C", tmpdir.name], stdin=zstd.stdout, check=False)
    finally:
        if zstd.stdout is not None:
            zstd.stdout.close()
    zstd_return = zstd.wait()
    if zstd_return != 0 or tar.returncode != 0:
        raise RuntimeError(f"Failed to extract {RESULTS_ARCHIVE_STEM}.")
    return Path(tmpdir.name), tmpdir
