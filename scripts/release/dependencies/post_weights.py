"""Fetch or verify the official GGPT point predictor (not the Scaffold3D checkpoint)."""
import argparse
import hashlib
import os
from pathlib import Path
import shutil
import tempfile
from urllib.request import urlopen

ROOT = Path(__file__).resolve().parents[3]
FILENAME = "model.step228000.pth"
REVISION = "d5adabedc96638d5a86a4a6f4b6654b51c426246"
URL = f"https://huggingface.co/YutongGoose/GGPT/resolve/{REVISION}/{FILENAME}"
SHA256 = "12d275da11e34ebae2ff629cf5c38b458488e79c0b69fd8fcf5883167b6012df"
SIZE = 213826807


def verify(path):
    if path.stat().st_size != SIZE:
        raise ValueError(f"Wrong GGPT weight size: {path} (expected {SIZE} bytes)")
    h = hashlib.sha256()
    with path.open("rb") as f:
        for block in iter(lambda: f.read(1 << 20), b""):
            h.update(block)
    if h.hexdigest() != SHA256:
        raise ValueError(f"Wrong GGPT weight SHA-256: {path}")


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--path", type=Path, default=ROOT / "third_party/GGPT/ckpts" / FILENAME)
    p.add_argument("--fetch", action="store_true", help="download the pinned public artifact if missing")
    args = p.parse_args()
    path = args.path.absolute()
    if args.fetch and not path.exists():
        path.parent.mkdir(parents=True, exist_ok=True)
        with tempfile.NamedTemporaryFile(dir=path.parent) as tmp:
            with urlopen(URL, timeout=90) as response:
                shutil.copyfileobj(response, tmp)
            tmp.flush()
            verify(Path(tmp.name))
            os.link(tmp.name, path)  # Never replace an existing weight, even in a race.
    verify(path)
    print(f"{SHA256}  {path} ({SIZE} bytes)")


if __name__ == "__main__":
    main()
