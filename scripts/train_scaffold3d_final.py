"""Launch the final-stage Scaffold3D recipe through the original training entry point."""

import argparse
import json
import os
from pathlib import Path
import re
import shlex
import sys


REPO = Path(__file__).resolve().parents[1]
CONFIG = REPO / "configs/scaffold3d/final-stage.json"
DATA_PATH = re.compile(r"'{PRECOMPUTED}/([^']+)'")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--precomputed", required=True, type=Path, help="parent of the training and validation draws")
    parser.add_argument("--pretrained", required=True, type=Path, help="trusted V4 initialization checkpoint")
    parser.add_argument("--output", required=True, type=Path, help="new training output directory")
    parser.add_argument("--gpus", type=int, help="local GPU count for a standalone launch (default: 8); omit under torchrun")
    parser.add_argument("--resume", action="store_true", help="resume checkpoint-last.pth from an existing output directory")
    parser.add_argument("--print-only", action="store_true", help="preview trainer arguments without checking files or starting training")
    args = parser.parse_args()
    if args.gpus is not None and args.gpus < 1:
        parser.error("--gpus must be positive")
    # Under torchrun each worker already has a rank; launch the trainer directly.
    # Otherwise each worker would spawn another local eight-process job.
    rank_vars = ("RANK", "LOCAL_RANK", "WORLD_SIZE")
    external = any(k in os.environ for k in rank_vars)
    if external:
        if args.gpus is not None or not all(k in os.environ for k in rank_vars):
            parser.error("under torchrun, omit --gpus and supply RANK, LOCAL_RANK and WORLD_SIZE via the launcher")
        try:
            rank, local_rank, workers = (int(os.environ[k]) for k in rank_vars)
        except ValueError:
            parser.error("torchrun ranks and WORLD_SIZE must be integers")
        if not (0 <= local_rank < workers and 0 <= rank < workers):
            parser.error("invalid torchrun rank or WORLD_SIZE")
        argv = [sys.executable, str(REPO / "train_mast3r.py")]
    else:
        rank, workers = 0, args.gpus or 8
        argv = [sys.executable, "-m", "torch.distributed.run", "--standalone",
                f"--nproc_per_node={workers}", str(REPO / "train_mast3r.py")]
    root, ckpt, output = (p.resolve() for p in (args.precomputed, args.pretrained, args.output))
    if rank == 0 and workers != 8:
        print(f"Note: {workers} GPU(s) × 2 examples = global batch {2 * workers}; the paper used 16.", file=sys.stderr)
    data_dirs = set()

    def resolve_data(match):
        path = root / match.group(1)
        data_dirs.add(path)
        return repr(str(path))

    for group in json.loads(CONFIG.read_text(encoding="utf-8")):
        for token in group:
            token = {"<pretrained>": str(ckpt), "<output>": str(output)}.get(token, token)
            argv.append(DATA_PATH.sub(resolve_data, token))
    if args.print_only:
        print(shlex.join(argv))
        return
    if not ckpt.is_file():
        parser.error(f"missing initialization checkpoint: {ckpt}")
    for path in sorted(data_dirs):
        if not path.is_dir():
            parser.error(f"missing dataset or scaffold directory: {path}")
        if path.parent == root:
            for name in ("index.jsonl", "index_meta.json"):
                if not (path / name).is_file():
                    parser.error(f"missing sample index: {path / name}")
    if args.resume:
        if not (output / "checkpoint-last.pth").is_file():
            parser.error("--resume requires checkpoint-last.pth in the output directory")
    elif output.exists() and (not output.is_dir() or any(output.iterdir())):
        parser.error("choose a new/empty output directory or pass --resume for an interrupted run")
    os.chdir(REPO)
    os.environ.setdefault("WANDB_MODE", "offline")
    os.execv(sys.executable, argv)


if __name__ == "__main__":
    main()
