#!/usr/bin/env python3
from __future__ import annotations

import argparse
import glob
import os
import os.path as osp
import shutil
import subprocess
from concurrent.futures import ProcessPoolExecutor, as_completed

from tqdm import tqdm


def get_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser()
    parser.add_argument("--raw_dir", required=True)
    parser.add_argument("--output_dir", required=True)
    parser.add_argument("--scene_uids", default="")
    parser.add_argument("--max_uids", type=int, default=0)
    parser.add_argument("--num_workers", type=int, default=8)
    parser.add_argument("--overwrite", action="store_true")
    return parser


def _scene_complete(scene_dir: str) -> bool:
    return (
        osp.isfile(osp.join(scene_dir, "split_info.json"))
        and osp.isdir(osp.join(scene_dir, "color"))
        and osp.isdir(osp.join(scene_dir, "depth"))
        and osp.isdir(osp.join(scene_dir, "camera"))
    )


def _discover_uids(raw_dir: str) -> list[str]:
    video_root = osp.join(raw_dir, "videos", "OmniWorld-Game")
    assert osp.isdir(video_root), f"missing video root: {video_root}"
    uids = [
        osp.basename(path.rstrip("/"))
        for path in glob.glob(osp.join(video_root, "*"))
        if osp.isdir(path)
    ]
    uids = sorted(set(uids))
    assert len(uids) > 0, f"no scene dirs found under {video_root}"
    return uids


def _run_tar_extract(tar_path: str, dst_dir: str) -> None:
    subprocess.run(["tar", "-xzf", tar_path, "-C", dst_dir], check=True)


def _extract_one(uid: str, raw_dir: str, output_dir: str, overwrite: bool) -> tuple[str, str]:
    video_dir = osp.join(raw_dir, "videos", "OmniWorld-Game", uid)
    ann_dir = osp.join(raw_dir, "annotations", "OmniWorld-Game", uid)
    dst_dir = osp.join(output_dir, uid)

    if _scene_complete(dst_dir) and not overwrite:
        return uid, "skipped"

    rgb_tars = sorted(glob.glob(osp.join(video_dir, f"{uid}_rgb_*.tar.gz")))
    depth_tars = sorted(glob.glob(osp.join(ann_dir, f"{uid}_depth_*.tar.gz")))
    others_tars = sorted(glob.glob(osp.join(ann_dir, f"{uid}_others.tar.gz")))
    assert len(rgb_tars) > 0, f"{uid}: no rgb tar files in {video_dir}"
    assert len(depth_tars) > 0, f"{uid}: no depth tar files in {ann_dir}"
    assert len(others_tars) == 1, f"{uid}: expected one others tar in {ann_dir}, got {others_tars}"

    tmp_dir = dst_dir + f".tmp.{os.getpid()}"
    if osp.isdir(tmp_dir):
        shutil.rmtree(tmp_dir)
    os.makedirs(tmp_dir, exist_ok=True)

    try:
        for tar_path in rgb_tars:
            _run_tar_extract(tar_path, tmp_dir)
        for tar_path in depth_tars:
            _run_tar_extract(tar_path, tmp_dir)
        _run_tar_extract(others_tars[0], tmp_dir)

        assert _scene_complete(tmp_dir), f"{uid}: extracted scene is incomplete under {tmp_dir}"

        if osp.isdir(dst_dir):
            if not overwrite:
                raise AssertionError(f"{uid}: destination exists and overwrite is false: {dst_dir}")
            shutil.rmtree(dst_dir)
        shutil.move(tmp_dir, dst_dir)
        return uid, "done"
    finally:
        if osp.isdir(tmp_dir):
            shutil.rmtree(tmp_dir)


def main(args: argparse.Namespace) -> None:
    raw_dir = osp.abspath(args.raw_dir)
    output_dir = osp.abspath(args.output_dir)
    os.makedirs(output_dir, exist_ok=True)

    assert int(args.num_workers) > 0, f"num_workers must be >0, got {args.num_workers}"

    all_uids = _discover_uids(raw_dir)
    selected_uids = [x.strip() for x in str(args.scene_uids).split(",") if x.strip()]
    if selected_uids:
        selected = [uid for uid in all_uids if uid in set(selected_uids)]
        assert len(selected) > 0, f"scene_uids filter removed all scenes: {selected_uids}"
        all_uids = selected
    if int(args.max_uids) > 0:
        all_uids = all_uids[: int(args.max_uids)]

    done = 0
    skipped = 0
    with ProcessPoolExecutor(max_workers=int(args.num_workers)) as ex:
        futures = [
            ex.submit(_extract_one, uid, raw_dir, output_dir, bool(args.overwrite))
            for uid in all_uids
        ]
        for fut in tqdm(as_completed(futures), total=len(futures), desc="Extract OmniWorld-Game"):
            _, status = fut.result()
            if status == "done":
                done += 1
            elif status == "skipped":
                skipped += 1
            else:
                raise AssertionError(f"unexpected extract status: {status}")

    print(
        f"[extract_omniworld_game] total={len(all_uids)} done={done} skipped={skipped} "
        f"output_dir={output_dir}"
    )


if __name__ == "__main__":
    parser = get_parser()
    main(parser.parse_args())
