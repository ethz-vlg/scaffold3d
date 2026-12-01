#!/usr/bin/env python3
from __future__ import annotations

import argparse
import csv
import os
import os.path as osp

from huggingface_hub import hf_hub_download, snapshot_download


def get_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser()
    parser.add_argument("--local_dir", required=True)
    parser.add_argument("--repo_id", default="InternRobotics/OmniWorld")
    parser.add_argument("--metadata_csv", default="")
    parser.add_argument("--scene_uids", default="")
    parser.add_argument("--max_uids", type=int, default=0)
    parser.add_argument("--download_workers", type=int, default=64)
    parser.add_argument("--include_flow", type=int, default=0)
    return parser


def _read_scene_uids(csv_path: str) -> list[str]:
    out: list[str] = []
    with open(csv_path, "r", encoding="utf-8", newline="") as f:
        reader = csv.DictReader(f)
        assert "UID" in reader.fieldnames, f"missing UID column in {csv_path}"
        for row in reader:
            uid = str(row["UID"]).strip()
            if len(uid) == 0:
                continue
            out.append(uid)
    assert len(out) > 0, f"no UIDs found in {csv_path}"
    return out


def _resolve_metadata_csv(local_dir: str, repo_id: str, explicit_csv: str) -> str:
    explicit_csv = str(explicit_csv).strip()
    if explicit_csv:
        assert osp.isfile(explicit_csv), f"missing metadata_csv: {explicit_csv}"
        return osp.abspath(explicit_csv)

    local_csv = osp.join(local_dir, "metadata", "omniworld_game_metadata.csv")
    if osp.isfile(local_csv):
        return local_csv

    downloaded = hf_hub_download(
        repo_id=repo_id,
        repo_type="dataset",
        filename="metadata/omniworld_game_metadata.csv",
    )
    assert osp.isfile(downloaded), f"failed to download metadata csv for {repo_id}"
    return downloaded


def main(args: argparse.Namespace) -> None:
    local_dir = osp.abspath(args.local_dir)
    os.makedirs(local_dir, exist_ok=True)

    metadata_csv = _resolve_metadata_csv(local_dir, str(args.repo_id), str(args.metadata_csv))

    scene_uids = [x.strip() for x in str(args.scene_uids).split(",") if x.strip()]
    if not scene_uids:
        scene_uids = _read_scene_uids(metadata_csv)
    if int(args.max_uids) > 0:
        scene_uids = scene_uids[: int(args.max_uids)]

    assert len(scene_uids) > 0, "no scene_uids selected"
    assert int(args.download_workers) > 0, (
        f"download_workers must be >0, got {args.download_workers}"
    )

    allow_patterns = ["metadata/omniworld_game_metadata.csv"]
    for uid in scene_uids:
        allow_patterns.extend(
            [
                f"videos/OmniWorld-Game/{uid}/{uid}_rgb_*.tar.gz",
                f"annotations/OmniWorld-Game/{uid}/{uid}_depth_*.tar.gz",
                f"annotations/OmniWorld-Game/{uid}/{uid}_others.tar.gz",
            ]
        )
        if int(args.include_flow) == 1:
            allow_patterns.append(
                f"annotations/OmniWorld-Game/{uid}/{uid}_flow_*.tar.gz"
            )

    print(
        f"[omniworld_game_download] repo={args.repo_id} uids={len(scene_uids)} "
        f"include_flow={bool(int(args.include_flow))} local_dir={local_dir}"
    )
    snapshot_download(
        repo_id=str(args.repo_id),
        repo_type="dataset",
        local_dir=local_dir,
        allow_patterns=allow_patterns,
        local_dir_use_symlinks=False,
        max_workers=int(args.download_workers),
    )
    print("[omniworld_game_download] done")


if __name__ == "__main__":
    parser = get_parser()
    main(parser.parse_args())
