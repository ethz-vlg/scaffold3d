from __future__ import annotations

from dataclasses import dataclass
import json
from pathlib import Path
import re
import sys
from typing import Any, Callable

SOURCE_ROOTS = [
    "/capstor/scratch/cscs/fraji/logs/ggpt_eval_frano/pi3xft_main5_20260713",
    "/capstor/scratch/cscs/fraji/logs/ggpt_eval_frano/h16_main_20260501",
    "/capstor/scratch/cscs/fraji/logs/ggpt_eval_frano/h16_h10dga06_currentsetup_compare_20260501",
    "/capstor/scratch/cscs/fraji/logs/ggpt_eval_frano/h16_h10dga06_currentsetup_compare_rest_20260501",
    "/capstor/scratch/cscs/fraji/logs/ggpt_eval_frano/h16_h05dga09_main5_20260502",
    "/capstor/scratch/cscs/fraji/logs/ggpt_eval_frano/h16_threshold_all_566_20260501",
    "/capstor/scratch/cscs/fraji/logs/ggpt_eval_frano/h16_threshold_all_677_20260501",
    "/capstor/scratch/cscs/fraji/logs/ggpt_eval_frano/h16_threshold_all_788_20260501",
    "/capstor/scratch/cscs/fraji/logs/ggpt_eval_frano/h16_tandt_anchor_full_20260502",
    "/capstor/scratch/cscs/fraji/logs/ggpt_eval_frano/h16_freecam_anchor10_main2_20260502",
    "/capstor/scratch/cscs/fraji/logs/ggpt_eval_frano/h16_pi3x_main3_20260502",
]

SKIP_PATH_PART_PREFIXES = ("invalidated", "archive", "backup", "trash")

DATASETS = ["scannetpp_4", "eth3d_4", "tandt_4", "4ddress", "mvdvrk"]

DATASET_LABELS = {
    "scannetpp_4": r"\dsid{ScanNet++$_4$}",
    "eth3d_4": r"\dscd{ETH3D$_4$}",
    "tandt_4": r"\dscd{Tanks\&Temples$_4$}",
    "4ddress": r"\dsod{4D-DRESS}",
    "mvdvrk": r"\dsod{MV-dVRK}",
}

SUPPORT_DATASETS = [
    "scannetpp_4",
    "scannetpp_8",
    "scannetpp_16",
    "eth3d_4",
    "eth3d_8",
    "eth3d_16",
    "tandt_4",
    "tandt_8",
    "tandt_16",
    "4ddress",
    "mvdvrk",
]

VIEW_COUNT_DATASETS = [
    "scannetpp_4",
    "scannetpp_8",
    "scannetpp_16",
    "eth3d_4",
    "eth3d_8",
    "eth3d_16",
    "tandt_4",
    "tandt_8",
    "tandt_16",
]

SUPPLEMENTAL_DATASETS = [
    "dexycb_lt2m_4a",
    "dexycb_lt2m_4b",
    "dexycb_lt2m_4c",
    "dexycb_lt2m_8",
    "egobody_exo",
]

VIEW_COUNT_DATASET_LABELS = {
    "scannetpp_4": "4",
    "scannetpp_8": "8",
    "scannetpp_16": "16",
    "eth3d_4": "4",
    "eth3d_8": "8",
    "eth3d_16": "16",
    "tandt_4": "4",
    "tandt_8": "8",
    "tandt_16": "16",
}

VIEW_COUNT_GROUPS = [
    (r"\dsid{ScanNet++}", ["scannetpp_4", "scannetpp_8", "scannetpp_16"]),
    (r"\dscd{ETH3D}", ["eth3d_4", "eth3d_8", "eth3d_16"]),
    (r"\dscd{Tanks\&Temples}", ["tandt_4", "tandt_8", "tandt_16"]),
]

SUPPLEMENTAL_DATASET_LABELS = {
    "dexycb_lt2m_4a": r"\dsod{DexYCB-4A}",
    "dexycb_lt2m_4b": r"\dsod{DexYCB-4B}",
    "dexycb_lt2m_4c": r"\dsod{DexYCB-4C}",
    "dexycb_lt2m_8": r"\dsod{DexYCB-8}",
    "egobody_exo": r"\dsod{EgoBody-Exo}",
}

SUPPORT_DATASET_LABELS = {
    **DATASET_LABELS,
    "scannetpp_8": r"\dsid{ScanNet++$_8$}",
    "eth3d_8": r"\dscd{ETH3D$_8$}",
    "tandt_8": r"\dscd{Tanks\&Temples$_8$}",
    "scannetpp_16": r"\dsid{ScanNet++$_{16}$}",
    "eth3d_16": r"\dscd{ETH3D$_{16}$}",
    "tandt_16": r"\dscd{Tanks\&Temples$_{16}$}",
}

SCAFFOLD_DLT_BY_DATASET = {
    "scannetpp_4": "ggpt_dlt_h10dga_11__SC_SP__dltreproj6__matchcycle7__matchscore7",
    "eth3d_4": "ggpt_dlt_h10dga_11__SC_SP__dltreproj6__matchcycle7__matchscore7",
    "tandt_4": "ggpt_dlt_h10dga_11__SC_SP__dltreproj6__matchcycle7__matchscore7",
    "4ddress": "ggpt_dlt_pi3__SC_SP",
    "mvdvrk": "ggpt_dlt_h10dga_11__SC_SP",
}

PI3X_CONDITIONED_BY_DATASET = {
    ds: dlt.replace("ggpt_dlt", "pi3x__ggpt_dlt", 1).replace(
        "__SC_SP", "__cams_and_points_frozencams__SC_SP", 1
    )
    for ds, dlt in SCAFFOLD_DLT_BY_DATASET.items()
}

PI3X_PREDICTED_CAMERAS_BY_DATASET = {
    ds: method.replace("cams_and_points_frozencams", "cams_and_points", 1)
    for ds, method in PI3X_CONDITIONED_BY_DATASET.items()
}

PI3X_SUBMISSION_BY_DATASET = {
    ds: "pi3x_with_dlt_cams_and_points__SC_SP"
    for ds in DATASETS
}

PI3X_FT_CHECKPOINT = "pi3xft-I01_00_base_4d.002"
PI3X_FT_FEEDFORWARD = f"ggpt_init_pi3x__SC_SP__{PI3X_FT_CHECKPOINT}"
PI3X_FT_CONDITIONED_BY_DATASET = {
    ds: f"{method}__{PI3X_FT_CHECKPOINT}"
    for ds, method in PI3X_CONDITIONED_BY_DATASET.items()
}

SUPPORT_SCAFFOLD_BY_DATASET = {
    **SCAFFOLD_DLT_BY_DATASET,
    "scannetpp_8": "ggpt_dlt_h10dga_11__SC_SP",
    "eth3d_8": "ggpt_dlt_h10dga_11__SC_SP",
    "tandt_8": "ggpt_dlt_h10dga_11__SC_SP",
    "scannetpp_16": "ggpt_dlt_h10dga_11__SC_SP",
    "eth3d_16": "ggpt_dlt_h10dga_11__SC_SP",
    "tandt_16": "ggpt_dlt_h10dga_11__SC_SP",
}

VIEW_COUNT_SCAFFOLD_BY_DATASET = {
    "scannetpp_4": "ggpt_dlt_h10dga_11__SC_SP__dltreproj6__matchcycle7__matchscore7",
    "eth3d_4": "ggpt_dlt_h10dga_11__SC_SP__dltreproj6__matchcycle7__matchscore7",
    "tandt_4": "ggpt_dlt_h10dga_11__SC_SP__dltreproj6__matchcycle7__matchscore7",
    "scannetpp_8": "ggpt_dlt_h10dga_11__SC_SP",
    "eth3d_8": "ggpt_dlt_h10dga_11__SC_SP",
    "tandt_8": "ggpt_dlt_h10dga_11__SC_SP",
    "scannetpp_16": "ggpt_dlt_h10dga_11__SC_SP",
    "eth3d_16": "ggpt_dlt_h10dga_11__SC_SP",
    "tandt_16": "ggpt_dlt_h10dga_11__SC_SP",
}

SUPPLEMENTAL_SCAFFOLD_BY_DATASET = {
    "dexycb_lt2m_4a": "ggpt_dlt_h10dga_11__SC_SP__dltreproj6__matchcycle7__matchscore7",
    "dexycb_lt2m_4b": "ggpt_dlt_h10dga_11__SC_SP__dltreproj6__matchcycle7__matchscore7",
    "dexycb_lt2m_4c": "ggpt_dlt_h10dga_11__SC_SP__dltreproj6__matchcycle7__matchscore7",
    "dexycb_lt2m_8": "ggpt_dlt_h10dga_11__SC_SP__dltreproj6__matchcycle7__matchscore7",
    "egobody_exo": "ggpt_dlt_h10dga_11__SC_SP__dltreproj6__matchcycle7__matchscore7",
}

SUPPORT_RATIO_SOURCE_BY_DATASET = {
    "scannetpp_4": "ours_h10dga_11__ggpt_dlt_h10dga_11__SC_SP__dltreproj6__matchcycle7__matchscore7",
    "eth3d_4": "ours_h10dga_11__ggpt_dlt_h10dga_11__SC_SP__dltreproj6__matchcycle7__matchscore7",
    "tandt_4": "ours_h10dga_11__ggpt_dlt_h10dga_11__SC_SP__dltreproj6__matchcycle7__matchscore7",
    "4ddress": "ours_h10dga_11__ggpt_dlt_pi3__SC_SP",
    "mvdvrk": "ours_h10dga_11__ggpt_dlt_h10dga_11__SC_SP",
}

DATASET_VALID_RATIO = {
    "scannetpp_4": 96.6,
    "eth3d_4": 22.6,
    "tandt_4": 34.6,
    "4ddress": 17.4,
    "mvdvrk": 83.5,
}

DATASET_SUPPORT_STATS = {
    "scannetpp_4": dict(gt=96.6, one=24.0, two_plus=76.0, two=39.7, three=27.1, four=9.2, four_plus=9.2),
    "eth3d_4": dict(gt=22.6, one=26.5, two_plus=73.5, two=30.7, three=32.5, four=10.4, four_plus=10.4),
    "tandt_4": dict(gt=34.6, one=10.2, two_plus=89.8, two=22.6, three=28.0, four=39.2, four_plus=39.2),
    "4ddress": dict(gt=17.4, one=0.9, two_plus=99.1, two=4.4, three=9.9, four=16.8, four_plus=84.8),
    "mvdvrk": dict(gt=83.5, one=0.4, two_plus=99.6, two=13.2, three=17.5, four=17.5, four_plus=68.8),
    "scannetpp_8": dict(gt=96.5, one=9.1, two_plus=90.9, two=19.8, three=22.6, four=21.7, four_plus=48.5),
    "eth3d_8": dict(gt=21.5, one=12.9, two_plus=87.1, two=18.7, three=22.0, four=17.9, four_plus=46.4),
    "tandt_8": dict(gt=36.4, one=4.7, two_plus=95.3, two=7.1, three=10.6, four=12.6, four_plus=77.6),
    "scannetpp_16": dict(gt=96.3, one=2.9, two_plus=97.1, two=6.0, three=8.4, four=10.4, four_plus=82.7),
    "eth3d_16": dict(gt=21.4, one=3.9, two_plus=96.1, two=9.6, three=13.8, four=13.8, four_plus=72.7),
    "tandt_16": dict(gt=34.6, one=2.7, two_plus=97.3, two=4.6, three=5.3, four=5.3, four_plus=87.4),
    "dexycb_lt2m_4a": dict(gt=56.2, one=19.6, two_plus=80.4, two=32.4, three=32.3, four=15.7, four_plus=15.7),
    "dexycb_lt2m_4b": dict(gt=69.2, one=21.6, two_plus=78.4, two=31.9, three=38.3, four=8.2, four_plus=8.2),
    "dexycb_lt2m_4c": dict(gt=75.5, one=13.2, two_plus=86.8, two=40.2, three=31.5, four=15.1, four_plus=15.1),
    "dexycb_lt2m_8": dict(gt=66.6, one=7.2, two_plus=92.8, two=11.6, three=13.7, four=18.9, four_plus=67.5),
    "egobody_exo": dict(gt=11.7, one=11.4, two_plus=88.6, two=19.5, three=30.0, four=16.6, four_plus=39.1),
}


@dataclass(frozen=True)
class Row:
    label: str
    methods: str | dict[str, str] | None = None
    section: bool = False
    line_after: bool = False
    muted: bool = False


@dataclass(frozen=True)
class EvalRecord:
    average: dict[str, Any]
    scene_count: int = 0
    unit: str = "cm"
    json_path: Path | None = None


def method_for(row: Row, dataset: str) -> str | None:
    if row.methods is None:
        return None
    if isinstance(row.methods, str):
        return row.methods
    return row.methods.get(dataset)


def needed_methods(rows: list[Row], datasets: list[str]) -> set[str]:
    out: set[str] = set()
    for row in rows:
        for ds in datasets:
            method = method_for(row, ds)
            if method:
                out.add(method)
    return out


def skip_path(path: Path) -> bool:
    return any(part.startswith(SKIP_PATH_PART_PREFIXES) for part in path.parts)


def iter_jsons(root: Path) -> list[Path]:
    if root.is_file():
        return [root]
    files: set[Path] = set()
    for pattern in ("*.json", "*/*.json", "*/ggpt/*.json"):
        files.update(root.glob(pattern))
    if not files:
        files.update(root.rglob("ggpt/*.json"))
    return sorted(p for p in files if not skip_path(p))


def read_eval_json(path: Path) -> dict[str, Any] | None:
    try:
        with path.open("r", encoding="utf-8") as f:
            data = json.load(f)
    except Exception:
        return None
    if not isinstance(data, dict):
        return None
    if not isinstance(data.get("dataset"), str):
        return None
    if not isinstance(data.get("model"), str):
        return None
    if not isinstance(data.get("average"), dict):
        return None
    return data


def method_from_json(path: Path, data: dict[str, Any]) -> str:
    dataset = str(data["dataset"])
    model = str(data["model"])
    suffix = f"_{dataset}"
    if path.stem.endswith(suffix):
        method = path.stem[: -len(suffix)]
    else:
        method = model
    m = re.fullmatch(r"(.+)_g\d+", method)
    if m is not None and model == m.group(1):
        method = m.group(1)
    return method


def load_records(source_roots: list[Path], datasets: list[str], methods: set[str]) -> dict[tuple[str, str], EvalRecord]:
    records: dict[tuple[str, str], EvalRecord] = {}
    priority: dict[tuple[str, str], tuple[int, int]] = {}
    for root_idx, root in enumerate(source_roots):
        if not root.exists():
            print(f"[warn] missing source root: {root}", file=sys.stderr)
            continue
        for path in iter_jsons(root):
            data = read_eval_json(path)
            if data is None:
                continue
            dataset = str(data["dataset"])
            if dataset not in datasets:
                continue
            method = method_from_json(path, data)
            if method not in methods:
                continue
            per_scene = data.get("per_scene")
            scene_count = len(per_scene) if isinstance(per_scene, dict) else 0
            record = EvalRecord(
                average=dict(data["average"]),
                scene_count=scene_count,
                unit=str(data.get("unit") or "cm"),
                json_path=path,
            )
            key = (method, dataset)
            # Prefer complete evaluations first. When two roots contain the
            # same method/dataset with the same scene count, keep the earlier
            # source root because SOURCE_ROOTS is ordered from canonical main
            # reports to secondary rescue/sweep roots.
            new_priority = (scene_count, -root_idx)
            if key not in priority or new_priority >= priority[key]:
                records[key] = record
                priority[key] = new_priority
    return records


def auc(record: EvalRecord | None, threshold: int, *, prefix: str = "") -> float | None:
    if record is None:
        return None
    value = record.average.get(f"{prefix}points/auc@{threshold:02d}{record.unit}(%)")
    return float(value) if isinstance(value, (int, float)) else None


def scalar(record: EvalRecord | None, key: str) -> float | None:
    if record is None:
        return None
    value = record.average.get(key)
    return float(value) if isinstance(value, (int, float)) else None


def format_num(value: float | None) -> str:
    return "X" if value is None else f"{value:.1f}"


def rank_best_second(values: list[float | None]) -> tuple[float | None, float | None]:
    unique = sorted({round(float(v), 1) for v in values if isinstance(v, (int, float))}, reverse=True)
    return (unique[0] if unique else None, unique[1] if len(unique) > 1 else None)


def muted_text(text: str) -> str:
    return rf"\textcolor{{black!55}}{{{text}}}"


def format_ranked(
    value: float | None,
    best: float | None,
    second: float | None,
    *,
    muted: bool = False,
) -> str:
    text = format_num(value)
    if muted:
        return muted_text(text)
    if value is None:
        return text
    rounded = round(value, 1)
    if best is not None and rounded == best:
        return rf"\B{{{text}}}"
    if second is not None and rounded == second:
        return rf"\U{{{text}}}"
    return text


def source_root_arg_parser(parser) -> None:
    parser.add_argument(
        "--source-root",
        action="append",
        default=None,
        help="Raw eval JSON source root. Overrides SOURCE_ROOTS when provided.",
    )
