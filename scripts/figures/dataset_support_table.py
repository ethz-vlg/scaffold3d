#!/usr/bin/env python3
"""Generate dataset overlap and SfM-support statistics for Scaffold tables."""

from __future__ import annotations

import argparse
from pathlib import Path
import sys

from table_utils import (
    EvalRecord,
    SOURCE_ROOTS,
    SUPPLEMENTAL_DATASET_LABELS,
    SUPPLEMENTAL_DATASETS,
    SUPPLEMENTAL_SCAFFOLD_BY_DATASET,
    SUPPORT_DATASETS,
    SUPPORT_RATIO_SOURCE_BY_DATASET,
    SUPPORT_SCAFFOLD_BY_DATASET,
    DATASET_SUPPORT_STATS,
    iter_jsons,
    method_from_json,
    read_eval_json,
    scalar,
    source_root_arg_parser,
)


DATASET_LABELS = {
    "scannetpp_4": r"\datasetboxplain{colorid}{ScanNet++$_4$}",
    "scannetpp_8": r"\datasetboxplain{colorid}{ScanNet++$_8$}",
    "scannetpp_16": r"\datasetboxplain{colorid}{ScanNet++$_{16}$}",
    "eth3d_4": r"\datasetboxplain{colorcd}{ETH3D$_4$}",
    "eth3d_8": r"\datasetboxplain{colorcd}{ETH3D$_8$}",
    "eth3d_16": r"\datasetboxplain{colorcd}{ETH3D$_{16}$}",
    "tandt_4": r"\datasetboxplain{colorcd}{Tanks\&Temples$_4$}",
    "tandt_8": r"\datasetboxplain{colorcd}{Tanks\&Temples$_8$}",
    "tandt_16": r"\datasetboxplain{colorcd}{Tanks\&Temples$_{16}$}",
    "4ddress": r"\datasetboxplain{colorod}{4D-DRESS}",
    "mvdvrk": r"\datasetboxplain{colorod}{MV-dVRK}",
    "dexycb_lt2m_4a": r"\datasetboxplain{colorod}{DexYCB-4A}",
    "dexycb_lt2m_4b": r"\datasetboxplain{colorod}{DexYCB-4B}",
    "dexycb_lt2m_4c": r"\datasetboxplain{colorod}{DexYCB-4C}",
    "dexycb_lt2m_8": r"\datasetboxplain{colorod}{DexYCB-8}",
    "egobody_exo": r"\datasetboxplain{colorod}{EgoBody-Exo}",
}


METRICS = ("gt", "one", "two_plus", "two", "three", "four", "four_plus", "sfm", "no_sfm")

ALL_SUPPORT_DATASETS = SUPPORT_DATASETS + SUPPLEMENTAL_DATASETS

TOTAL_VIEWS = {
    "scannetpp_4": "4",
    "scannetpp_8": "8",
    "scannetpp_16": "16",
    "eth3d_4": "4",
    "eth3d_8": "8",
    "eth3d_16": "16",
    "tandt_4": "4",
    "tandt_8": "8",
    "tandt_16": "16",
    "4ddress": "4--12",
    "mvdvrk": "4--12",
    "dexycb_lt2m_4a": "4",
    "dexycb_lt2m_4b": "4",
    "dexycb_lt2m_4c": "4",
    "dexycb_lt2m_8": "8",
    "egobody_exo": "3/5",
}

FALLBACK_SFM_SUPPORT_RATIO = {
    "scannetpp_4": 30.8,
    "scannetpp_8": 78.8,
    "scannetpp_16": 90.1,
    "eth3d_4": 52.0,
    "eth3d_8": 83.3,
    "eth3d_16": 92.4,
    "tandt_4": 71.0,
    "tandt_8": 93.5,
    "tandt_16": 95.7,
    "4ddress": 92.6,
    "mvdvrk": 88.7,
    "dexycb_lt2m_4a": 5.6,
    "dexycb_lt2m_4b": 5.5,
    "dexycb_lt2m_4c": 13.4,
    "dexycb_lt2m_8": 7.7,
    "egobody_exo": 31.0,
}

SUPPORT_RATIO_SOURCE = {
    **SUPPORT_RATIO_SOURCE_BY_DATASET,
    **{
        ds: dlt.replace("ggpt_dlt_", "ours_h10dga_11__ggpt_dlt_", 1)
        for ds, dlt in SUPPLEMENTAL_SCAFFOLD_BY_DATASET.items()
    },
}

SUPPORT_SCAFFOLD = {
    **SUPPORT_SCAFFOLD_BY_DATASET,
    **SUPPLEMENTAL_SCAFFOLD_BY_DATASET,
}


def _fmt(
    value: float | None,
    ranks: tuple[float | None, float | None] | None = None,
    *,
    red: bool = False,
) -> str:
    if value is None:
        return "--"
    text = f"{value:.1f}"
    if ranks is None:
        return text
    high, second_high = ranks
    rounded = round(value, 1)
    if high is not None and rounded == high:
        marked = rf"\B{{{text}}}"
        return rf"\textcolor{{red}}{{{marked}}}" if red else marked
    if second_high is not None and rounded == second_high:
        marked = rf"\U{{{text}}}"
        return rf"\textcolor{{red}}{{{marked}}}" if red else marked
    return text


def _tight_text(value: str) -> str:
    return rf"\mbox{{{value}}}"


def _sfm_support(records: dict[tuple[str, str], EvalRecord], dataset: str) -> tuple[float | None, float | None]:
    method = SUPPORT_RATIO_SOURCE.get(dataset) or SUPPORT_SCAFFOLD.get(dataset)
    if method is None:
        return None, None
    sfm = scalar(records.get((method, dataset)), "overlap@dlt/ratio(%)")
    if sfm is None:
        sfm = FALLBACK_SFM_SUPPORT_RATIO.get(dataset)
    if sfm is None:
        return None, None
    return sfm, max(0.0, 100.0 - sfm)


def _table_values(records: dict[tuple[str, str], EvalRecord]) -> dict[str, dict[str, float | None]]:
    values: dict[str, dict[str, float | None]] = {}
    for dataset in ALL_SUPPORT_DATASETS:
        stats = DATASET_SUPPORT_STATS[dataset]
        sfm, no_sfm = _sfm_support(records, dataset)
        values[dataset] = {
            "gt": stats["gt"],
            "one": stats["one"],
            "two_plus": stats["two_plus"],
            "two": stats["two"],
            "three": stats["three"],
            "four": stats["four"],
            "four_plus": stats["four_plus"],
            "sfm": sfm,
            "no_sfm": no_sfm,
        }
    return values


def _rank_styles(values: dict[str, dict[str, float | None]]) -> dict[str, tuple[float | None, float | None]]:
    ranks: dict[str, tuple[float | None, float | None]] = {}
    for metric in ("one", "two_plus", "sfm", "no_sfm"):
        unique = sorted({round(v[metric], 1) for v in values.values() if v[metric] is not None})
        if not unique:
            ranks[metric] = (None, None)
            continue
        high = unique[-1]
        second_high = unique[-2] if len(unique) > 1 else None
        ranks[metric] = (high, second_high)
    return ranks


def _load_ratio_records(source_roots: list[Path]) -> dict[tuple[str, str], EvalRecord]:
    methods = set(SUPPORT_SCAFFOLD.values()) | set(SUPPORT_RATIO_SOURCE.values())
    records: dict[tuple[str, str], EvalRecord] = {}
    priority: dict[tuple[str, str], tuple[int, int]] = {}
    for root_idx, root in enumerate(source_roots):
        if not root.exists():
            print(f"[warn] missing source root: {root}", file=sys.stderr)
            continue
        paths = list(iter_jsons(root))
        paths.extend(sorted(root.glob("*/archive_table_priority_20260506/*.json")))
        for path in paths:
            data = read_eval_json(path)
            if data is None:
                continue
            dataset = str(data["dataset"])
            if dataset not in ALL_SUPPORT_DATASETS:
                continue
            method = method_from_json(path, data)
            if method not in methods:
                continue
            average = dict(data["average"])
            if "overlap@dlt/ratio(%)" not in average:
                continue
            per_scene = data.get("per_scene")
            scene_count = len(per_scene) if isinstance(per_scene, dict) else 0
            key = (method, dataset)
            new_priority = (scene_count, root_idx)
            if key not in priority or new_priority >= priority[key]:
                records[key] = EvalRecord(average=average, scene_count=scene_count, unit=str(data.get("unit") or "cm"), json_path=path)
                priority[key] = new_priority
    return records


def _caption() -> str:
    return (
        r"\caption{\textbf{Dataset support statistics.} "
        r"Views denotes the number of input views. GT is the fraction of pixels covered by the evaluation ground truth. "
        r"The view-count columns split GT-covered pixels by the estimated number of views they are visible in. "
        r"S and NS denote pixels with and without SfM-scaffold support, respectively. "
        r"4D-DRESS and MV-dVRK have few monocular pixels and high SfM-scaffold coverage, so they leave less room for gains from geometry propagation beyond SfM support. "
        r"DexYCB-4A/B/C use camera subsets 1--4, 3--6, and 5--8, respectively; DexYCB-8 uses all eight views. "
        r"DexYCB and EgoBody have much lower scaffold support due to difficult matching and triangulation. "
        r"\textcolor{black}{\textbf{Black}} marks the easiest extremes in overlap and SfM-scaffold coverage, whereas "
        r"\textcolor{red}{\textbf{red}} marks the most difficult extremes.}"
    )


def _latex_table(records: dict[tuple[str, str], EvalRecord]) -> str:
    values = _table_values(records)
    ranks = _rank_styles(values)
    lines = [
        r"\begin{table*}[!tbp]",
        r"\setlength{\tabcolsep}{2.1pt}",
        r"\centering",
        _caption(),
        r"\vspace{0.35em}",
        r"\begin{tabular}{lcc cccccc cc}",
        r"\toprule",
        r"\multirow[b]{2}{*}{Dataset} & \multirow[b]{2}{*}{Views} & \multirow[b]{2}{*}{GT} & \multicolumn{6}{c}{Visible in} & \multicolumn{2}{c}{Coverage} \\",
        r"\cmidrule(lr){4-9} \cmidrule(lr){10-11}",
        rf" & & & 1 & {_tight_text('>1')} & 2 & 3 & 4 & {_tight_text(r'$\ge\!4$')} & S & NS \\",
        r"\midrule",
    ]
    for dataset in ALL_SUPPORT_DATASETS:
        if dataset in {"eth3d_4", "tandt_4", "4ddress", "dexycb_lt2m_4a"}:
            lines.append(r"\midrule")
        row = values[dataset]
        lines.append(
            f"{DATASET_LABELS[dataset]} & "
            f"{TOTAL_VIEWS[dataset]} & {_fmt(row['gt'])} & {_fmt(row['one'], ranks['one'], red=True)} & {_fmt(row['two_plus'], ranks['two_plus'])} & "
            f"{_fmt(row['two'])} & {_fmt(row['three'])} & "
            f"{_fmt(row['four'])} & {_fmt(row['four_plus'])} & "
            f"{_fmt(row['sfm'], ranks['sfm'])} & {_fmt(row['no_sfm'], ranks['no_sfm'], red=True)} " + r"\\"
        )
    lines.extend([
        r"\bottomrule",
        r"\end{tabular}",
        r"\label{tab:dataset_support_stats}",
        r"\end{table*}",
    ])
    return "\n".join(lines)


def _print_audit(records: dict[tuple[str, str], EvalRecord]) -> None:
    for dataset in ALL_SUPPORT_DATASETS:
        method = SUPPORT_RATIO_SOURCE.get(dataset) or SUPPORT_SCAFFOLD.get(dataset, "")
        record = records.get((method, dataset))
        source = "MISSING" if record is None or record.json_path is None else str(record.json_path)
        print(f"{dataset:14s} {method:90s} {source}", file=sys.stderr)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    source_root_arg_parser(parser)
    parser.add_argument("--audit", action="store_true", help="Print dataset -> scaffold JSON source mapping to stderr.")
    args = parser.parse_args()

    source_roots = [Path(p) for p in (args.source_root or SOURCE_ROOTS)]
    records = _load_ratio_records(source_roots)
    if args.audit:
        _print_audit(records)
    sys.stdout.write(_latex_table(records) + "\n")


if __name__ == "__main__":
    main()
