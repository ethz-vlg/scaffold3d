#!/usr/bin/env python3
"""Generate the SfM point-budget sensitivity table from eval JSONs."""

from __future__ import annotations

import json
from pathlib import Path
import sys
from typing import Any


REPO_ROOT = Path(__file__).resolve().parents[2]
POINT_BUDGET_ROOTS = [
    REPO_ROOT / "logs/jsons/h16_main_table_min/capstor/scratch/cscs/fraji/logs/ggpt_eval_frano/h16_point_budget_20260506",
    Path("/capstor/scratch/cscs/fraji/logs/ggpt_eval_frano/h16_point_budget_20260506"),
]

DATASETS = [
    ("scannetpp_4", r"\dsid{ScanNet++$_4$}"),
    ("eth3d_4", r"\dscd{ETH3D$_4$}"),
    ("tandt_4", r"\dscd{T\&T$_4$}"),
    ("4ddress", r"\dsod{4D-DRESS}"),
    ("mvdvrk", r"\dsod{MV-dVRK}"),
]

BUDGETS = [
    ("0", "0"),
    ("512", "512"),
    ("1024", "1024"),
    ("2048", "2048"),
    ("4096", "4096"),
    ("8192", "8192"),
    ("16384", "16384"),
    ("32768", "32768"),
    ("65536", "65536"),
    ("131072", "131072"),
    ("all", "all"),
]

# Mean number of bundle-adjusted tracks in the cached GGPT-SfM scaffold.
# The BA-track row uses these 3D points instead of DLT-densified per-pixel scaffold observations.
BA_TRACK_COUNTS_BY_DATASET = {
    "scannetpp_4": 3888.6,
    "eth3d_4": 3922.0,
    "tandt_4": 3293.9,
    "4ddress": 5665.6,
    "mvdvrk": 4808.2,
}
BA_TRACK_MACRO_AVG = sum(BA_TRACK_COUNTS_BY_DATASET.values()) / len(BA_TRACK_COUNTS_BY_DATASET)
BA_TRACK_MACRO_AVG_ROUNDED = round(BA_TRACK_MACRO_AVG)
EXTRA_ROWS = [
    ("ba", str(BA_TRACK_MACRO_AVG_ROUNDED), rf"BA tracks ({BA_TRACK_MACRO_AVG_ROUNDED} avg.)"),
]

METHOD_PREFIX_BY_DATASET = {
    "scannetpp_4": "ours_h10dga_11__ggpt_dlt_h10dga_11__SC_SP__dltreproj6__matchcycle7__matchscore7",
    "eth3d_4": "ours_h10dga_11__ggpt_dlt_h10dga_11__SC_SP__dltreproj6__matchcycle7__matchscore7",
    "tandt_4": "ours_h10dga_11__ggpt_dlt_h10dga_11__SC_SP__dltreproj6__matchcycle7__matchscore7",
    "4ddress": "ours_h10dga_11__ggpt_dlt_pi3__SC_SP",
    "mvdvrk": "ours_h10dga_11__ggpt_dlt_h10dga_11__SC_SP",
}
METRICS = (
    ("1", "points/auc@01{unit}(%)"),
    ("5", "points/auc@05{unit}(%)"),
    ("10", "points/auc@10{unit}(%)"),
    ("M", "overlap@1/points/auc@10{unit}(%)"),
)


def _root() -> Path:
    for root in POINT_BUDGET_ROOTS:
        if root.exists():
            return root
    raise FileNotFoundError("Missing h16_point_budget_20260506 JSON root. Sync it before regenerating the table.")


def _read_json(path: Path) -> dict[str, Any]:
    with path.open("r", encoding="utf-8") as f:
        data = json.load(f)
    if not isinstance(data, dict) or not isinstance(data.get("average"), dict):
        raise ValueError(f"Invalid eval JSON: {path}")
    return data


def _value(data: dict[str, Any], key: str) -> float:
    value = data["average"].get(key)
    if not isinstance(value, (int, float)):
        raise KeyError(f"Missing metric {key!r} in {data.get('model')} / {data.get('dataset')}")
    return float(value)


def _metric_values(root: Path) -> dict[tuple[str, str, str], float]:
    values: dict[tuple[str, str, str], float] = {}
    missing: list[str] = []
    for dataset, _label in DATASETS:
        method_prefix = METHOD_PREFIX_BY_DATASET[dataset]
        for budget, _budget_label in BUDGETS:
            method = f"{method_prefix}__{budget}_points"
            path = root / f"ggpt_{dataset}" / f"{method}_{dataset}.json"
            if not path.exists():
                missing.append(str(path))
                continue
            data = _read_json(path)
            unit = str(data.get("unit") or "cm")
            for metric, key_template in METRICS:
                values[(dataset, budget, metric)] = _value(data, key_template.format(unit=unit))
        for row_key, _row_label, _audit_label in EXTRA_ROWS:
            if row_key != "ba":
                raise ValueError(f"Unsupported extra point-budget row {row_key!r}")
            method = f"{method_prefix}__ba_points"
            path = root / f"ggpt_{dataset}" / f"{method}_{dataset}.json"
            if not path.exists():
                missing.append(str(path))
                continue
            data = _read_json(path)
            unit = str(data.get("unit") or "cm")
            for metric, key_template in METRICS:
                values[(dataset, row_key, metric)] = _value(data, key_template.format(unit=unit))
    if missing:
        raise FileNotFoundError("Missing point-budget JSONs:\n" + "\n".join(missing))
    return values


def _rank_styles(values: dict[tuple[str, str, str], float]) -> dict[tuple[str, str], tuple[float, float | None]]:
    styles: dict[tuple[str, str], tuple[float, float | None]] = {}
    for dataset, _label in DATASETS:
        for metric, _key_template in METRICS:
            ranked = sorted({round(values[(dataset, budget, metric)], 1) for budget, _ in BUDGETS}, reverse=True)
            styles[(dataset, metric)] = (ranked[0], ranked[1] if len(ranked) > 1 else None)
    return styles


def _fmt(value: float, best: float, second: float | None) -> str:
    text = f"{value:.1f}"
    rounded = round(value, 1)
    if rounded == best:
        return rf"\B{{{text}}}"
    if second is not None and rounded == second:
        return rf"\U{{{text}}}"
    return text


def _latex_table(values: dict[tuple[str, str, str], float]) -> str:
    styles = _rank_styles(values)
    col_spec = "r" + " crrrr" * len(DATASETS)
    total_cols = 1 + (1 + len(METRICS)) * len(DATASETS)
    dataset_header = " ".join(
        rf"& & \multicolumn{{{len(METRICS)}}}{{c}}{{{label}}}" for _dataset, label in DATASETS
    )
    cmid_rules = " ".join(
        rf"\cmidrule(lr){{{start}-{start + len(METRICS) - 1}}}"
        for start in range(3, 3 + (len(METRICS) + 1) * len(DATASETS), len(METRICS) + 1)
    )
    metric_header = " ".join(
        rf"& & \multicolumn{{{len(METRICS)}}}{{c}}{{\textbf{{AUC@1/5/10/M}}}}" for _dataset, _label in DATASETS
    )
    lines = [
        r"\begin{table*}[t]",
        r"\setlength{\tabcolsep}{2.1pt}",
        r"\centering",
        rf"\caption{{\textbf{{SfM point-budget sensitivity.}} We subsample the SfM scaffold before conditioning Scaffold3D. Each dataset block reports AUC@1, AUC@5, AUC@10, and AUC@M. M denotes AUC@10 on monocular pixels. Performance saturates after a moderate point budget in this subsampling experiment, suggesting diminishing returns from using every available scaffold observation. The separate BA-tracks row ({BA_TRACK_MACRO_AVG_ROUNDED} tracks on average) uses only bundle-adjusted tracks and omits the DLT-triangulated scaffold observations.}}",
        r"\vspace{0.35em}",
        r"\resizebox{\linewidth}{!}{%",
        rf"\begin{{tabular}}{{{col_spec}}}",
        r"\toprule",
        rf"\multirow[b]{{2}}{{*}}{{\#Points}} {dataset_header} \\",
        cmid_rules,
        metric_header + r" \\",
        r"\midrule",
        rf"\multicolumn{{{total_cols}}}{{l}}{{\emph{{Subsampled SfM scaffold observations}}}} \\",
        r"\midrule",
    ]
    for budget, budget_label in BUDGETS:
        rendered: list[str] = [budget_label]
        if budget == "all":
            rendered[0] = r"\rowcolor{cyan!16} " + rendered[0]
        for dataset, _label in DATASETS:
            rendered.append("")
            for metric, _key_template in METRICS:
                best, second = styles[(dataset, metric)]
                rendered.append(_fmt(values[(dataset, budget, metric)], best, second))
        lines.append(" & ".join(rendered) + r" \\")
    if EXTRA_ROWS:
        lines.append(r"\midrule")
        lines.append(rf"\multicolumn{{{total_cols}}}{{l}}{{\emph{{BA tracks only, no DLT triangulation}}}} \\")
        lines.append(r"\midrule")
    for row_key, row_label, _audit_label in EXTRA_ROWS:
        rendered = [row_label]
        for dataset, _label in DATASETS:
            rendered.append("")
            for metric, _key_template in METRICS:
                rendered.append(f"{values[(dataset, row_key, metric)]:.1f}")
        lines.append(" & ".join(rendered) + r" \\")
    lines.extend(
        [
            r"\bottomrule",
            r"\end{tabular}",
            r"}",
            r"\label{tab:point_budget_sensitivity}",
            r"\end{table*}",
        ]
    )
    return "\n".join(lines)


def main() -> None:
    try:
        root = _root()
        values = _metric_values(root)
        sys.stdout.write(_latex_table(values) + "\n")
    except Exception as exc:
        print(f"point_budget_table.py: {exc}", file=sys.stderr)
        raise


if __name__ == "__main__":
    main()
