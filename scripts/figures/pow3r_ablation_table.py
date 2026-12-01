#!/usr/bin/env python3
"""Print the Pow3R-style conditioning table."""

from __future__ import annotations

from dataclasses import dataclass
import json
from pathlib import Path

import table_utils


DATASETS = [
    (r"\dsid{ScanNet++$_4$}", "scannetpp_4"),
    (r"\dscd{ETH3D$_4$}", "eth3d_4"),
    (r"\dscd{T\&T$_4$}", "tandt_4"),
    (r"\dsod{4D-DRESS}", "4ddress"),
    (r"\dsod{MV-dVRK}", "mvdvrk"),
]

METRICS = ("1", "5", "10")
AVG_STYLE_KEY = ("avg_auc10", 0)
SCRIPT_DIR = Path(__file__).resolve().parent
REPO_ROOT = SCRIPT_DIR.parents[1]
LOCAL_SOURCE_ROOT = REPO_ROOT / "logs/jsons/h16_main_table_min"
REMOTE_EVAL_ROOT = Path("/capstor/scratch/cscs/fraji/logs/ggpt_eval_frano")


@dataclass(frozen=True)
class Row:
    label: str
    inputs: str
    values: dict[str, tuple[float | None, float | None, float | None]]
    source: str | dict[str, str]
    selected: bool = False
    shaded: bool = False


CAMERA = r"\faIcon{camera}"
POSE = r"\faIcon{location-arrow}"
DEPTH = r"\faIcon{layer-group}"
POINTMAP = r"\faIcon{project-diagram}"
DPC = rf"{DEPTH}\,{POSE}\,{CAMERA}"
PPC = rf"{POINTMAP}\,{POSE}\,{CAMERA}"


STANDARD3 = ("scannetpp_4", "eth3d_4", "tandt_4")


def by_dataset(*, standard: str, dress: str, dvrk: str) -> dict[str, str]:
    out = {dataset: standard for dataset in STANDARD3}
    out["4ddress"] = dress
    out["mvdvrk"] = dvrk
    return out


SECTIONS: list[tuple[str, list[Row]]] = [
    (
        "Pow3R-pretrained references",
        [
            Row(
                r"Pow3R~\cite{pow3r_cvpr25} (DGA)",
                DPC,
                {
                    "scannetpp_4": (20.0, 49.1, 62.2),
                    "eth3d_4": (18.7, 45.3, 58.4),
                    "tandt_4": (18.9, 43.0, 56.0),
                    "4ddress": (59.2, 84.6, 90.9),
                    "mvdvrk": (67.6, 83.4, 88.3),
                },
                by_dataset(
                    standard="h16_main_20260501 / "
                    "pow3r__ggpt_dlt_h10dga_11__cams_and_points__SC_SP"
                    "__dltreproj6__matchcycle7__matchscore7",
                    dress="h16_main_20260501 / pow3r__ggpt_dlt_pi3__cams_and_points__SC_SP",
                    dvrk="h16_main_20260501 / pow3r__ggpt_dlt_h10dga_11__cams_and_points__SC_SP",
                ),
            ),
            Row(
                r"Pow3R~\cite{pow3r_cvpr25}",
                DPC,
                {
                    "scannetpp_4": (23.4, 49.4, 61.7),
                    "eth3d_4": (25.7, 50.9, 62.3),
                    "tandt_4": (26.1, 48.1, 59.3),
                    "4ddress": (76.9, 89.2, 93.2),
                    "mvdvrk": (65.2, 83.5, 88.6),
                },
                by_dataset(
                    standard="h16_main_20260501 / "
                    "pow3r_anchored_dga__ggpt_dlt_h10dga_11__cams_and_points__SC_SP"
                    "__dltreproj6__matchcycle7__matchscore7",
                    dress="h16_main_20260501 / pow3r_anchored_dga__ggpt_dlt_pi3__cams_and_points__SC_SP",
                    dvrk="h16_main_20260501 / pow3r_anchored_dga__ggpt_dlt_h10dga_11__cams_and_points__SC_SP",
                ),
            ),
            Row(
                r"Pow3R-pretrained + SfM fine-tune",
                DPC,
                {
                    "scannetpp_4": (25.9, 56.2, 69.1),
                    "eth3d_4": (25.6, 52.0, 64.5),
                    "tandt_4": (27.0, 48.9, 59.9),
                    "4ddress": (75.3, 89.2, 93.4),
                    "mvdvrk": (69.9, 86.1, 91.0),
                },
                by_dataset(
                    standard="h17_06_pow3r_official_complete_20260521 / "
                    "h17_complete_06_pow3r_official_lr2e6__ggpt_dlt_h10dga_11"
                    "__cams_and_points__SC_SP__dltreproj6__matchcycle7__matchscore7",
                    dress="h16_main_20260501 / "
                    "h17_complete_06_pow3r_official_h15_3m_symfix_lr2e-6"
                    "__ggpt_dlt_pi3__cams_and_points__SC_SP",
                    dvrk="h16_main_20260501 / "
                    "h17_complete_06_pow3r_official_h15_3m_symfix_lr2e-6"
                    "__ggpt_dlt_h10dga_11__cams_and_points__SC_SP",
                ),
            ),
        ],
    ),
    (
        "Variants trained from the MASt3R checkpoint",
        [
            Row(
                "Pow3R (native: depthmap encoder fusion)",
                DPC,
                {
                    "scannetpp_4": (10.3, 20.9, 25.3),
                    "eth3d_4": (18.5, 34.3, 40.6),
                    "tandt_4": (24.8, 40.6, 47.9),
                    "4ddress": (72.1, 84.8, 88.3),
                    "mvdvrk": (62.8, 77.9, 83.2),
                },
                by_dataset(
                    standard="h16_main_20260501 / "
                    "h17_complete_07_pow3r_official_from_mast3r_h15_3m_lr2e-5"
                    "__ggpt_dlt_h10dga_11__cams_and_points__SC_SP"
                    "__dltreproj6__matchcycle7__matchscore7",
                    dress="h16_main_20260501 / "
                    "h17_complete_07_pow3r_official_from_mast3r_h15_3m_lr2e-5"
                    "__ggpt_dlt_pi3__cams_and_points__SC_SP",
                    dvrk="h16_main_20260501 / "
                    "h17_complete_07_pow3r_official_from_mast3r_h15_3m_lr2e-5"
                    "__ggpt_dlt_h10dga_11__cams_and_points__SC_SP",
                ),
            ),
            Row(
                "Depth encoder fusion",
                DEPTH,
                {
                    "scannetpp_4": (24.5, 54.2, 67.3),
                    "eth3d_4": (25.3, 51.1, 63.3),
                    "tandt_4": (26.4, 48.8, 60.3),
                    "4ddress": (71.0, 87.3, 92.1),
                    "mvdvrk": (62.7, 83.1, 89.1),
                },
                by_dataset(
                    standard="h16_main_20260501 / "
                    "h17_complete_04_pow3renc_h15_3m__ggpt_dlt_h10dga_11"
                    "__cams_and_points__SC_SP__dltreproj6__matchcycle7__matchscore7",
                    dress="h16_main_20260501 / "
                    "h17_complete_04_pow3renc_h15_3m__ggpt_dlt_pi3__cams_and_points__SC_SP",
                    dvrk="h16_main_20260501 / "
                    "h17_complete_04_pow3renc_h15_3m__ggpt_dlt_h10dga_11__cams_and_points__SC_SP",
                ),
            ),
            Row(
                "Depth decoder fusion",
                DEPTH,
                {
                    "scannetpp_4": (26.5, 57.0, 69.9),
                    "eth3d_4": (25.9, 52.8, 65.2),
                    "tandt_4": (26.9, 49.3, 60.9),
                    "4ddress": (61.3, 84.0, 90.3),
                    "mvdvrk": (60.1, 82.1, 88.4),
                },
                by_dataset(
                    standard="h16_main_20260501 / "
                    "h17_complete_05_pow3rdec_h15_3m__ggpt_dlt_h10dga_11"
                    "__cams_and_points__SC_SP__dltreproj6__matchcycle7__matchscore7",
                    dress="h16_main_20260501 / "
                    "h17_complete_05_pow3rdec_h15_3m__ggpt_dlt_pi3__cams_and_points__SC_SP",
                    dvrk="h16_main_20260501 / "
                    "h17_complete_05_pow3rdec_h15_3m__ggpt_dlt_h10dga_11__cams_and_points__SC_SP",
                ),
            ),
            Row(
                "Pow3R with depthmap decoder fusion",
                DPC,
                {},
                by_dataset(
                    standard="h16_main_local / "
                    "h17_complete_15_pow3r_official_depthdec_from_mast3r_h15_3m_lr2e-5"
                    "__ggpt_dlt_h10dga_11__cams_and_points__SC_SP"
                    "__dltreproj6__matchcycle7__matchscore7",
                    dress="h16_main_local / "
                    "h17_complete_15_pow3r_official_depthdec_from_mast3r_h15_3m_lr2e-5"
                    "__ggpt_dlt_pi3__cams_and_points__SC_SP",
                    dvrk="h16_main_local / "
                    "h17_complete_15_pow3r_official_depthdec_from_mast3r_h15_3m_lr2e-5"
                    "__ggpt_dlt_h10dga_11__cams_and_points__SC_SP",
                ),
            ),
            Row(
                "Pointmap encoder fusion",
                POINTMAP,
                {
                    "scannetpp_4": (25.5, 55.0, 68.9),
                    "eth3d_4": (23.9, 50.8, 63.1),
                    "tandt_4": (25.3, 48.1, 59.4),
                    "4ddress": (69.1, 86.4, 91.6),
                    "mvdvrk": (65.4, 83.9, 89.5),
                },
                by_dataset(
                    standard="h16_main_20260501 / "
                    "h17_complete_08_pointmapenc_h15_3m__ggpt_dlt_h10dga_11"
                    "__cams_and_points__SC_SP__dltreproj6__matchcycle7__matchscore7",
                    dress="h16_main_20260501 / "
                    "h17_complete_08_pointmapenc_h15_3m__ggpt_dlt_pi3__cams_and_points__SC_SP",
                    dvrk="h16_main_20260501 / "
                    "h17_complete_08_pointmapenc_h15_3m__ggpt_dlt_h10dga_11__cams_and_points__SC_SP",
                ),
            ),
            Row(
                "Pointmap decoder fusion",
                POINTMAP,
                {
                    "scannetpp_4": (27.5, 59.0, 72.0),
                    "eth3d_4": (25.6, 54.3, 66.8),
                    "tandt_4": (26.6, 49.0, 60.6),
                    "4ddress": (72.2, 87.9, 92.5),
                    "mvdvrk": (64.9, 84.2, 89.9),
                },
                by_dataset(
                    standard="h16_main_20260501 / "
                    "h17_complete_09_pointmapdec_h15_3m__ggpt_dlt_h10dga_11"
                    "__cams_and_points__SC_SP__dltreproj6__matchcycle7__matchscore7",
                    dress="h16_main_20260501 / "
                    "h17_complete_09_pointmapdec_h15_3m__ggpt_dlt_pi3__cams_and_points__SC_SP",
                    dvrk="h16_main_20260501 / "
                    "h17_complete_09_pointmapdec_h15_3m__ggpt_dlt_h10dga_11__cams_and_points__SC_SP",
                ),
            ),
            Row(
                "Pow3R with pointmap decoder fusion",
                PPC,
                {},
                by_dataset(
                    standard="h16_main_local / "
                    "h17_complete_16_pow3r_official_pointmapdec_from_mast3r_h15_3m_lr2e-5"
                    "__ggpt_dlt_h10dga_11__cams_and_points__SC_SP"
                    "__dltreproj6__matchcycle7__matchscore7",
                    dress="h16_main_local / "
                    "h17_complete_16_pow3r_official_pointmapdec_from_mast3r_h15_3m_lr2e-5"
                    "__ggpt_dlt_pi3__cams_and_points__SC_SP",
                    dvrk="h16_main_local / "
                    "h17_complete_16_pow3r_official_pointmapdec_from_mast3r_h15_3m_lr2e-5"
                    "__ggpt_dlt_h10dga_11__cams_and_points__SC_SP",
                ),
            ),
        ],
    ),
    (
        "Final checkpoint trained with the staged Scaffold3D curriculum",
        [
            Row(
                "Scaffold3D: pointmap decoder fusion",
                POINTMAP,
                {
                    "scannetpp_4": (25.7, 56.5, 69.6),
                    "eth3d_4": (25.6, 53.6, 66.4),
                    "tandt_4": (26.4, 49.2, 60.9),
                    "4ddress": (74.4, 88.6, 92.9),
                    "mvdvrk": (68.4, 85.4, 90.4),
                },
                by_dataset(
                    standard="h16_main_20260501 / "
                    "ours_h10dga_11__ggpt_dlt_h10dga_11__SC_SP"
                    "__dltreproj6__matchcycle7__matchscore7",
                    dress="h16_main_20260501 / ours_h10dga_11__ggpt_dlt_pi3__SC_SP",
                    dvrk="h16_main_20260501 / ours_h10dga_11__ggpt_dlt_h10dga_11__SC_SP",
                ),
                selected=True,
            ),
        ],
    ),
]


def _source_path(source: str, dataset: str) -> Path | None:
    if "/" not in source:
        return None
    root, method = [part.strip() for part in source.split("/", 1)]
    root_paths = [REMOTE_EVAL_ROOT / root]
    root_paths.extend(Path(path) for path in table_utils.SOURCE_ROOTS)
    seen_roots: set[Path] = set()
    candidates: list[Path] = []
    for root_path in root_paths:
        if root_path in seen_roots:
            continue
        seen_roots.add(root_path)
        base = LOCAL_SOURCE_ROOT / root_path.as_posix().lstrip("/")
        candidates.extend(
            [
                base / f"ggpt_{dataset}" / f"{method}_{dataset}.json",
                base / f"{method}_{dataset}.json",
            ]
        )
    for path in candidates:
        if path.exists():
            return path
    return None


_VALUE_CACHE: dict[tuple[str, str], tuple[float | None, float | None, float | None]] = {}


def _values_for(row: Row, dataset: str) -> tuple[float | None, float | None, float | None]:
    source = source_for(row, dataset)
    key = (source, dataset)
    if key in _VALUE_CACHE:
        return _VALUE_CACHE[key]
    path = _source_path(source, dataset)
    if path is None:
        values = (None, None, None)
        _VALUE_CACHE[key] = values
        return values
    try:
        with path.open("r", encoding="utf-8") as f:
            data = json.load(f)
    except Exception:
        values = (None, None, None)
        _VALUE_CACHE[key] = values
        return values
    unit = str(data.get("unit") or "cm")
    average = data.get("average")
    if not isinstance(average, dict):
        values = (None, None, None)
        _VALUE_CACHE[key] = values
        return values
    parsed = []
    for metric in METRICS:
        value = average.get(f"points/auc@{int(metric):02d}{unit}(%)")
        parsed.append(float(value) if isinstance(value, (int, float)) else None)
    values = tuple(parsed)
    _VALUE_CACHE[key] = values
    return values


def avg_auc10(row: Row) -> float | None:
    values = [_values_for(row, dataset)[2] for _, dataset in DATASETS]
    if any(value is None for value in values):
        return None
    return sum(values) / len(values) if values else None


def _rank_styles(rows: list[Row]) -> dict[tuple[str, int], tuple[float | None, float | None]]:
    styles: dict[tuple[str, int], tuple[float | None, float | None]] = {}
    rank_rows = [row for row in rows if not row.shaded]
    avg_unique = sorted(
        {round(value, 1) for row in rank_rows for value in [avg_auc10(row)] if value is not None},
        reverse=True,
    )
    styles[AVG_STYLE_KEY] = (
        avg_unique[0] if avg_unique else None,
        avg_unique[1] if len(avg_unique) > 1 else None,
    )
    for _, dataset in DATASETS:
        for metric_idx in range(len(METRICS)):
            unique = sorted(
                {
                    round(value, 1)
                    for row in rank_rows
                    for value in [_values_for(row, dataset)[metric_idx]]
                    if value is not None
                },
                reverse=True,
            )
            styles[(dataset, metric_idx)] = (
                unique[0] if unique else None,
                unique[1] if len(unique) > 1 else None,
            )
    return styles


def cells(
    values: tuple[float | None, float | None, float | None],
    *,
    dataset: str,
    styles: dict[tuple[str, int], tuple[float | None, float | None]],
    apply_styles: bool = True,
) -> list[str]:
    rendered: list[str] = []
    for metric_idx, value in enumerate(values):
        if value is None:
            rendered.append(r"\na{}")
            continue
        text = f"{value:.1f}"
        if not apply_styles:
            rendered.append(text)
            continue
        best, second = styles[(dataset, metric_idx)]
        rounded = round(value, 1)
        if best is not None and rounded == best:
            rendered.append(rf"\B{{{text}}}")
        elif second is not None and rounded == second:
            rendered.append(rf"\U{{{text}}}")
        else:
            rendered.append(text)
    return rendered


def cell(
    value: float | None,
    *,
    style_key: tuple[str, int],
    styles: dict[tuple[str, int], tuple[float | None, float | None]],
    apply_styles: bool = True,
) -> str:
    if value is None:
        return r"\na{}"
    text = f"{value:.1f}"
    if not apply_styles:
        return text
    best, second = styles[style_key]
    rounded = round(value, 1)
    if best is not None and rounded == best:
        return rf"\B{{{text}}}"
    if second is not None and rounded == second:
        return rf"\U{{{text}}}"
    return text


def gray(text: str) -> str:
    return rf"\textcolor{{black!55}}{{{text}}}"


def source_for(row: Row, dataset: str) -> str:
    if isinstance(row.source, dict):
        return row.source[dataset]
    return row.source


def main() -> None:
    total_cols = 3 + 4 * len(DATASETS)
    dataset_header = " ".join(rf"& & \multicolumn{{3}}{{c}}{{{label}}}" for label, _ in DATASETS)
    cmid_rules = " ".join(
        [r"\cmidrule(lr){3-3}"]
        + [rf"\cmidrule(lr){{{start}-{start + 2}}}" for start in range(5, 5 + 4 * len(DATASETS), 4)]
    )
    metric_header = " ".join([r"& & \multicolumn{3}{c}{\textbf{AUC@1/5/10}}"] * len(DATASETS))
    rows = [row for _, section_rows in SECTIONS for row in section_rows]
    styles = _rank_styles(rows)

    lines = [
        r"\begin{table*}[!h]",
        r"\setlength{\tabcolsep}{1.8pt}",
        r"\centering",
        r"\caption{\textbf{Pow3R-style conditioning.} We compare scaffold-conditioning interfaces under the same SfM inputs and evaluation protocol. The first numeric column reports mean AUC@10 over the five dataset blocks. Each dataset block reports AUC at 1, 5, and 10 in the dataset unit: centimeters except MV-dVRK, which uses millimeters. Conditioning input icons denote \faIcon{layer-group}: scaffold as patchified depth map, \faIcon{project-diagram}: scaffold as 3D point tokens or patchified pointmaps, \faIcon{location-arrow}: scaffold cameras or relative pose, and \faIcon{camera}: scaffold intrinsics/rays. Cyan marks our final Scaffold3D checkpoint trained with the staged curriculum. Best and second-best results are \B{bold} and \U{underlined}. The pretrained Pow3R using our SfM-anchored alignment improves over plain DGA by 3.9 AUC@10 on ETH3D and 3.3 on Tanks\&Temples. Variants trained from the same MASt3R checkpoint suggest three takeaways: (1) in the simplified depth/pointmap-only interface, decoder fusion improves over encoder fusion by 0.5 AUC@10 for \faIcon{layer-group} inputs and 1.7 for \faIcon{project-diagram} inputs on average, (2) \faIcon{project-diagram} pointmap decoder fusion improves over \faIcon{layer-group} depth decoder fusion by 0.9 mean AUC@10, and (3) different conditioning mechanisms perform comparably well (either Pow3R-style or pointmap decoder fusion), so Scaffold3D should be interpreted as \textbf{one effective instantiation of SfM-conditioned training and alignment}. As usual for deep-learning ablations, these conclusions are tied to the dataset mixture, training length, hyperparameters, and SfM construction used here. With different training scales, tuning budgets, or scaffold construction details, the ordering of conditioning interfaces could change.}",
        r"\vspace{0.35em}",
        r"\resizebox{\linewidth}{!}{%",
        r"\begin{tabular}{llc" + " crrr" * len(DATASETS) + r"}",
        r"\toprule",
        rf"\multirow[b]{{2}}{{*}}{{Variant}} & \multirow[b]{{2}}{{*}}{{Input}} & \textbf{{Overall}} {dataset_header} \\",
        cmid_rules,
        r"& & \textbf{AUC@10} " + metric_header + r" \\",
        r"\midrule",
    ]
    for section_idx, (section, section_rows) in enumerate(SECTIONS):
        if section_idx:
            lines.append(r"\midrule")
        lines.append(rf"\multicolumn{{{total_cols}}}{{l}}{{\emph{{{section}}}}} \\")
        lines.append(r"\midrule")
        for row in sorted(section_rows, key=lambda item: avg_auc10(item) or float("inf")):
            sources = {source_for(row, dataset) for _, dataset in DATASETS}
            source_summary = next(iter(sources)) if len(sources) == 1 else "dataset-specific; see results/table_method_pairs.csv"
            lines.append(f"% source: {source_summary}")
            values: list[str] = [
                cell(avg_auc10(row), style_key=AVG_STYLE_KEY, styles=styles, apply_styles=not row.shaded)
            ]
            for _, dataset in DATASETS:
                values.append("")
                values.extend(cells(_values_for(row, dataset), dataset=dataset, styles=styles, apply_styles=not row.shaded))
            label = row.label
            inputs = row.inputs
            if row.shaded:
                label = gray(label)
                inputs = gray(inputs)
                values = [gray(value) if value else value for value in values]
            if row.selected:
                row_prefix = r"\rowcolor{cyan!16} "
            else:
                row_prefix = ""
            lines.append(f"{row_prefix}{label} & {inputs} & " + " & ".join(values) + r" \\")
    lines.extend(
        [
            r"\bottomrule",
            r"\end{tabular}",
            r"}",
            r"\label{tab:pow3r_conditioning}",
            r"\end{table*}",
        ]
    )
    print("\n".join(lines))


if __name__ == "__main__":
    main()
