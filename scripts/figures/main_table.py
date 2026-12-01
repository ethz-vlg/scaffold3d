#!/usr/bin/env python3
"""Generate the main Scaffold result table from raw eval JSONs.
Edit the CONFIG block below to change datasets, rows, source roots, or
dataset-specific method variants.
"""

from __future__ import annotations

import argparse
from dataclasses import dataclass
import json
from pathlib import Path
import re
import sys
from typing import Any

from table_utils import (
    DATASET_SUPPORT_STATS,
    DATASET_LABELS,
    DATASETS,
    PI3X_CONDITIONED_BY_DATASET,
    PI3X_FT_CONDITIONED_BY_DATASET,
    PI3X_FT_FEEDFORWARD,
    PI3X_PREDICTED_CAMERAS_BY_DATASET,
    PI3X_SUBMISSION_BY_DATASET,
    Row,
    SCAFFOLD_DLT_BY_DATASET,
    SKIP_PATH_PART_PREFIXES,
    SOURCE_ROOTS,
    muted_text,
)


# =============================================================================
# CONFIG: table data source and row selection.
# =============================================================================

OURS_BY_DATASET = {
    ds: dlt.replace("ggpt_dlt_", "ours_h10dga_11__ggpt_dlt_", 1)
    for ds, dlt in SCAFFOLD_DLT_BY_DATASET.items()
}

OMNIDC_BY_DATASET = {
    ds: dlt.replace("ggpt_dlt", "omnidc_pp__ggpt_dlt", 1)
    for ds, dlt in SCAFFOLD_DLT_BY_DATASET.items()
}

MARIGOLDDC_BY_DATASET = {
    ds: dlt.replace("ggpt_dlt", "marigolddc_pp__ggpt_dlt", 1)
    for ds, dlt in SCAFFOLD_DLT_BY_DATASET.items()
}

MVSANYWHERE_BY_DATASET = {
    ds: dlt.replace("ggpt_dlt", "mvsanywhere__ggpt_dlt", 1)
    for ds, dlt in SCAFFOLD_DLT_BY_DATASET.items()
}

MAPANYTHING_BY_DATASET = {
    ds: dlt.replace("ggpt_dlt", "mapanything__ggpt_dlt", 1).replace("__SC_SP", "__cams_and_points__SC_SP", 1)
    for ds, dlt in SCAFFOLD_DLT_BY_DATASET.items()
}

POW3R_BY_DATASET = {
    ds: dlt.replace("ggpt_dlt", "pow3r_anchored_dga__ggpt_dlt", 1).replace("__SC_SP", "__cams_and_points__SC_SP", 1)
    for ds, dlt in SCAFFOLD_DLT_BY_DATASET.items()
}

POW3R_UNANCHORED_BY_DATASET = {
    ds: dlt.replace("ggpt_dlt", "pow3r__ggpt_dlt", 1).replace("__SC_SP", "__cams_and_points__SC_SP", 1)
    for ds, dlt in SCAFFOLD_DLT_BY_DATASET.items()
}

ROWS = [
    Row("Feed-forward predictors", section=True),
    Row(r"DUSt3R~\cite{wang2024dust3r}", "ggpt_init_dust3r__SC_SP"),
    Row(r"MASt3R~\cite{mast3r_eccv24}", "ggpt_init_mast3r__SC_SP"),
    Row(r"MASt3R-SfM~\cite{duisterhof2025mastrsfm}", "ggpt_init_mast3rsfm__SC_SP"),
    Row(r"Pow3R~\cite{pow3r_cvpr25}", "ggpt_init_pow3r__SC_SP"),
    Row(r"MapAnything~\cite{keetha2025mapanything}", "ggpt_init_mapanything__SC_SP"),
    Row(r"VGGT~\cite{wang2025vggt}", "ggpt_init__SC_SP"),
    Row(r"VGGT-Omega~\cite{wang2025vggt}", "ggpt_init_vggtomega__SC_SP"),
    Row(r"Pi3~\cite{wang2025pi3}", "ggpt_init_pi3__SC_SP"),
    Row(r"Pi3X~\cite{wang2025pi3}", "ggpt_init_pi3x__SC_SP"),
    Row(r"Pi3X$^\dagger$~\cite{wang2025pi3}", PI3X_FT_FEEDFORWARD),
    Row(r"MASt3R$^\dagger$", "ggpt_init_h10dga_11__SC_SP"),
    Row("Monocular depth completion", section=True),
    Row(r"OMNI-DC~\cite{zuo2025omni}", OMNIDC_BY_DATASET),
    Row(r"Marigold-DC~\cite{viola2024marigolddc}", MARIGOLDDC_BY_DATASET),
    Row("Point-token propagation", section=True),
    Row(r"GGPT (VGGT)~\cite{chen2026ggpt}", "ggpt_post"),
    Row(r"GGPT (Pi3)~\cite{chen2026ggpt}", "ggpt_post_pi3__SC_SP"),
    Row(r"GGPT (Pi3X)~\cite{chen2026ggpt}", "ggpt_post_pi3x__SC_SP"),
    Row(r"GGPT (MASt3R$^\dagger$)~\cite{chen2026ggpt}", "ggpt_post_h10dga_11__SC_SP"),
    Row("Geometry-conditioned predictors", section=True),
    Row(r"MVSAnywhere~\cite{izquierdo2025mvsanywhere}\textsuperscript{\S}", MVSANYWHERE_BY_DATASET),
    Row(r"MapAnything~\cite{keetha2025mapanything}", MAPANYTHING_BY_DATASET),
    Row(r"Pi3X~\cite{wang2025pi3} (submission)", PI3X_SUBMISSION_BY_DATASET, muted=True),
    Row(r"Pi3X~\cite{wang2025pi3} (pred. cameras)", PI3X_PREDICTED_CAMERAS_BY_DATASET, muted=True),
    Row(r"Pi3X~\cite{wang2025pi3}", PI3X_CONDITIONED_BY_DATASET),
    Row(r"Pi3X$^\dagger$~\cite{wang2025pi3}", PI3X_FT_CONDITIONED_BY_DATASET),
    Row(r"Pow3R~\cite{pow3r_cvpr25} (DGA)", POW3R_UNANCHORED_BY_DATASET),
    Row(r"Pow3R~\cite{pow3r_cvpr25}", POW3R_BY_DATASET),
    Row(r"\rowcolor{cyan!16} Scaffold3D (ours)", OURS_BY_DATASET),
]


# =============================================================================
# Implementation.
# =============================================================================


@dataclass(frozen=True)
class Cell:
    auc1: float | None = None
    auc5: float | None = None
    auc10: float | None = None
    mono_auc10: float | None = None
    scene_count: int = 0
    json_path: Path | None = None


METRICS = ("auc1", "auc5", "auc10", "mono_auc10")


def _method_for(row: Row, dataset: str) -> str | None:
    if row.methods is None:
        return None
    if isinstance(row.methods, str):
        return row.methods
    return row.methods.get(dataset)


def _needed_methods() -> set[str]:
    out: set[str] = set()
    for row in ROWS:
        for ds in DATASETS:
            method = _method_for(row, ds)
            if method:
                out.add(method)
    return out


def _iter_jsons(root: Path) -> list[Path]:
    if root.is_file():
        return [root]
    files: set[Path] = set()
    for pattern in ("*.json", "*/*.json", "*/ggpt/*.json"):
        files.update(root.glob(pattern))
    if not files:
        files.update(root.rglob("ggpt/*.json"))
    return sorted(p for p in files if not _skip_path(p))


def _skip_path(path: Path) -> bool:
    return any(part.startswith(SKIP_PATH_PART_PREFIXES) for part in path.parts)


def _read_json(path: Path) -> dict[str, Any] | None:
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


def _method_from_json(path: Path, data: dict[str, Any]) -> str:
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


def _metric(avg: dict[str, Any], unit: str, threshold: int, *, prefix: str = "") -> float | None:
    value = avg.get(f"{prefix}points/auc@{threshold:02d}{unit}(%)")
    return float(value) if isinstance(value, (int, float)) else None


def _cell_from_json(path: Path, data: dict[str, Any]) -> Cell:
    unit = str(data.get("unit") or "cm")
    avg = data["average"]
    per_scene = data.get("per_scene")
    scene_count = len(per_scene) if isinstance(per_scene, dict) else 0
    return Cell(
        auc1=_metric(avg, unit, 1),
        auc5=_metric(avg, unit, 5),
        auc10=_metric(avg, unit, 10),
        mono_auc10=_metric(avg, unit, 10, prefix="overlap@1/"),
        scene_count=scene_count,
        json_path=path,
    )


def _load_cells(source_roots: list[Path]) -> dict[tuple[str, str], Cell]:
    needed = _needed_methods()
    cells: dict[tuple[str, str], Cell] = {}
    cell_priority: dict[tuple[str, str], tuple[int, int]] = {}
    for root_idx, root in enumerate(source_roots):
        if not root.exists():
            print(f"[warn] missing source root: {root}", file=sys.stderr)
            continue
        for path in _iter_jsons(root):
            data = _read_json(path)
            if data is None:
                continue
            dataset = str(data["dataset"])
            if dataset not in DATASETS:
                continue
            method = _method_from_json(path, data)
            if method not in needed:
                continue
            cell = _cell_from_json(path, data)
            key = (method, dataset)
            old_priority = cell_priority.get(key)
            # Prefer complete evaluations first. For duplicate method/dataset
            # rows with the same scene count, keep the earlier source root:
            # SOURCE_ROOTS is ordered from canonical main reports to secondary
            # sweep/rescue roots.
            new_priority = (cell.scene_count, -root_idx)
            if old_priority is None:
                cells[key] = cell
                cell_priority[key] = new_priority
                continue
            if new_priority >= old_priority:
                cells[key] = cell
                cell_priority[key] = new_priority
    return cells


def _row_cell(row: Row, dataset: str, cells: dict[tuple[str, str], Cell]) -> Cell:
    method = _method_for(row, dataset)
    if method is None:
        return Cell()
    return cells.get((method, dataset), Cell())


def _rank_styles(row_cells: list[tuple[Row, list[Cell]]]) -> dict[str, dict[str, tuple[float | None, float | None]]]:
    styles: dict[str, dict[str, tuple[float | None, float | None]]] = {ds: {} for ds in DATASETS}
    for ds_idx, ds in enumerate(DATASETS):
        for metric in METRICS:
            vals: set[float] = set()
            for row, cells in row_cells:
                if row.section or row.muted:
                    continue
                v = getattr(cells[ds_idx], metric)
                if isinstance(v, (int, float)):
                    vals.add(round(v, 1))
            ranked = sorted(vals, reverse=True)
            styles[ds][metric] = (
                ranked[0] if ranked else None,
                ranked[1] if len(ranked) > 1 else None,
            )
    return styles


def _row_score(cells: list[Cell]) -> float:
    if not cells:
        return 0.0
    value = cells[0].auc10
    return float(value) if isinstance(value, (int, float)) else 0.0


def _ordered_row_cells(row_cells: list[tuple[Row, list[Cell]]]) -> list[tuple[Row, list[Cell], bool]]:
    ordered: list[tuple[Row, list[Cell], bool]] = []
    group: list[tuple[Row, list[Cell]]] = []

    def flush(*, line_after: bool = False) -> None:
        if not group:
            return
        group.sort(key=lambda item: ("Scaffold3D" in item[0].label, _row_score(item[1]), item[0].label))
        for idx, (row, cells) in enumerate(group):
            ordered.append((row, cells, line_after and idx == len(group) - 1))
        group.clear()

    for row, cells in row_cells:
        if row.section:
            flush(line_after=False)
            ordered.append((row, cells, False))
            continue
        group.append((row, cells))
        if row.line_after:
            flush(line_after=True)
    flush()
    return ordered


def _fmt_num(value: float | None) -> str:
    return "X" if value is None else f"{value:.1f}"


def _fmt_value(value: float | None, best: float | None, second: float | None) -> str:
    text = _fmt_num(value)
    if value is None:
        return text
    rounded = round(value, 1)
    if best is not None and rounded == best:
        return rf"\B{{{text}}}"
    if second is not None and rounded == second:
        return rf"\U{{{text}}}"
    return text


def _fmt_cell(cell: Cell, styles: dict[str, tuple[float | None, float | None]]) -> list[str]:
    return [_fmt_value(getattr(cell, metric), *styles[metric]) for metric in METRICS]


def _marks(row: Row) -> tuple[str, str, str]:
    label = row.label
    if "Scaffold" in label:
        return r"\cmark", r"\cmark", r"\xmark"
    if label.startswith("SfM scaffold"):
        return r"\xmark", r"\xmark", r"\xmark"
    if label.startswith("GGPT"):
        return r"\xmark", r"\cmark", r"\xmark"
    if any(name in label for name in ("OMNI-DC", "Marigold-DC", "Pow3R", "MapAnything")):
        if isinstance(row.methods, dict):
            return r"\cmark", r"\xmark", r"\cmark"
    if label.startswith("Pi3X") and isinstance(row.methods, dict):
        return r"\cmark", r"\xmark", r"\cmark"
    return r"\cmark", r"\xmark", r"\xmark"


def _latex_table(cells_by_method: dict[tuple[str, str], Cell]) -> str:
    row_cells = [(row, [_row_cell(row, ds, cells_by_method) for ds in DATASETS]) for row in ROWS]
    styles = _rank_styles(row_cells)
    ordered_row_cells = _ordered_row_cells(row_cells)
    total_cols = 4 + 5 * len(DATASETS)
    col_spec = "lccc" + " crrrr" * len(DATASETS)
    dataset_header = " ".join(rf"& & \multicolumn{{4}}{{c}}{{{DATASET_LABELS[ds]}}}" for ds in DATASETS)
    cmid_rules = " ".join(rf"\cmidrule(lr){{{start}-{start + 3}}}" for start in range(6, 6 + 5 * len(DATASETS), 5))
    metric_header = " ".join([r"& & \multicolumn{4}{c}{\textbf{AUC@1/5/10/M}}"] * len(DATASETS))
    mono_values = sorted({round(DATASET_SUPPORT_STATS[ds]["one"], 1) for ds in DATASETS}, reverse=True)
    hardest_mono = mono_values[0] if mono_values else None
    second_hardest_mono = mono_values[1] if len(mono_values) > 1 else None

    def fmt_mono_ratio(dataset: str) -> str:
        value = DATASET_SUPPORT_STATS[dataset]["one"]
        text = f"{value:.1f}\\%"
        rounded = round(value, 1)
        if hardest_mono is not None and rounded == hardest_mono:
            text = rf"\textcolor{{red}}{{\B{{{text}}}}}"
        elif second_hardest_mono is not None and rounded == second_hardest_mono:
            text = rf"\textcolor{{red}}{{\U{{{text}}}}}"
        return rf"\emph{{M pixels: {text}}}"

    mono_pixels_header = " ".join(
        rf"& & \multicolumn{{4}}{{c}}{{{fmt_mono_ratio(ds)}}}"
        for ds in DATASETS
    )

    lines = [
        r"\begin{table*}[t]",
        r"\setlength{\tabcolsep}{2.1pt}",
        r"\centering",
        r"\caption{\textbf{Multi-view 3D reconstruction.} Scaffold3D achieves strongest overall AUC@10 on the \dscd{cross-domain} benchmarks and MV-dVRK and best AUC@1 on in-distribution ScanNet++, while remaining competitive on 4D-DRESS where the SfM scaffold already covers most evaluated pixels. Gains are especially clear on low-overlap and monocular metrics where dense geometry must be completed beyond direct multi-view triangulation. Each dataset block reports AUC@1/5/10/M. M denotes the 10 cm AUC on monocular pixels, i.e., pixels observed by exactly one view. Thresholds are in centimeters, except MV-dVRK, which uses same numeric thresholds in millimeters. IT, PT, and PD indicate image tokens, point tokens, and depth-map conditioning. Geometry-conditioned baselines use the same dataset-specific SfM scaffold. Best and second-best results per metric and dataset are \B{bold} and \U{underlined}. \textsuperscript{\textdagger} denotes fine-tuning under our training setup. \textsuperscript{\S}MVSAnywhere uses scaffold cameras only, with scaffold points used only to set depth ranges.}",
        r"\vspace{0.35em}",
        r"\resizebox{\linewidth}{!}{%",
        rf"\begin{{tabular}}{{{col_spec}}}",
        r"\toprule",
        rf"\multirow[b]{{3}}{{*}}{{Method}} & \multirow[b]{{3}}{{*}}{{IT}} & \multirow[b]{{3}}{{*}}{{PT}} & \multirow[b]{{3}}{{*}}{{PD}} {dataset_header} \\",
        cmid_rules,
        rf" & & & {metric_header} \\",
        rf" & & & {mono_pixels_header} \\",
        r"\midrule",
    ]
    first_section = True
    for row, cells, line_after in ordered_row_cells:
        if row.section:
            if not first_section:
                lines.append(r"\midrule")
            first_section = False
            lines.append(r"\addlinespace[0.15em]")
            lines.append(rf"\multicolumn{{{total_cols}}}{{l}}{{\emph{{{row.label}}}}} \\")
            lines.append(r"\midrule")
            continue
        it, pt, pd = _marks(row)
        rendered: list[str] = []
        for ds, cell in zip(DATASETS, cells):
            rendered.append("")
            values = [_fmt_num(getattr(cell, metric)) for metric in METRICS] if row.muted else _fmt_cell(cell, styles[ds])
            rendered.extend([muted_text(value) for value in values] if row.muted else values)
        label = muted_text(row.label) if row.muted else row.label
        marks = [muted_text(mark) for mark in (it, pt, pd)] if row.muted else [it, pt, pd]
        lines.append(f"{label} & " + " & ".join(marks + rendered) + r" \\")
        if line_after:
            lines.append(r"\cmidrule(lr){1-29}")
    lines += [r"\bottomrule", r"\vspace{-0.5cm}", r"\end{tabular}", r"}", r"\label{tab:main_h16_results}", r"\end{table*}"]
    return "\n".join(lines)


def _print_audit(cells: dict[tuple[str, str], Cell]) -> None:
    for row in ROWS:
        if row.section:
            print(f"\n[{row.label}]", file=sys.stderr)
            continue
        for ds in DATASETS:
            method = _method_for(row, ds)
            cell = cells.get((method or "", ds))
            source = "MISSING" if cell is None or cell.json_path is None else str(cell.json_path)
            print(f"{ds:14s} {row.label:58s} {method or '':82s} {source}", file=sys.stderr)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--source-root", action="append", default=None, help="Raw eval JSON source root. Overrides SOURCE_ROOTS when provided.")
    parser.add_argument("--audit", action="store_true", help="Print method/dataset -> JSON source mapping to stderr.")
    args = parser.parse_args()

    source_roots = [Path(p) for p in (args.source_root or SOURCE_ROOTS)]
    cells = _load_cells(source_roots)
    if args.audit:
        _print_audit(cells)
    sys.stdout.write(_latex_table(cells))


if __name__ == "__main__":
    main()
