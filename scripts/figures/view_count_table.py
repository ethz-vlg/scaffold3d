#!/usr/bin/env python3
"""Generate the view-count scaling table from raw eval JSONs."""

from __future__ import annotations

import argparse
from pathlib import Path
import sys

from table_utils import (
    EvalRecord,
    Row,
    DATASET_SUPPORT_STATS,
    SOURCE_ROOTS,
    VIEW_COUNT_DATASET_LABELS,
    VIEW_COUNT_DATASETS,
    VIEW_COUNT_GROUPS,
    VIEW_COUNT_SCAFFOLD_BY_DATASET,
    auc,
    format_ranked,
    load_records,
    method_for,
    muted_text,
    needed_methods,
    rank_best_second,
    source_root_arg_parser,
)


# =============================================================================
# CONFIG: rows and dataset-specific scaffold variants.
# =============================================================================

OURS_BY_DATASET = {
    ds: dlt.replace("ggpt_dlt_", "ours_h10dga_11__ggpt_dlt_", 1)
    for ds, dlt in VIEW_COUNT_SCAFFOLD_BY_DATASET.items()
}

GGPT_H10_POST_BY_DATASET = {
    ds: dlt.replace("ggpt_dlt_", "ggpt_post_", 1)
    for ds, dlt in VIEW_COUNT_SCAFFOLD_BY_DATASET.items()
}

MVSANYWHERE_BY_DATASET = {
    ds: dlt.replace("ggpt_dlt", "mvsanywhere__ggpt_dlt", 1)
    for ds, dlt in VIEW_COUNT_SCAFFOLD_BY_DATASET.items()
}

MAPANYTHING_BY_DATASET = {
    ds: dlt.replace("ggpt_dlt", "mapanything__ggpt_dlt", 1).replace("__SC_SP", "__cams_and_points__SC_SP", 1)
    for ds, dlt in VIEW_COUNT_SCAFFOLD_BY_DATASET.items()
}

POW3R_BY_DATASET = {
    ds: dlt.replace("ggpt_dlt", "pow3r_anchored_dga__ggpt_dlt", 1).replace("__SC_SP", "__cams_and_points__SC_SP", 1)
    for ds, dlt in VIEW_COUNT_SCAFFOLD_BY_DATASET.items()
}

PI3X_FROZEN_CAMERAS_BY_DATASET = {
    ds: dlt.replace("ggpt_dlt", "pi3x__ggpt_dlt", 1).replace(
        "__SC_SP", "__cams_and_points_frozencams__SC_SP", 1
    )
    for ds, dlt in VIEW_COUNT_SCAFFOLD_BY_DATASET.items()
}

PI3X_PREDICTED_CAMERAS_BY_DATASET = {
    ds: method.replace("cams_and_points_frozencams", "cams_and_points", 1)
    for ds, method in PI3X_FROZEN_CAMERAS_BY_DATASET.items()
}

PI3X_SUBMISSION_BY_DATASET = {
    ds: "pi3x_with_dlt_cams_and_points__SC_SP"
    for ds in VIEW_COUNT_DATASETS
}


ROWS = [
    Row("Feed-forward predictors", section=True),
    Row(r"DUSt3R~\cite{wang2024dust3r}", "ggpt_init_dust3r__SC_SP"),
    Row(r"MASt3R~\cite{mast3r_eccv24}", "ggpt_init_mast3r__SC_SP"),
    Row(r"Pow3R~\cite{pow3r_cvpr25}", "ggpt_init_pow3r__SC_SP"),
    Row(r"MapAnything~\cite{keetha2025mapanything}", "ggpt_init_mapanything__SC_SP"),
    Row(r"VGGT~\cite{wang2025vggt}", "ggpt_init__SC_SP"),
    Row(r"VGGT-Omega~\cite{wang2025vggt}", "ggpt_init_vggtomega__SC_SP"),
    Row(r"Pi3~\cite{wang2025pi3}", "ggpt_init_pi3__SC_SP"),
    Row(r"Pi3X~\cite{wang2025pi3}", "ggpt_init_pi3x__SC_SP"),
    Row(r"MASt3R$^\dagger$", "ggpt_init_h10dga_11__SC_SP"),
    Row("Point-token propagation", section=True),
    Row(r"GGPT (VGGT)~\cite{chen2026ggpt}", "ggpt_post"),
    Row(r"GGPT (Pi3)~\cite{chen2026ggpt}", "ggpt_post_pi3__SC_SP"),
    Row(r"GGPT (Pi3X)~\cite{chen2026ggpt}", "ggpt_post_pi3x__SC_SP"),
    Row(r"GGPT (MASt3R$^\dagger$)~\cite{chen2026ggpt}", GGPT_H10_POST_BY_DATASET),
    Row("Geometry-conditioned predictors", section=True),
    Row(r"MVSAnywhere~\cite{izquierdo2025mvsanywhere}", MVSANYWHERE_BY_DATASET),
    Row(r"MapAnything~\cite{keetha2025mapanything}", MAPANYTHING_BY_DATASET),
    Row(r"Pi3X~\cite{wang2025pi3} (submission)", PI3X_SUBMISSION_BY_DATASET, muted=True),
    Row(r"Pi3X~\cite{wang2025pi3} (pred. cameras)", PI3X_PREDICTED_CAMERAS_BY_DATASET, muted=True),
    Row(r"Pi3X~\cite{wang2025pi3}", PI3X_FROZEN_CAMERAS_BY_DATASET),
    Row(r"Pow3R~\cite{pow3r_cvpr25}", POW3R_BY_DATASET),
    Row(r"\rowcolor{cyan!16} Scaffold3D (ours)", OURS_BY_DATASET),
]

METRICS = [
    ("AUC", lambda record: auc(record, 10)),
    ("M", lambda record: auc(record, 10, prefix="overlap@1/")),
]


def _row_records(records: dict[tuple[str, str], EvalRecord]) -> list[tuple[Row, list[EvalRecord | None]]]:
    return [
        (row, [records.get((method_for(row, ds) or "", ds)) for ds in VIEW_COUNT_DATASETS])
        for row in ROWS
    ]


def _caption() -> str:
    return (
        r"\caption{\textbf{View-count scaling.} "
        r"We evaluate the same scenes with 4, 8, and 16 input views. "
        r"Each dataset block reports AUC@10 on all evaluated pixels and on monocular pixels. "
        r"Additional views reduce the fraction of no-overlap pixels. "
        r"Scaffold3D remains best or comparable as the number of views varies.}"
    )


def _rank_styles(row_records: list[tuple[Row, list[EvalRecord | None]]]) -> dict[tuple[str, str], tuple[float | None, float | None]]:
    styles: dict[tuple[str, str], tuple[float | None, float | None]] = {}
    for ds_idx, ds in enumerate(VIEW_COUNT_DATASETS):
        for metric_label, metric_fn in METRICS:
            values = [
                metric_fn(per_dataset_records[ds_idx])
                for row, per_dataset_records in row_records
                if not row.section and not row.muted
            ]
            styles[(ds, metric_label)] = rank_best_second(values)
    return styles


def _latex_table(records: dict[tuple[str, str], EvalRecord]) -> str:
    row_records = _row_records(records)
    styles = _rank_styles(row_records)
    col_spec = "l" + (" cccc cccc") * len(VIEW_COUNT_GROUPS)
    total_cols = 1 + 8 * len(VIEW_COUNT_GROUPS)
    dataset_header_parts = []
    view_header_parts = []
    metric_header_parts = []
    cmid_parts = []
    start = 3
    for group_label, datasets in VIEW_COUNT_GROUPS:
        group_width = 2 * len(datasets) + 1
        dataset_header_parts.append(rf"& & \multicolumn{{{group_width}}}{{c}}{{{group_label}}}")
        cmid_parts.append(rf"\cmidrule(lr){{{start}-{start + group_width - 1}}}")
        view_header_parts.append("&")
        metric_header_parts.append("&")
        metric_header_parts.append(r"& \multicolumn{3}{c}{\textbf{All points}} & & \multicolumn{3}{c}{\textbf{Monocular}}")
        for ds in datasets:
            view_header_parts.append(rf"& {VIEW_COUNT_DATASET_LABELS[ds]}")
        view_header_parts.append("&")
        for ds in datasets:
            view_header_parts.append(rf"& {VIEW_COUNT_DATASET_LABELS[ds]}")
        start += group_width + 1

    lines = [
        r"\begin{table*}[t]",
        r"\setlength{\tabcolsep}{2.1pt}",
        r"\centering",
        _caption(),
        r"\vspace{0.35em}",
        r"\resizebox{\linewidth}{!}{%",
        rf"\begin{{tabular}}{{{col_spec}}}",
        r"\toprule",
        r"\multirow[b]{3}{*}{Method} " + " ".join(dataset_header_parts) + r" \\",
        " ".join(cmid_parts),
        " ".join(metric_header_parts) + r" \\",
        " ".join(view_header_parts) + r" \\",
        r"\midrule",
        _mono_pixel_row(),
        r"\midrule",
    ]
    first_section = True
    for row, per_dataset_records in row_records:
        if row.section:
            if not first_section:
                lines.append(r"\midrule")
            first_section = False
            lines.append(r"\addlinespace[0.15em]")
            lines.append(rf"\multicolumn{{{total_cols}}}{{l}}{{\emph{{{row.label}}}}} \\")
            lines.append(r"\midrule")
            continue
        rendered: list[str] = []
        for _, datasets in VIEW_COUNT_GROUPS:
            rendered.append("")
            for metric_label, metric_fn in METRICS:
                if metric_label == "M":
                    rendered.append("")
                for ds in datasets:
                    dataset_idx = VIEW_COUNT_DATASETS.index(ds)
                    best, second = styles[(ds, metric_label)]
                    rendered.append(format_ranked(
                        metric_fn(per_dataset_records[dataset_idx]), best, second, muted=row.muted
                    ))
        label = muted_text(row.label) if row.muted else row.label
        lines.append(f"{label} & " + " & ".join(rendered) + r" \\")
    lines.extend([
        r"\bottomrule",
        r"\vspace{-0.8cm}",
        r"\end{tabular}",
        r"}",
        r"\label{tab:view_count_scaling}",
        r"\end{table*}",
    ])
    return "\n".join(lines)


def _mono_pixel_row() -> str:
    rendered: list[str] = []
    for _, datasets in VIEW_COUNT_GROUPS:
        rendered.append("")
        rendered.extend([r"\emph{--}"] * len(datasets))
        rendered.append("")
        rendered.extend(rf"\emph{{{DATASET_SUPPORT_STATS[ds]['one']:.1f}}}" for ds in datasets)
    return r"\emph{Monocular pixels (\%)} & " + " & ".join(rendered) + r" \\"


def _print_audit(records: dict[tuple[str, str], EvalRecord]) -> None:
    for row in ROWS:
        if row.section:
            print(f"\n[{row.label}]", file=sys.stderr)
            continue
        for ds in VIEW_COUNT_DATASETS:
            method = method_for(row, ds)
            record = records.get((method or "", ds))
            source = "MISSING" if record is None or record.json_path is None else str(record.json_path)
            print(f"{ds:14s} {row.label:52s} {method or '':92s} {source}", file=sys.stderr)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    source_root_arg_parser(parser)
    parser.add_argument("--audit", action="store_true", help="Print method/dataset -> JSON source mapping to stderr.")
    args = parser.parse_args()

    source_roots = [Path(p) for p in (args.source_root or SOURCE_ROOTS)]
    records = load_records(source_roots, VIEW_COUNT_DATASETS, needed_methods(ROWS, VIEW_COUNT_DATASETS))
    if args.audit:
        _print_audit(records)
    sys.stdout.write(_latex_table(records))


if __name__ == "__main__":
    main()
