#!/usr/bin/env python3
"""Generate camera-pose and intrinsics diagnostics from raw eval JSONs."""

from __future__ import annotations

import argparse
from pathlib import Path
import sys

from table_utils import (
    DATASET_LABELS,
    DATASETS,
    EvalRecord,
    PI3X_CONDITIONED_BY_DATASET,
    PI3X_FT_CONDITIONED_BY_DATASET,
    PI3X_PREDICTED_CAMERAS_BY_DATASET,
    PI3X_SUBMISSION_BY_DATASET,
    Row,
    SCAFFOLD_DLT_BY_DATASET,
    SOURCE_ROOTS,
    format_ranked,
    load_records,
    method_for,
    muted_text,
    needed_methods,
    scalar,
    source_root_arg_parser,
)


# Keep this aligned with the main table unless we intentionally reduce it.
OURS_BY_DATASET = {
    ds: dlt.replace("ggpt_dlt_", "ours_h10dga_11__ggpt_dlt_", 1)
    for ds, dlt in SCAFFOLD_DLT_BY_DATASET.items()
}

OMNIDC_BY_DATASET = {
    ds: dlt.replace("ggpt_dlt", "omnidc_pp__ggpt_dlt", 1)
    for ds, dlt in SCAFFOLD_DLT_BY_DATASET.items()
}

# Marigold-DC does not estimate cameras; camera diagnostics therefore come from
# the SfM scaffold that is passed into its depth-completion stage.
MARIGOLDDC_BY_DATASET = dict(SCAFFOLD_DLT_BY_DATASET)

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


ROWS = [
    Row("Feed-forward predictors", section=True),
    Row(r"DUSt3R~\cite{wang2024dust3r}", "ggpt_init_dust3r__SC_SP"),
    Row(r"MASt3R~\cite{mast3r_eccv24}", "ggpt_init_mast3r__SC_SP"),
    Row(r"MASt3R-SfM~\cite{duisterhof2025mastrsfm}", "ggpt_init_mast3rsfm__SC_SP"),
    Row(r"Pow3R~\cite{pow3r_cvpr25}", "ggpt_init_pow3r__SC_SP"),
    Row(r"MapAnything~\cite{keetha2025mapanything}", "ggpt_init_mapanything__SC_SP"),
    Row(r"VGGT~\cite{wang2025vggt}", "ggpt_init__SC_SP"),
    Row(r"Pi3~\cite{wang2025pi3}", "ggpt_init_pi3__SC_SP"),
    Row(r"Pi3X~\cite{wang2025pi3}", "ggpt_init_pi3x__SC_SP"),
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
    Row(r"MVSAnywhere~\cite{izquierdo2025mvsanywhere}", MVSANYWHERE_BY_DATASET),
    Row(r"MapAnything~\cite{keetha2025mapanything}", MAPANYTHING_BY_DATASET),
    Row(r"Pi3X~\cite{wang2025pi3} (submission)", PI3X_SUBMISSION_BY_DATASET, muted=True),
    Row(r"Pi3X~\cite{wang2025pi3} (pred. cameras)", PI3X_PREDICTED_CAMERAS_BY_DATASET, muted=True),
    Row(r"Pi3X~\cite{wang2025pi3}", PI3X_CONDITIONED_BY_DATASET),
    Row(r"Pi3X$^\dagger$~\cite{wang2025pi3}", PI3X_FT_CONDITIONED_BY_DATASET),
    Row(r"Pow3R~\cite{pow3r_cvpr25}", POW3R_BY_DATASET),
    Row(r"\rowcolor{cyan!16} Scaffold3D (ours)", OURS_BY_DATASET),
]

METRICS = [
    ("AUC@1", lambda record: scalar(record, "extrinsics/auc@01(%)"), True),
    ("AUC@5", lambda record: scalar(record, "extrinsics/auc@05(%)"), True),
    ("AUC@10", lambda record: scalar(record, "extrinsics/auc@10(%)"), True),
    ("F", lambda record: scalar(record, "fov_error_mean(deg)"), False),
]


def _caption() -> str:
    return (
        r"\caption{\textbf{Camera diagnostics.} "
        r"We report camera-pose AUC at 1, 5, and 10 degrees and F$^\circ$, the mean field-of-view error in degrees. "
        r"Most geometry-conditioned rows inherit the same SfM cameras, so the reconstruction gaps in \cref{tab:main_h16_results} cannot be explained by camera accuracy alone. "
        r"MapAnything receives the same camera conditioning as Scaffold3D, but nevertheless predicts camera updates rather than keeping the input cameras fixed.}"
    )


def _rank(values: list[float | None], *, higher_is_better: bool) -> tuple[float | None, float | None]:
    unique = sorted(
        {round(float(v), 1) for v in values if isinstance(v, (int, float))},
        reverse=higher_is_better,
    )
    return (unique[0] if unique else None, unique[1] if len(unique) > 1 else None)


def _row_records(records: dict[tuple[str, str], EvalRecord]) -> list[tuple[Row, list[EvalRecord | None]]]:
    return [
        (row, [records.get((method_for(row, ds) or "", ds)) for ds in DATASETS])
        for row in ROWS
        if not row.section
    ]


def _rank_styles(records: dict[tuple[str, str], EvalRecord]) -> dict[tuple[str, str], tuple[float | None, float | None]]:
    row_records = _row_records(records)
    styles: dict[tuple[str, str], tuple[float | None, float | None]] = {}
    for ds_idx, ds in enumerate(DATASETS):
        for metric_label, metric_fn, higher_is_better in METRICS:
            styles[(ds, metric_label)] = _rank(
                [metric_fn(per_dataset_records[ds_idx]) for row, per_dataset_records in row_records if not row.muted],
                higher_is_better=higher_is_better,
            )
    return styles


def _latex_table(records: dict[tuple[str, str], EvalRecord]) -> str:
    styles = _rank_styles(records)
    col_spec = "l" + (" crrrr" * len(DATASETS))
    total_cols = 1 + 5 * len(DATASETS)
    dataset_header = " ".join(rf"& & \multicolumn{{4}}{{c}}{{{DATASET_LABELS[ds]}}}" for ds in DATASETS)
    cmid_rules = " ".join(
        rf"\cmidrule(lr){{{start}-{start + 3}}}" for start in range(3, 3 + 5 * len(DATASETS), 5)
    )
    metric_header = " ".join([r"& & \multicolumn{4}{c}{\textbf{AUC@1/5/10/F$^\circ$}}"] * len(DATASETS))
    lines = [
        r"\begin{table*}[!tbp]",
        r"\setlength{\tabcolsep}{2.1pt}",
        r"\centering",
        _caption(),
        r"\vspace{0.35em}",
        r"\resizebox{\linewidth}{!}{%",
        rf"\begin{{tabular}}{{{col_spec}}}",
        r"\toprule",
        rf"\multirow[b]{{2}}{{*}}{{Method}} {dataset_header} \\",
        cmid_rules,
        rf"{metric_header} \\",
        r"\midrule",
    ]
    first_section = True
    for row in ROWS:
        if row.section:
            if not first_section:
                lines.append(r"\midrule")
            first_section = False
            lines.append(r"\addlinespace[0.15em]")
            lines.append(rf"\multicolumn{{{total_cols}}}{{l}}{{\emph{{{row.label}}}}} \\")
            lines.append(r"\midrule")
            continue
        rendered: list[str] = []
        for ds in DATASETS:
            record = records.get((method_for(row, ds) or "", ds))
            rendered.append("")
            for metric_label, metric_fn, _ in METRICS:
                best, second = styles[(ds, metric_label)]
                rendered.append(format_ranked(metric_fn(record), best, second, muted=row.muted))
        label = muted_text(row.label) if row.muted else row.label
        lines.append(f"{label} & " + " & ".join(rendered) + r" \\")
    lines.extend([
        r"\bottomrule",
        r"\end{tabular}",
        r"}",
        r"\label{tab:camera_diagnostics}",
        r"\end{table*}",
    ])
    return "\n".join(lines)


def _print_audit(records: dict[tuple[str, str], EvalRecord]) -> None:
    for row in ROWS:
        if row.section:
            print(f"\n[{row.label}]", file=sys.stderr)
            continue
        for ds in DATASETS:
            method = method_for(row, ds)
            record = records.get((method or "", ds))
            source = "MISSING" if record is None or record.json_path is None else str(record.json_path)
            print(f"{ds:14s} {row.label:58s} {method or '':82s} {source}", file=sys.stderr)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    source_root_arg_parser(parser)
    parser.add_argument("--audit", action="store_true", help="Print method/dataset -> JSON source mapping to stderr.")
    args = parser.parse_args()

    source_roots = [Path(p) for p in (args.source_root or SOURCE_ROOTS)]
    records = load_records(source_roots, DATASETS, needed_methods(ROWS, DATASETS))
    if args.audit:
        _print_audit(records)
    sys.stdout.write(_latex_table(records))


if __name__ == "__main__":
    main()
