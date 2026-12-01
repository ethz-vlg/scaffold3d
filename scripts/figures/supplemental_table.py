#!/usr/bin/env python3
"""Generate the supplemental out-of-domain result table from raw eval JSONs."""

from __future__ import annotations

import argparse
from pathlib import Path
import sys

from table_utils import (
    DATASET_SUPPORT_STATS,
    EvalRecord,
    Row,
    SOURCE_ROOTS,
    SUPPLEMENTAL_DATASET_LABELS,
    SUPPLEMENTAL_DATASETS,
    SUPPLEMENTAL_SCAFFOLD_BY_DATASET,
    auc,
    format_ranked,
    load_records,
    method_for,
    muted_text,
    needed_methods,
    rank_best_second,
    source_root_arg_parser,
)

BASE_SCAFFOLD_BY_DATASET = {
    ds: "ggpt_dlt_h10dga_11__SC_SP"
    for ds in SUPPLEMENTAL_DATASETS
}

OURS_BY_DATASET = {
    ds: dlt.replace("ggpt_dlt_", "ours_h10dga_11__ggpt_dlt_", 1)
    for ds, dlt in SUPPLEMENTAL_SCAFFOLD_BY_DATASET.items()
}

H10_INIT_BY_DATASET = {
    ds: dlt.replace("ggpt_dlt_", "ggpt_init_", 1)
    for ds, dlt in SUPPLEMENTAL_SCAFFOLD_BY_DATASET.items()
}

H10_POST_BY_DATASET = {
    ds: dlt.replace("ggpt_dlt_", "ggpt_post_", 1)
    for ds, dlt in SUPPLEMENTAL_SCAFFOLD_BY_DATASET.items()
}

OMNIDC_BY_DATASET = {
    ds: dlt.replace("ggpt_dlt", "omnidc__ggpt_dlt", 1)
    for ds, dlt in BASE_SCAFFOLD_BY_DATASET.items()
}

MARIGOLDDC_BY_DATASET = {
    ds: dlt.replace("ggpt_dlt", "marigolddc_pp__ggpt_dlt", 1)
    for ds, dlt in BASE_SCAFFOLD_BY_DATASET.items()
}

MVSANYWHERE_BY_DATASET = {
    ds: dlt.replace("ggpt_dlt", "mvsanywhere__ggpt_dlt", 1)
    for ds, dlt in BASE_SCAFFOLD_BY_DATASET.items()
}

MAPANYTHING_BY_DATASET = {
    ds: dlt.replace("ggpt_dlt", "mapanything__ggpt_dlt", 1).replace("__SC_SP", "__cams_and_points__SC_SP", 1)
    for ds, dlt in BASE_SCAFFOLD_BY_DATASET.items()
}

POW3R_BY_DATASET = {
    ds: dlt.replace("ggpt_dlt", "pow3r_anchored_dga__ggpt_dlt", 1).replace("__SC_SP", "__cams_and_points__SC_SP", 1)
    for ds, dlt in SUPPLEMENTAL_SCAFFOLD_BY_DATASET.items()
}

PI3X_FROZEN_CAMERAS_BY_DATASET = {
    ds: dlt.replace("ggpt_dlt", "pi3x__ggpt_dlt", 1).replace(
        "__SC_SP", "__cams_and_points_frozencams__SC_SP", 1
    )
    for ds, dlt in SUPPLEMENTAL_SCAFFOLD_BY_DATASET.items()
}

PI3X_PREDICTED_CAMERAS_BY_DATASET = {
    ds: method.replace("cams_and_points_frozencams", "cams_and_points", 1)
    for ds, method in PI3X_FROZEN_CAMERAS_BY_DATASET.items()
}

PI3X_SUBMISSION = "pi3x_with_dlt_cams_and_points__SC_SP"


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
    Row(r"MASt3R$^\dagger$", H10_INIT_BY_DATASET),
    Row("Monocular depth completion", section=True),
    Row(r"OMNI-DC~\cite{zuo2025omni}", OMNIDC_BY_DATASET),
    Row(r"Marigold-DC~\cite{viola2024marigolddc}", MARIGOLDDC_BY_DATASET),
    Row("Point-token propagation", section=True),
    Row(r"GGPT (VGGT)~\cite{chen2026ggpt}", "ggpt_post"),
    Row(r"GGPT (Pi3)~\cite{chen2026ggpt}", "ggpt_post_pi3__SC_SP"),
    Row(r"GGPT (Pi3X)~\cite{chen2026ggpt}", "ggpt_post_pi3x__SC_SP"),
    Row(r"GGPT (MASt3R$^\dagger$)~\cite{chen2026ggpt}", H10_POST_BY_DATASET),
    Row("Geometry-conditioned predictors", section=True),
    Row(r"MVSAnywhere~\cite{izquierdo2025mvsanywhere}", MVSANYWHERE_BY_DATASET),
    Row(r"MapAnything~\cite{keetha2025mapanything}", MAPANYTHING_BY_DATASET),
    Row(r"Pi3X~\cite{wang2025pi3} (submission)", PI3X_SUBMISSION, muted=True),
    Row(r"Pi3X~\cite{wang2025pi3} (pred. cameras)", PI3X_PREDICTED_CAMERAS_BY_DATASET, muted=True),
    Row(r"Pi3X~\cite{wang2025pi3}", PI3X_FROZEN_CAMERAS_BY_DATASET),
    Row(r"Pow3R~\cite{pow3r_cvpr25}", POW3R_BY_DATASET),
    Row(r"\rowcolor{cyan!16} Scaffold3D (ours)", OURS_BY_DATASET),
]

METRICS = [
    ("1", lambda record: auc(record, 1)),
    ("5", lambda record: auc(record, 5)),
    ("10", lambda record: auc(record, 10)),
    ("M", lambda record: auc(record, 10, prefix="overlap@1/")),
]


def _caption() -> str:
    return (
        r"\caption{\textbf{Additional out-of-domain datasets.} "
        r"We report the same AUC@1/5/10/M format as \cref{tab:main_h16_results} on hand-object and human-scene datasets. "
        r"These out-of-domain datasets contain texture-poor regions and articulated humans, highlighting a limitation of SfM-conditioned reconstruction when matching and BA+DLT produce unreliable triangulated points. "
        r"Geometry-conditioned methods then degrade because they treat this scaffold as reliable, while strong feed-forward priors are more robust. "
        r"DexYCB-4A/B/C use camera subsets 1--4, 3--6, and 5--8, respectively; DexYCB-8 uses all eight views. "
        r"EgoBody-Exo uses 3--5 exocentric cameras.}"
    )

def _rank_styles(records: dict[tuple[str, str], EvalRecord]) -> dict[tuple[str, str], tuple[float | None, float | None]]:
    styles: dict[tuple[str, str], tuple[float | None, float | None]] = {}
    for ds in SUPPLEMENTAL_DATASETS:
        for metric_label, metric_fn in METRICS:
            values = [
                metric_fn(records.get((method_for(row, ds) or "", ds)))
                for row in ROWS
                if not row.section and not row.muted
            ]
            styles[(ds, metric_label)] = rank_best_second(values)
    return styles


def _row_score(row: Row, records: dict[tuple[str, str], EvalRecord]) -> float:
    method = method_for(row, SUPPLEMENTAL_DATASETS[0])
    record = records.get((method or "", SUPPLEMENTAL_DATASETS[0]))
    value = auc(record, 10)
    return float(value) if isinstance(value, (int, float)) else 0.0


def _ordered_rows(records: dict[tuple[str, str], EvalRecord]) -> list[Row]:
    ordered: list[Row] = []
    group: list[Row] = []

    def flush() -> None:
        if not group:
            return
        group.sort(key=lambda row: ("Scaffold3D" in row.label, _row_score(row, records), row.label))
        ordered.extend(group)
        group.clear()

    for row in ROWS:
        if row.section:
            flush()
            ordered.append(row)
            continue
        group.append(row)
    flush()
    return ordered


def _latex_table(records: dict[tuple[str, str], EvalRecord]) -> str:
    styles = _rank_styles(records)
    ordered_rows = _ordered_rows(records)
    col_spec = "l" + (" crrrr" * len(SUPPLEMENTAL_DATASETS))
    total_cols = 1 + 5 * len(SUPPLEMENTAL_DATASETS)
    dataset_header = " ".join(
        rf"& & \multicolumn{{4}}{{c}}{{{SUPPLEMENTAL_DATASET_LABELS[ds]}}}" for ds in SUPPLEMENTAL_DATASETS
    )
    cmid_rules = " ".join(
        rf"\cmidrule(lr){{{start}-{start + 3}}}"
        for start in range(3, 3 + 5 * len(SUPPLEMENTAL_DATASETS), 5)
    )
    metric_header = " ".join([r"& & \multicolumn{4}{c}{\textbf{AUC@1/5/10/M}}"] * len(SUPPLEMENTAL_DATASETS))
    mono_pixels_header = " ".join(
        rf"& & \multicolumn{{4}}{{c}}{{\emph{{M pixels: {DATASET_SUPPORT_STATS[ds]['one']:.1f}\%}}}}"
        for ds in SUPPLEMENTAL_DATASETS
    )
    lines = [
        r"\begin{table*}[t]",
        r"\setlength{\tabcolsep}{2.1pt}",
        r"\centering",
        _caption(),
        r"\vspace{0.35em}",
        r"\resizebox{\linewidth}{!}{%",
        rf"\begin{{tabular}}{{{col_spec}}}",
        r"\toprule",
        rf"\multirow[b]{{3}}{{*}}{{Method}} {dataset_header} \\",
        cmid_rules,
        rf"{metric_header} \\",
        rf"{mono_pixels_header} \\",
        r"\midrule",
    ]
    first_section = True
    for row in ordered_rows:
        if row.section:
            if not first_section:
                lines.append(r"\midrule")
            first_section = False
            lines.append(r"\addlinespace[0.15em]")
            lines.append(rf"\multicolumn{{{total_cols}}}{{l}}{{\emph{{{row.label}}}}} \\")
            lines.append(r"\midrule")
            continue
        rendered: list[str] = []
        for ds in SUPPLEMENTAL_DATASETS:
            record = records.get((method_for(row, ds) or "", ds))
            rendered.append("")
            for metric_label, metric_fn in METRICS:
                best, second = styles[(ds, metric_label)]
                rendered.append(format_ranked(metric_fn(record), best, second, muted=row.muted))
        label = muted_text(row.label) if row.muted else row.label
        lines.append(f"{label} & " + " & ".join(rendered) + r" \\")
    lines.extend([
        r"\bottomrule",
        r"\end{tabular}",
        r"}",
        r"\label{tab:supplemental_ood_results}",
        r"\end{table*}",
    ])
    return "\n".join(lines)


def _print_audit(records: dict[tuple[str, str], EvalRecord]) -> None:
    for row in ROWS:
        if row.section:
            print(f"\n[{row.label}]", file=sys.stderr)
            continue
        for ds in SUPPLEMENTAL_DATASETS:
            method = method_for(row, ds)
            record = records.get((method or "", ds))
            source = "MISSING" if record is None or record.json_path is None else str(record.json_path)
            print(f"{ds:18s} {row.label:58s} {method or '':82s} {source}", file=sys.stderr)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    source_root_arg_parser(parser)
    parser.add_argument("--audit", action="store_true", help="Print method/dataset -> JSON source mapping to stderr.")
    args = parser.parse_args()

    source_roots = [Path(p) for p in (args.source_root or SOURCE_ROOTS)]
    records = load_records(source_roots, SUPPLEMENTAL_DATASETS, needed_methods(ROWS, SUPPLEMENTAL_DATASETS))
    if args.audit:
        _print_audit(records)
    sys.stdout.write(_latex_table(records))


if __name__ == "__main__":
    main()
