#!/usr/bin/env python3
"""Generate the Scaffold pipeline/fusion ablation table from raw eval JSONs."""

from __future__ import annotations

import argparse
from pathlib import Path
import sys

from table_utils import (
    DATASET_LABELS,
    DATASETS,
    EvalRecord,
    Row,
    SCAFFOLD_DLT_BY_DATASET,
    SOURCE_ROOTS,
    auc,
    format_ranked,
    load_records,
    method_for,
    needed_methods,
    rank_best_second,
    source_root_arg_parser,
)


# =============================================================================
# CONFIG: rows and metric columns.
# =============================================================================

GGPT_POST_BY_DATASET = {
    "scannetpp_4": "ggpt_post_h10dga_11__SC_SP__dltreproj6__matchcycle7__matchscore7",
    "eth3d_4": "ggpt_post_h10dga_11__SC_SP__dltreproj6__matchcycle7__matchscore7",
    "tandt_4": "ggpt_post_h10dga_11__SC_SP__dltreproj6__matchcycle7__matchscore7",
    "4ddress": "ggpt_post_pi3__SC_SP",
    "mvdvrk": "ggpt_post_h10dga_11__SC_SP",
}

GGPT_DUMMY4_BY_DATASET = {
    "scannetpp_4": "ggpt_dummy4_h10dga_11__SC_SP__dltreproj6__matchcycle7__matchscore7",
    "eth3d_4": "ggpt_dummy4_h10dga_11__SC_SP__dltreproj6__matchcycle7__matchscore7",
    "tandt_4": "ggpt_dummy4_h10dga_11__SC_SP__dltreproj6__matchcycle7__matchscore7",
    "4ddress": "ggpt_dummy4_pi3__SC_SP",
    "mvdvrk": "ggpt_dummy4_h10dga_11__SC_SP",
}

OURS_FIRST_BY_DATASET = {
    "scannetpp_4": "ours_h10dga_11__ggpt_dlt_h10dga_11__firstpass__SC_SP__dltreproj6__matchcycle7__matchscore7",
    "eth3d_4": "ours_h10dga_11__ggpt_dlt_h10dga_11__firstpass__SC_SP__dltreproj6__matchcycle7__matchscore7",
    "tandt_4": "ours_h10dga_11__ggpt_dlt_h10dga_11__firstpass__SC_SP__dltreproj6__matchcycle7__matchscore7",
    "4ddress": "ours_h10dga_11__ggpt_dlt_pi3__firstpass__SC_SP",
    "mvdvrk": "ours_h10dga_11__ggpt_dlt_h10dga_11__firstpass__SC_SP",
}

OURS_FINAL_BY_DATASET = {
    "scannetpp_4": "ours_h10dga_11__ggpt_dlt_h10dga_11__SC_SP__dltreproj6__matchcycle7__matchscore7",
    "eth3d_4": "ours_h10dga_11__ggpt_dlt_h10dga_11__SC_SP__dltreproj6__matchcycle7__matchscore7",
    "tandt_4": "ours_h10dga_11__ggpt_dlt_h10dga_11__SC_SP__dltreproj6__matchcycle7__matchscore7",
    "4ddress": "ours_h10dga_11__ggpt_dlt_pi3__SC_SP",
    "mvdvrk": "ours_h10dga_11__ggpt_dlt_h10dga_11__SC_SP",
}

OURS_FINAL_ANCHOR_BASE_BY_DATASET = {
    "scannetpp_4": "ours_h10dga_11__ggpt_dlt_h10dga_11__SC_SP__dltreproj6__matchcycle7__matchscore7",
    "eth3d_4": "ours_h10dga_11__ggpt_dlt_h10dga_11__SC_SP__dltreproj6__matchcycle7__matchscore7",
    "tandt_4": "ours_h10dga_11__ggpt_dlt_h10dga_11__SC_SP__dltreproj6__matchcycle7__matchscore7",
    "4ddress": "ours_h10dga_11__ggpt_dlt_h10dga_11__SC_SP__dltreproj6__matchcycle7__matchscore7",
    "mvdvrk": "ours_h10dga_11__ggpt_dlt_h10dga_11__SC_SP__dltreproj6__matchcycle7__matchscore7",
}

OURS_FINAL_ANCHOR0_BY_DATASET = {
    ds: f"{method}__anchor0"
    for ds, method in OURS_FINAL_ANCHOR_BASE_BY_DATASET.items()
}

OURS_FINAL_ANCHOR10_BY_DATASET = {
    ds: f"{method}__anchor10"
    for ds, method in OURS_FINAL_ANCHOR_BASE_BY_DATASET.items()
}

ROWS = [
    Row(r"MASt3R$^\dagger$ feed-forward", "ggpt_init_h10dga_11__SC_SP"),
    Row(r"SfM scaffold", SCAFFOLD_DLT_BY_DATASET),
    Row(r"GGPT (MASt3R$^\dagger$)", GGPT_POST_BY_DATASET),
    Row(r"Naive depth completion (MASt3R$^\dagger$)", GGPT_DUMMY4_BY_DATASET),
    Row(r"MASt3R$^\dagger$ + SfM-anchored DGA", OURS_FIRST_BY_DATASET),
    Row(r"Scaffold3D (Unanchored DGA)", OURS_FINAL_ANCHOR0_BY_DATASET),
    Row(r"\rowcolor{cyan!16} Scaffold3D (ours)", OURS_FINAL_BY_DATASET),
]

METRICS = [
    ("AUC@10", lambda record: auc(record, 10)),
    ("N", lambda record: auc(record, 10, prefix="overlap@nodlt/")),
    ("M", lambda record: auc(record, 10, prefix="overlap@1/")),
    ("NM", lambda record: auc(record, 10, prefix="overlap@2p/")),
]


def _row_records(records: dict[tuple[str, str], EvalRecord]) -> list[tuple[Row, list[EvalRecord | None]]]:
    out: list[tuple[Row, list[EvalRecord | None]]] = []
    for row in ROWS:
        out.append((row, [records.get((method_for(row, ds) or "", ds)) for ds in DATASETS]))
    return out


def _metric_value(row: Row, record: EvalRecord | None, metric_label: str, metric_fn) -> float | None:
    if metric_label == "N" and row.label == r"MASt3R$^\dagger$ feed-forward":
        return None
    value = metric_fn(record)
    if metric_label == "N" and row.label == "SfM scaffold":
        if value is not None and float(value) >= 0.5:
            raise ValueError(
                f"SfM scaffold has non-negligible N AUC {value:.3f}; "
                "outside-scaffold support should be an empty/dummy artifact."
            )
        return 0.0 if value is not None else None
    return value


def _rank_styles(row_records: list[tuple[Row, list[EvalRecord | None]]]) -> dict[str, dict[str, tuple[float | None, float | None]]]:
    styles: dict[str, dict[str, tuple[float | None, float | None]]] = {ds: {} for ds in DATASETS}
    for ds_idx, ds in enumerate(DATASETS):
        for metric_label, metric_fn in METRICS:
            styles[ds][metric_label] = rank_best_second([
                _metric_value(row, records[ds_idx], metric_label, metric_fn)
                for row, records in row_records
            ])
    return styles


def _format_metric(value: float | None, best: float | None, second: float | None, metric_label: str, row: Row) -> str:
    if value is None and metric_label == "N" and row.label == r"MASt3R$^\dagger$ feed-forward":
        return r"\na"
    return format_ranked(value, best, second)


def _caption(records: dict[tuple[str, str], EvalRecord]) -> str:
    return (
        r"\caption{\textbf{SfM conditioning ablation.} "
        r"We compare simple, training-free ways to use the SfM scaffold with MASt3R$^\dagger$, the conditioning-free feed-forward predictor used by Scaffold3D, against our learned Scaffold3D predictor. "
        r"Using the scaffold only for point propagation, naive depth completion, or global alignment after feed-forward prediction is weaker overall than injecting SfM point tokens into the image decoder. "
        r"Each dataset block reports AUC@10 overall, outside SfM support (N), on monocular pixels (M), and on non-monocular pixels (NM). "
        r"M/NM labels are approximated from GT reprojection. "
        r"\na{} is used for methods not using SfM. "
        r"DGA denotes DUSt3R global alignment; Unanchored DGA removes the final SfM anchoring term. "
        r"See \cref{tab:dataset_support_stats} for the overlap and SfM-support ratios.}"
    )


def _latex_table(records: dict[tuple[str, str], EvalRecord]) -> str:
    row_records = _row_records(records)
    styles = _rank_styles(row_records)
    col_spec = "l" + (" c" + "r" * len(METRICS)) * len(DATASETS)
    dataset_header = " ".join(rf"& & \multicolumn{{{len(METRICS)}}}{{c}}{{{DATASET_LABELS[ds]}}}" for ds in DATASETS)
    cmid_rules = " ".join(
        rf"\cmidrule(lr){{{start}-{start + len(METRICS) - 1}}}"
        for start in range(3, 3 + len(DATASETS) * (len(METRICS) + 1), len(METRICS) + 1)
    )
    metric_header = " ".join([rf"& & \multicolumn{{{len(METRICS)}}}{{c}}{{\textbf{{AUC@10/N/M/NM}}}}" for _ in DATASETS])

    lines = [
        r"\begin{table*}[t]",
        r"\setlength{\tabcolsep}{2.1pt}",
        r"\centering",
        _caption(records),
        r"\vspace{0.35em}",
        r"\resizebox{\linewidth}{!}{%",
        rf"\begin{{tabular}}{{{col_spec}}}",
        r"\toprule",
        rf"\multirow[b]{{2}}{{*}}{{Method}} {dataset_header} \\",
        cmid_rules,
        rf"{metric_header} \\",
        r"\midrule",
    ]
    for row, per_dataset_records in row_records:
        rendered: list[str] = []
        for ds, record in zip(DATASETS, per_dataset_records):
            rendered.append("")
            for metric_label, metric_fn in METRICS:
                value = _metric_value(row, record, metric_label, metric_fn)
                rendered.append(_format_metric(value, *styles[ds][metric_label], metric_label, row))
        lines.append(f"{row.label} & " + " & ".join(rendered) + r" \\")
    lines.extend([
        r"\bottomrule",
        r"\vspace{-0.5cm}",
        r"\end{tabular}",
        r"}",
        r"\label{tab:pipeline_fusion_ablation}",
        r"\end{table*}",
    ])
    return "\n".join(lines)


def _print_audit(records: dict[tuple[str, str], EvalRecord]) -> None:
    for row in ROWS:
        for ds in DATASETS:
            method = method_for(row, ds)
            record = records.get((method or "", ds))
            source = "MISSING" if record is None or record.json_path is None else str(record.json_path)
            print(f"{ds:14s} {row.label:36s} {method or '':96s} {source}", file=sys.stderr)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    source_root_arg_parser(parser)
    parser.add_argument("--audit", action="store_true", help="Print method/dataset -> JSON source mapping to stderr.")
    args = parser.parse_args()

    source_roots = [Path(p) for p in (args.source_root or SOURCE_ROOTS)]
    records = load_records(source_roots, DATASETS, needed_methods(ROWS, DATASETS))
    if args.audit:
        _print_audit(records)
    sys.stdout.write(_latex_table(records) + "\n")


if __name__ == "__main__":
    main()
