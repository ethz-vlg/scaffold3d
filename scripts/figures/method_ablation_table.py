#!/usr/bin/env python3
"""Print the model-development ablation table.

These controlled development runs live in archived eval roots with different
run names and protocols than the current main-table scripts, so the audited
values are kept explicitly here.
"""

from __future__ import annotations

from dataclasses import dataclass


DATASETS = [
    (r"\dsid{ScanNet++$_4$}", "scannetpp_4"),
    (r"\dscd{ETH3D$_4$}", "eth3d_4"),
    (r"\dscd{T\&T$_4$}", "tandt_4"),
]

METRICS = ("1", "5", "10")


@dataclass(frozen=True)
class Row:
    label: str
    values: dict[str, tuple[float, float, float]]
    source: str
    selected: bool = False


SECTIONS: list[tuple[str, list[Row]]] = [
    (
        "Token fusion (first sweep)",
        [
            Row(
                "Append point tokens as extra tokens",
                {
                    "scannetpp_4": (20.3, 49.5, 64.6),
                    "eth3d_4": (5.6, 21.3, 34.0),
                    "tandt_4": (4.8, 20.3, 33.7),
                },
                "ggpt_eval_runs_512_h02_gt_iter02_20260228_192131 / "
                "H02v4_01_base.002_GT",
            ),
            Row(
                "Mask image tokens at point locations",
                {
                    "scannetpp_4": (15.5, 43.7, 59.4),
                    "eth3d_4": (6.5, 21.9, 35.3),
                    "tandt_4": (4.1, 17.5, 30.3),
                },
                "ggpt_eval_runs_512_h02_gt_iter02_20260228_192131 / "
                "H02v4_08_mask20_50.002_GT",
            ),
            Row(
                "Replace image tokens with point tokens",
                {
                    "scannetpp_4": (17.6, 49.3, 65.5),
                    "eth3d_4": (7.4, 26.5, 40.6),
                    "tandt_4": (5.9, 24.1, 38.9),
                },
                "ggpt_eval_runs_512_h02_gt_iter02_20260228_192131 / "
                "H02v4_10_replace20_50.002_GT",
            ),
            Row(
                "Add point tokens to image tokens",
                {
                    "scannetpp_4": (25.7, 59.4, 72.8),
                    "eth3d_4": (11.6, 37.1, 53.6),
                    "tandt_4": (11.7, 35.2, 50.6),
                },
                "ggpt_eval_h02v4_10_vs_14_gt_easy3_avgdis_20260304_235517 / "
                "H02v4_14_add_always.001_GT",
                selected=True,
            ),
        ],
    ),
    (
        "Token fusion (second sweep)",
        [
            Row(
                "Replace image tokens with point tokens",
                {
                    "scannetpp_4": (27.1, 59.4, 71.9),
                    "eth3d_4": (12.5, 37.0, 52.6),
                    "tandt_4": (14.6, 38.9, 54.2),
                },
                "ggpt_eval_h04_ckpt3_fastfill_1588852 / H04v4_01_nodrop.001_GT",
            ),
            Row(
                "Replace image tokens + point-token dropout",
                {
                    "scannetpp_4": (25.0, 58.8, 72.3),
                    "eth3d_4": (12.6, 36.8, 52.7),
                    "tandt_4": (13.4, 38.3, 53.7),
                },
                "ggpt_eval_h04_ckpt3_fastfill_1588852 / H04v4_00_replace05_90N.001_GT",
            ),
            Row(
                "Gate image/point tokens",
                {
                    "scannetpp_4": (20.8, 56.4, 71.4),
                    "eth3d_4": (18.1, 47.1, 62.3),
                    "tandt_4": (16.4, 43.2, 58.6),
                },
                "ggpt_eval_h04_ckpt3_fastfill_1588852 / H04v4_03_gate_always.001_GT",
            ),
            Row(
                "Add point tokens to image tokens",
                {
                    "scannetpp_4": (29.8, 61.3, 74.0),
                    "eth3d_4": (20.3, 50.1, 64.6),
                    "tandt_4": (18.5, 45.9, 60.5),
                },
                "ggpt_eval_h04_ckpt3_fastfill_1588852 / H04v4_04_add_always.001_GT",
                selected=True,
            ),
        ],
    ),
    (
        "Point-token capacity",
        [
            Row(
                "Unaggregated point tokens (768 points)",
                {
                    "scannetpp_4": (5.2, 31.3, 52.3),
                    "eth3d_4": (4.2, 30.3, 52.4),
                    "tandt_4": (9.8, 46.9, 66.8),
                },
                "F03v2.005 pairwise Regr3D(avg_dis)",
            ),
            Row(
                "Patch-aggregated point tokens (all points)",
                {
                    "scannetpp_4": (5.6, 32.0, 52.9),
                    "eth3d_4": (4.0, 30.9, 52.8),
                    "tandt_4": (10.7, 47.0, 66.7),
                },
                "F03v3.005 pairwise Regr3D(avg_dis)",
            ),
            Row(
                r"Patch aggregation + point self-attention",
                {
                    "scannetpp_4": (5.3, 32.6, 53.6),
                    "eth3d_4": (4.9, 32.8, 54.1),
                    "tandt_4": (11.5, 48.8, 67.9),
                },
                "F03v4.005 pairwise Regr3D(avg_dis)",
                selected=True,
            ),
        ],
    ),
    (
        "Sparse-input curriculum",
        [
            Row(
                "Real SfM from start",
                {
                    "scannetpp_4": (17.4, 48.1, 64.2),
                    "eth3d_4": (8.3, 28.2, 41.8),
                    "tandt_4": (6.1, 23.2, 36.6),
                },
                "ggpt_eval_h05h06_direct_ablations_iter_sweep_all5_1605606 / "
                "H05v4_10_add_gt000_direct.001_mpsfm_i01",
            ),
            Row(
                r"GT-overlap pretrain $\rightarrow$ real SfM",
                {
                    "scannetpp_4": (20.3, 51.9, 67.2),
                    "eth3d_4": (11.5, 33.7, 48.3),
                    "tandt_4": (11.7, 34.0, 48.9),
                },
                "selected_sources_h05_i0_i4_main_baselines_20260309 / "
                "H05v4_09_add_gt050_predscale.002_mpsfm_i01",
                selected=True,
            ),
        ],
    ),
]


def _rank_styles(rows: list[Row]) -> dict[tuple[str, int], tuple[float | None, float | None]]:
    styles: dict[tuple[str, int], tuple[float | None, float | None]] = {}
    for _, dataset in DATASETS:
        for metric_idx in range(len(METRICS)):
            unique = sorted({round(row.values[dataset][metric_idx], 1) for row in rows}, reverse=True)
            styles[(dataset, metric_idx)] = (
                unique[0] if unique else None,
                unique[1] if len(unique) > 1 else None,
            )
    return styles


def cells(
    values: tuple[float, float, float],
    *,
    dataset: str,
    styles: dict[tuple[str, int], tuple[float | None, float | None]],
) -> list[str]:
    rendered: list[str] = []
    for metric_idx, value in enumerate(values):
        text = f"{value:.1f}"
        best, second = styles[(dataset, metric_idx)]
        rounded = round(value, 1)
        if best is not None and rounded == best:
            rendered.append(rf"\B{{{text}}}")
        elif second is not None and rounded == second:
            rendered.append(rf"\U{{{text}}}")
        else:
            rendered.append(text)
    return rendered


def row_label(row: Row) -> str:
    return row.label


def main() -> None:
    total_cols = 1 + 4 * len(DATASETS)
    dataset_header = " ".join(rf"& & \multicolumn{{3}}{{c}}{{{label}}}" for label, _ in DATASETS)
    cmid_rules = " ".join(rf"\cmidrule(lr){{{start}-{start + 2}}}" for start in range(3, 3 + 4 * len(DATASETS), 4))
    metric_header = " ".join([r"& & \multicolumn{3}{c}{\textbf{AUC@1/5/10}}"] * len(DATASETS))

    lines = [
        r"\begin{table*}[!h]",
        r"\setlength{\tabcolsep}{2.1pt}",
        r"\centering",
        r"\caption{\textbf{Model-development ablations.} We report development runs that isolate key choices in Scaffold3D. Each dataset block reports AUC at 1, 5, and 10 cm. The controlled blocks motivate adding point tokens to image tokens, aggregating point tokens so the model can use all available SfM points, and pretraining with GT-overlap points before real SfM. These ablations use earlier training configurations than the final model (e.g., smaller training and data scale, different source of SfM scaffold), but are comparable within each block. Cyan rows indicate the selected design choices. Best and second-best results within each block are \B{bold} and \U{underlined}.}",
        r"\vspace{0.35em}",
        r"\begin{tabular}{l" + " crrr" * len(DATASETS) + r"}",
        r"\toprule",
        rf"\multirow[b]{{2}}{{*}}{{Variant}} {dataset_header} \\",
        cmid_rules,
        metric_header + r" \\",
        r"\midrule",
    ]
    for section_idx, (section, rows) in enumerate(SECTIONS):
        if section_idx:
            lines.append(r"\midrule")
        lines.append(rf"\multicolumn{{{total_cols}}}{{l}}{{\emph{{{section}}}}} \\")
        lines.append(r"\midrule")
        styles = _rank_styles(rows)
        for row in rows:
            lines.append(f"% source: {row.source}")
            values: list[str] = []
            for _, dataset in DATASETS:
                values.append("")
                values.extend(cells(row.values[dataset], dataset=dataset, styles=styles))
            row_prefix = r"\rowcolor{cyan!16} " if row.selected else ""
            lines.append(f"{row_prefix}{row_label(row)} & " + " & ".join(values) + r" \\")
    lines.extend(
        [
            r"\bottomrule",
            r"\end{tabular}",
            r"\label{tab:model_development_ablations}",
            r"\end{table*}",
        ]
    )
    print("\n".join(lines))


if __name__ == "__main__":
    main()
