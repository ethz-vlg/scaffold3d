#!/usr/bin/env python3
"""Generate the supplementary GT-at-scaffold-support table."""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
import sys

from paper_results_archive import extract_results_archive
from table_utils import (
    DATASET_LABELS,
    DATASETS,
    PI3X_PREDICTED_CAMERAS_BY_DATASET,
    PI3X_SUBMISSION_BY_DATASET,
    SOURCE_ROOTS,
    EvalRecord,
    auc,
    load_records,
    muted_text,
    rank_best_second,
)


SCRIPT_DIR = Path(__file__).resolve().parent
REPO_ROOT = SCRIPT_DIR.parents[1]
PAPER_DIR = REPO_ROOT / "paper/GGPT2_NIPS2026"
GT_SCAFFOLD_ROOT = PAPER_DIR / "results/gt_scaffold"
LOCAL_BASELINE_ROOT = REPO_ROOT / "logs/jsons/h16_main_table_min"


@dataclass(frozen=True)
class RowSpec:
    label: str
    gt_scaffold: str | dict[str, str]
    baseline: str | dict[str, str]
    section: bool = False
    muted: bool = False


def _h10_gt(name: str) -> dict[str, str]:
    return {
        "scannetpp_4": f"{name}__ggpt_dlt_h10dga_11__SC_SP__dltreproj6__matchcycle7__matchscore7__gtpts_at_dlt",
        "eth3d_4": f"{name}__ggpt_dlt_h10dga_11__SC_SP__dltreproj6__matchcycle7__matchscore7__gtpts_at_dlt",
        "tandt_4": f"{name}__ggpt_dlt_h10dga_11__SC_SP__dltreproj6__matchcycle7__matchscore7__gtpts_at_dlt",
        "4ddress": f"{name}__ggpt_dlt_pi3__SC_SP__gtpts_at_dlt",
        "mvdvrk": f"{name}__ggpt_dlt_h10dga_11__SC_SP__gtpts_at_dlt",
    }


def _h10_base(name: str) -> dict[str, str]:
    return {
        "scannetpp_4": f"{name}__ggpt_dlt_h10dga_11__SC_SP__dltreproj6__matchcycle7__matchscore7",
        "eth3d_4": f"{name}__ggpt_dlt_h10dga_11__SC_SP__dltreproj6__matchcycle7__matchscore7",
        "tandt_4": f"{name}__ggpt_dlt_h10dga_11__SC_SP__dltreproj6__matchcycle7__matchscore7",
        "4ddress": f"{name}__ggpt_dlt_pi3__SC_SP",
        "mvdvrk": f"{name}__ggpt_dlt_h10dga_11__SC_SP",
    }


def _h10_cams_points_gt(name: str) -> dict[str, str]:
    return {
        "scannetpp_4": f"{name}__ggpt_dlt_h10dga_11__cams_and_points__SC_SP__dltreproj6__matchcycle7__matchscore7__gtpts_at_dlt",
        "eth3d_4": f"{name}__ggpt_dlt_h10dga_11__cams_and_points__SC_SP__dltreproj6__matchcycle7__matchscore7__gtpts_at_dlt",
        "tandt_4": f"{name}__ggpt_dlt_h10dga_11__cams_and_points__SC_SP__dltreproj6__matchcycle7__matchscore7__gtpts_at_dlt",
        "4ddress": f"{name}__ggpt_dlt_pi3__cams_and_points__SC_SP__gtpts_at_dlt",
        "mvdvrk": f"{name}__ggpt_dlt_h10dga_11__cams_and_points__SC_SP__gtpts_at_dlt",
    }


def _h10_cams_points_base(name: str) -> dict[str, str]:
    return {
        "scannetpp_4": f"{name}__ggpt_dlt_h10dga_11__cams_and_points__SC_SP__dltreproj6__matchcycle7__matchscore7",
        "eth3d_4": f"{name}__ggpt_dlt_h10dga_11__cams_and_points__SC_SP__dltreproj6__matchcycle7__matchscore7",
        "tandt_4": f"{name}__ggpt_dlt_h10dga_11__cams_and_points__SC_SP__dltreproj6__matchcycle7__matchscore7",
        "4ddress": f"{name}__ggpt_dlt_pi3__cams_and_points__SC_SP",
        "mvdvrk": f"{name}__ggpt_dlt_h10dga_11__cams_and_points__SC_SP",
    }


ROWS = [
    RowSpec("Monocular depth completion", "", "", section=True),
    RowSpec(r"OMNI-DC~\cite{zuo2025omni}", _h10_gt("omnidc_pp"), _h10_base("omnidc_pp")),
    RowSpec(r"Marigold-DC~\cite{viola2024marigolddc}", _h10_gt("marigolddc_pp"), _h10_base("marigolddc_pp")),
    RowSpec("Point-token propagation", "", "", section=True),
    RowSpec(r"GGPT (VGGT)~\cite{chen2026ggpt}", "ggpt_post__SC_SP__gtpts_at_dlt", "ggpt_post"),
    RowSpec(r"GGPT (Pi3)~\cite{chen2026ggpt}", "ggpt_post_pi3__SC_SP__gtpts_at_dlt", "ggpt_post_pi3__SC_SP"),
    RowSpec(r"GGPT (Pi3X)~\cite{chen2026ggpt}", "ggpt_post_pi3x__SC_SP__gtpts_at_dlt", "ggpt_post_pi3x__SC_SP"),
    RowSpec(
        r"GGPT (MASt3R$^\dagger$)~\cite{chen2026ggpt}",
        "ggpt_post_h10dga_11__SC_SP__gtpts_at_dlt",
        "ggpt_post_h10dga_11__SC_SP",
    ),
    RowSpec("Geometry-conditioned predictors", "", "", section=True),
    RowSpec(r"MVSAnywhere~\cite{izquierdo2025mvsanywhere}\textsuperscript{\S}", _h10_gt("mvsanywhere"), _h10_base("mvsanywhere")),
    RowSpec(r"MapAnything~\cite{keetha2025mapanything}", _h10_cams_points_gt("mapanything"), _h10_cams_points_base("mapanything")),
    RowSpec(
        r"Pi3X~\cite{wang2025pi3} (submission)",
        {dataset: f"{method}__gtpts_at_dlt" for dataset, method in PI3X_SUBMISSION_BY_DATASET.items()},
        PI3X_SUBMISSION_BY_DATASET,
        muted=True,
    ),
    RowSpec(
        r"Pi3X~\cite{wang2025pi3} (pred. cameras)",
        {dataset: f"{method}__gtpts_at_dlt" for dataset, method in PI3X_PREDICTED_CAMERAS_BY_DATASET.items()},
        PI3X_PREDICTED_CAMERAS_BY_DATASET,
        muted=True,
    ),
    RowSpec(r"Pow3R~\cite{pow3r_cvpr25}", _h10_cams_points_gt("pow3r_anchored_dga"), _h10_cams_points_base("pow3r_anchored_dga")),
    RowSpec(r"\rowcolor{cyan!16} Scaffold3D (ours)", _h10_gt("ours_h10dga_11"), _h10_base("ours_h10dga_11")),
]


def _method(methods: str | dict[str, str], dataset: str) -> str:
    return methods[dataset] if isinstance(methods, dict) else methods


def _baseline_roots() -> list[Path]:
    roots = [LOCAL_BASELINE_ROOT / Path(root).as_posix().lstrip("/") for root in SOURCE_ROOTS]
    return [root for root in roots if root.exists()]


def _gt_scaffold_root():
    if GT_SCAFFOLD_ROOT.exists():
        return GT_SCAFFOLD_ROOT, None
    archive_root, tmpdir = extract_results_archive()
    extracted = archive_root / "paper/GGPT2_NIPS2026/results/gt_scaffold"
    if not extracted.exists():
        raise RuntimeError("ggpt_results_jsons.tar.zst did not contain paper/GGPT2_NIPS2026/results/gt_scaffold/.")
    return extracted, tmpdir


def _needed_methods() -> set[str]:
    methods: set[str] = set()
    for row in ROWS:
        if row.section:
            continue
        for dataset in DATASETS:
            methods.add(_method(row.gt_scaffold, dataset))
            methods.add(_method(row.baseline, dataset))
    return methods


def _rank_styles(gt_scaffold: dict[tuple[str, str], EvalRecord]) -> dict[str, tuple[float | None, float | None]]:
    styles = {}
    for dataset in DATASETS:
        values = []
        for row in ROWS:
            if row.section or row.muted:
                continue
            values.append(auc(gt_scaffold.get((_method(row.gt_scaffold, dataset), dataset)), 10))
        styles[dataset] = rank_best_second(values)
    return styles


def _format_cell(
    value: float | None,
    base: float | None,
    best: float | None,
    second: float | None,
    *,
    muted: bool = False,
) -> str:
    if value is None:
        return muted_text("X") if muted else "X"
    value_text = f"{value:.1f}"
    if not muted and round(value, 1) == best:
        value_text = rf"\B{{{value_text}}}"
    elif not muted and round(value, 1) == second:
        value_text = rf"\U{{{value_text}}}"
    delta = "" if base is None else f" ({value - base:+.1f})"
    text = value_text + delta
    return muted_text(text) if muted else text


def main() -> None:
    methods = _needed_methods()
    gt_scaffold_root, gt_tmpdir = _gt_scaffold_root()
    gt_scaffold = load_records([gt_scaffold_root], DATASETS, methods)
    baseline = load_records(_baseline_roots(), DATASETS, methods)
    styles = _rank_styles(gt_scaffold)
    dataset_header = " & ".join(DATASET_LABELS[dataset] for dataset in DATASETS)

    lines = [
        r"\begin{table*}[!tbp]",
        r"\setlength{\tabcolsep}{3.0pt}",
        r"\centering",
        r"\caption{\textbf{Ground-truth scaffold points.} We replace the estimated SfM scaffold points by ground-truth points at the same scaffold-supported pixels, while keeping the same cameras and evaluation protocol as \cref{tab:main_h16_results}. Each cell reports AUC@10 with the change relative to the estimated-SfM scaffold. This isolates the effect of scaffold point accuracy from the downstream conditioning mechanism.}",
        r"\vspace{0.35em}",
        r"\resizebox{\linewidth}{!}{%",
        r"\begin{tabular}{lccccc}",
        r"\toprule",
        rf"Method & {dataset_header} \\",
        r"\midrule",
    ]
    first_section = True
    for row in ROWS:
        if row.section:
            if not first_section:
                lines.append(r"\midrule")
            lines.extend([r"\addlinespace[0.15em]", rf"\multicolumn{{6}}{{l}}{{\emph{{{row.label}}}}} \\", r"\midrule"])
            first_section = False
            continue
        rendered = []
        for dataset in DATASETS:
            gt_method = _method(row.gt_scaffold, dataset)
            base_method = _method(row.baseline, dataset)
            value = auc(gt_scaffold.get((gt_method, dataset)), 10)
            base = auc(baseline.get((base_method, dataset)), 10)
            rendered.append(_format_cell(value, base, *styles[dataset], muted=row.muted))
        label = muted_text(row.label) if row.muted else row.label
        lines.append(f"{label} & " + " & ".join(rendered) + r" \\")
    lines.extend([
        r"\bottomrule",
        r"\end{tabular}",
        r"}",
        r"\label{tab:gt_scaffold_points}",
        r"\end{table*}",
    ])
    sys.stdout.write("\n".join(lines) + "\n")
    if gt_tmpdir is not None:
        gt_tmpdir.cleanup()


if __name__ == "__main__":
    main()
