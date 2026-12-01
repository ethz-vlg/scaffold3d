#!/usr/bin/env python3
"""Print the Scaffold runtime breakdown table."""

from __future__ import annotations


ROWS = [
    (r"\textcolor{black!55}{SfM scaffold}", r"\textcolor{black!55}{4.3}", r"\textcolor{black!55}{15.8}", r"\textcolor{black!55}{26.0}"),
    (r"Initial conditioning-free forward", "0.1", "0.6", "2.7"),
    (r"Geometry-conditioned forward", "0.1", "1.3", "6.2"),
    (r"SfM-anchored DGA", "4.3", "11.9", "37.7"),
    (r"\textcolor{black!55}{Total (including SfM scaffold)}", r"\textcolor{black!55}{9.8}", r"\textcolor{black!55}{30.6}", r"\textcolor{black!55}{74.8}"),
    (r"Total", "5.5", "14.7", "48.8"),
]


def main() -> None:
    lines = [
        r"\begin{table}[t]",
        r"\setlength{\tabcolsep}{2.1pt}",
        r"\centering",
        r"\caption{\textbf{Runtime breakdown.} Wall-clock timings for Scaffold on ETH3D, in seconds. The final SfM-anchored DGA dominates runtime at higher view counts, while the two network forwards are comparatively small. The initial conditioning-free feed-forward pass sets the scale for the injected SfM scaffold points.}",
        r"\vspace{0.35em}",
        r"\begin{tabular}{@{}lccc@{}}",
        r"\toprule",
        r"Stage & 2 views & 4 views & 8 views \\",
        r"\midrule",
    ]
    in_total_block = False
    for label, v2, v4, v8 in ROWS:
        if "Total" in label and not in_total_block:
            lines.append(r"\midrule")
            in_total_block = True
        lines.append(f"{label} & {v2} & {v4} & {v8} " + r"\\")
    lines.extend([
        r"\bottomrule",
        r"\end{tabular}",
        r"\label{tab:runtime_breakdown}",
        r"\end{table}",
    ])
    print("\n".join(lines))


if __name__ == "__main__":
    main()
