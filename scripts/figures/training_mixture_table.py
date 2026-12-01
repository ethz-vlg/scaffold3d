#!/usr/bin/env python3
"""Generate the training-data mixture table for the paper appendix."""

from __future__ import annotations

ROWS = [
    (r"BlendedMVS~\cite{bmvs}", "27,324", "15.2", "3--6"),
    (r"MegaDepth~\cite{li2018megadepth}", "27,267", "15.2", "3--6"),
    (r"ARKitScenes~\cite{baruch2021arkitscenes}", "21,656", "12.1", "3--6"),
    (r"OmniWorld-Game~\cite{zhou2025omniworld}", "20,480", "11.4", "3--6"),
    (r"ScanNet++ v2~\cite{yeshwanth2023scannet++}", "18,122", "10.1", "3--6"),
    (r"Waymo~\cite{Sun_2020_CVPR_waymo}", "17,719", "9.9", "3--6"),
    (r"Habitat~\cite{szot2021habitat}", "16,959", "9.4", "3--5"),
    (r"Co3D-v2~\cite{reizenstein21common}", "11,445", "6.4", "3--6"),
    (r"WildRGBD~\cite{xia2024rgbd}", "9,091", "5.1", "3--6"),
    (r"StaticThings3D~\cite{mayer2016large}", "9,089", "5.1", "3--6"),
    (r"Virtual KITTI 2~\cite{cabon2020virtual}", "464", "0.3", "3--6"),
]


def main() -> None:
    lines = [
        r"\begin{table}[!tbp]",
        r"\setlength{\tabcolsep}{2.1pt}",
        r"\centering",
        r"\caption{\textbf{Training data mixture.} We train Scaffold3D on this training mixture. Dataset selection and approximate ratios are mainly inspired by MASt3R~\cite{mast3r_eccv24}. The table reports the number of preprocessed training samples per source dataset after filtering and the input-view range sampled during preprocessing.}",
        r"\vspace{0.35em}",
        r"\begin{tabular}{lrrc}",
        r"\toprule",
        r"Dataset & Samples & Share (\%) & Views \\",
        r"\midrule",
    ]
    for dataset, samples, share, views in ROWS:
        lines.append(f"{dataset} & {samples} & {share} & {views} " + r"\\")
    lines.extend(
        [
            r"\midrule",
            r"\textbf{Total} & \textbf{179,616} & \textbf{100.0} & 3--6 \\",
            r"\bottomrule",
            r"\end{tabular}",
            r"\label{tab:training_mixture}",
            r"\end{table}",
        ]
    )
    print("\n".join(lines))


if __name__ == "__main__":
    main()
