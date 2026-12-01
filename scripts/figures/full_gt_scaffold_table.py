"""Render the complete GT-camera/GT-point study, refusing partial results."""
import json
import sys
from pathlib import Path

from paper_results_archive import extract_results_archive
from table_utils import DATASETS, DATASET_LABELS, SOURCE_ROOTS, load_records, auc

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / 'scripts/eval'))
from check_full_gt_results import collect, COUNTS

RESULTS = ROOT / 'paper/GGPT2_NIPS2026/results/camera_ready_20261107'
ROWS = [
    ('Monocular depth completion', None, None),
    (r'OMNI-DC~\cite{zuo2025omni}', 'omnidc_raw', 'omnidc__'),
    (r'\quad + SfM overwrite', 'omnidc', 'omnidc_pp'),
    ('Point-token propagation', None, None),
    (r'GGPT (VGGT)~\cite{chen2026ggpt}', 'ggpt_vggtbase', 'ggpt_post_vggtbase'),
    (r'GGPT (Pi3)~\cite{chen2026ggpt}', 'ggpt_pi3', 'ggpt_post_pi3'),
    (r'GGPT (Pi3X)~\cite{chen2026ggpt}', 'ggpt_pi3x', 'ggpt_post_pi3x'),
    (r'GGPT (MASt3R$^\dagger$)~\cite{chen2026ggpt}', 'core', 'ggpt_post_h10dga_11'),
    ('Geometry-conditioned predictors', None, None),
    (r'MVSAnywhere~\cite{izquierdo2025mvsanywhere}\textsuperscript{\S}', 'mvsanywhere', 'mvsanywhere'),
    (r'MapAnything~\cite{keetha2025mapanything}', 'mapanything', 'mapanything'),
    (r'Pi3X~\cite{wang2025pi3}', 'pi3x', 'pi3x'),
    (r'Pow3R~\cite{pow3r_cvpr25}', 'pow3r', 'pow3r_anchored_dga'),
    (r'\rowcolor{cyan!16} Scaffold3D (ours)', 'core', 'ours_h10dga_11'),
]


def main():
    records, sources = collect(RESULTS / 'full_gt')
    selected = {}
    for label, group, prefix in ROWS:
        if group is None:
            continue
        for ds in DATASETS:
            keys = [k for k in records if k[:3] == (group, ds, 'gt') and k[3].startswith(prefix)]
            assert len(keys) == 1, (group, ds, 'missing or ambiguous GT result')
            key = keys[0]
            assert len(records[key]) == COUNTS[ds], (key, 'incomplete')
            selected[label, ds] = key

    archive, temp = extract_results_archive()
    try:
        roots = [archive / 'logs/jsons/h16_main_table_min' / p.lstrip('/') for p in SOURCE_ROOTS]
        baselines = load_records(roots, DATASETS, {k[3] for k in selected.values()})
        cells = {}
        for (label, ds), key in selected.items():
            scenes = records[key]
            value = sum(scenes.values()) / len(scenes)
            paired = records.get((key[0], ds, 'estimated', key[3]))
            if key[0] == 'core' and key[3].startswith('ggpt_post') and ds != 'mvdvrk':
                folder = RESULTS / ('ggpt4d/standard' if ds == '4ddress' else f'ggpt_verified/{ds}/standard')
                paired = {}
                for path in folder.glob('part*/ggpt_post*.json'):
                    data = json.loads(path.read_text())
                    assert data['model'] == key[3], path
                    for scene, metrics in data['per_scene'].items():
                        assert scene not in paired, path
                        paired[scene] = metrics[f"points/auc@10{data['unit']}(%)"]
            if paired is not None:
                assert paired.keys() == scenes.keys(), (key, 'unmatched baseline scenes')
                base = sum(paired.values()) / len(paired)
            else:
                record = baselines.get((key[3], ds))
                assert record is not None and record.scene_count == COUNTS[ds], (key, 'missing baseline')
                data = json.loads(record.json_path.read_text())
                assert data['per_scene'].keys() == scenes.keys(), (key, 'unmatched archived scenes')
                base = auc(record, 10)
                print('Archived baseline:', record.json_path.relative_to(archive), file=sys.stderr)
            cells[label, ds] = value, value - base
        ranks = {ds: sorted({round(v[0], 1) for (label, d), v in cells.items() if d == ds}, reverse=True)[:2] for ds in DATASETS}
        lines = [r'\begin{table*}[!htbp]', r'\setlength{\tabcolsep}{3.0pt}', r'\centering',
            r'\caption{\textbf{Ground-truth scaffold geometry.} We replace scaffold points, camera poses, and intrinsics with ground truth, retaining the original scaffold-support pixels where ground truth is valid. Each cell reports AUC@10 and its change from the corresponding estimated-scaffold evaluation. All methods use the same dataset-specific scaffold support, including GGPT. OMNI-DC is reported with and without scaffold-depth overwrite.}',
            r'\resizebox{\linewidth}{!}{%', r'\begin{tabular}{lccccc}', r'\toprule',
            'Method & ' + ' & '.join(DATASET_LABELS[d] for d in DATASETS) + r' \\']
        for label, group, prefix in ROWS:
            if group is None:
                lines.extend([r'\midrule', r'\addlinespace[0.15em]', rf'\multicolumn{{6}}{{l}}{{\emph{{{label}}}}} \\', r'\midrule'])
                continue
            row = []
            for ds in DATASETS:
                value, delta = cells[label, ds]
                rendered = f'{value:.1f}'
                if round(value, 1) == ranks[ds][0]:
                    rendered = rf'\B{{{rendered}}}'
                elif round(value, 1) == ranks[ds][1]:
                    rendered = rf'\U{{{rendered}}}'
                row.append(rendered + f' ({delta:+.1f})')
            lines.append(label + ' & ' + ' & '.join(row) + r' \\')
        lines.extend([r'\bottomrule', r'\end{tabular}', '}', r'\label{tab:gt_scaffold_points}', r'\end{table*}'])
        print('\n'.join(lines))
    finally:
        temp.cleanup()


if __name__ == '__main__':
    main()
