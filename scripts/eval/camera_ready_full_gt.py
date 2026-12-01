r"""Evaluate estimated or ground-truth geometry on the same cached scaffold support.

Example after following BENCHMARK.md (repeat with --phase estimated to compare):
  python scripts/eval/camera_ready_full_gt.py --method scaffold3d --dataset eth3d_4 --phase gt \
    --data-root data/GGPT_eval --cache-root cache/eth3d_4 --output results/full-gt --checkpoint weights/scaffold3d.safetensors
  python scripts/eval/check_full_gt_results.py results/full-gt
"""
import argparse
from pathlib import Path
import shlex
import subprocess
import sys

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))
from ggpt_evaluation.dataset_specs import DATASETS
from scripts.benchmark_scaffold3d import OMEGA_512_SHA256, TABLE, file_digest, input_tree, native_env

COUNTS = {'scannetpp_4': 29, 'eth3d_4': 26, 'tandt_4': 32, '4ddress': 24, 'mvdvrk': 23}
GROUPS = ('core', 'scaffold3d', 'ggpt_mast3r', 'ggpt_pi3', 'ggpt_pi3x', 'ggpt_vggtbase',
          'ggpt_mapanything', 'ggpt_vggtomega', 'pow3r', 'mapanything', 'pi3x', 'mvsanywhere', 'omnidc', 'omnidc_raw')


def methods_for(group, ds):
    source = 'pi3' if ds == '4ddress' else 'h10dga_11'
    if group in ('core', 'scaffold3d', 'ggpt_mast3r'):
        ggpt = 'ggpt_post_h10dga_11_pi3scaffold' if ds == '4ddress' else 'ggpt_post_h10dga_11'
        ours = f'ours_h10dga_11__ggpt_dlt_{source}'
        return {'core': f'{ggpt},{ours}', 'scaffold3d': ours, 'ggpt_mast3r': ggpt}[group]
    if group.startswith('ggpt_'):
        backend = group[5:]
        if backend == 'pi3' and ds == '4ddress':
            return 'ggpt_post_pi3'
        suffix = 'pi3scaffold' if ds == '4ddress' else 'h10scaffold'
        return f'ggpt_post_{backend}_{suffix}'
    if group == 'pow3r':
        return f'pow3r_anchored_dga__ggpt_dlt_{source}__cams_and_points'
    if group == 'mapanything':
        return f'mapanything__ggpt_dlt_{source}__cams_and_points'
    if group == 'pi3x':
        return f'pi3x__ggpt_dlt_{source}__cams_and_points_frozencams'
    if group == 'mvsanywhere':
        return f'mvsanywhere__ggpt_dlt_{source}'
    if group == 'omnidc':
        return f'omnidc_pp__ggpt_dlt_{source}'
    if group == 'omnidc_raw':
        return f'omnidc__ggpt_dlt_{source}'
    raise ValueError(group)

def run_checked():
    """Run H16 with the public runtime and the same cache for nested predictors."""
    import runpy
    import torch
    from ggpt_evaluation.methods import common, ggpt_post, ggpt_pipeline
    sys.argv = sys.argv[1:]
    cache = sys.argv[sys.argv.index('--runner_cache_root') + 1]
    oracle = '--gt_sfm_geo_input' in sys.argv
    original_init = ggpt_pipeline.GgptPipelineRunner.__init__
    def init(self, *args, **kwargs):
        # Iterative Scaffold3D otherwise chooses <output_dir>/cache instead of
        # the CLI's runner_cache_root. All methods must reuse the same scaffold.
        kwargs['disk_cache_root'] = cache
        original_init(self, *args, **kwargs)
    ggpt_pipeline.GgptPipelineRunner.__init__ = init
    original = common._prepare_geom_for_eval_input
    def checked(geom, **kwargs):
        result = original(geom, **kwargs)
        if oracle:
            assert kwargs['gt_sfm_geo_input'] and not kwargs['gt_points_at_dlt_support']
            for k, gtkey in [('camera_extrinsics', 'gt_extr4'), ('camera_intrinsics_internal', 'gt_intr_model')]:
                assert torch.equal(result[k], geom[gtkey]), k
            mask = result['dlt_mask_internal']
            valid = geom['gt_mask_model'].bool() & torch.isfinite(geom['gt_points_model']).all(dim=-1)
            assert torch.equal(mask, result['dlt_mask_internal_scaffold_support'] & valid)
            assert torch.equal(result['dlt_points_internal'][mask], geom['gt_points_model'][mask])
            assert not (mask & ~geom['dlt_mask_internal'].bool()).any()
            print('GT_INPUT_CHECK_OK', int(mask.sum()), flush=True)
        return result
    common._prepare_geom_for_eval_input = checked
    ggpt_post._prepare_geom_for_eval_input = checked
    ggpt_pipeline._prepare_geom_for_eval_input = checked
    runpy.run_path(sys.argv[0], run_name='__main__')


def command(group, ds, phase, shard, nshards, data, cache, output, checkpoint):
    folder = 'core' if group in ('scaffold3d', 'ggpt_mast3r') else group
    part = f'part{shard}' if nshards == 2 else f'part{shard}of{nshards}'
    out = output / folder / ds / phase / part
    ordinals = ','.join(map(str, range(shard + 1, COUNTS[ds] + 1, nshards)))
    argv = ['scripts/slurm/H/H16/run_h16_dataset_compare.py',
        '--dataset', ds, '--root_base', str(data),
        '--output_dir', str(out), '--runner_cache_root', str(cache),
        '--scene_ordinals', ordinals, '--methods_csv', methods_for(group, ds),
        '--eval_preprocess', 'mast3r_512x384', '--shared_eval_mask_mode', 'dense',
        '--log_to_rerun', '0', '--skip_existing']
    if ds not in ('4ddress', 'mvdvrk'):
        argv += ['--dlt_reproj', '6', '--match_cycle', '7', '--match_score', '7']
    if phase == 'gt':
        argv += ['--gt_sfm_geo_input']
    if checkpoint is not None:
        argv += ['--scaffold3d_checkpoint', str(checkpoint)]
    return [sys.executable, '-c', 'from scripts.eval.camera_ready_full_gt import run_checked; run_checked()', *argv]


def main():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument('--method', choices=GROUPS, required=True, help='core runs Scaffold3D and GGPT (MASt3R) together')
    p.add_argument('--dataset', choices=COUNTS, required=True)
    p.add_argument('--phase', choices=('estimated', 'gt'), required=True)
    p.add_argument('--shard', type=int, default=0, help='zero-based shard index')
    p.add_argument('--num-shards', type=int, default=1, help='number of jobs sharing the split (default: run all scenes)')
    p.add_argument('--data-root', type=Path, required=True, help='benchmark data prepared as in BENCHMARK.md')
    p.add_argument('--cache-root', type=Path, required=True, help='reuse one cache per dataset across methods and phases')
    p.add_argument('--output', type=Path, required=True)
    p.add_argument('--checkpoint', type=Path, help='Scaffold3D weights for rows using its predictor or scaffold')
    p.add_argument('--print-only', action='store_true')
    a = p.parse_args()
    if not (0 <= a.shard < a.num_shards <= COUNTS[a.dataset]):
        p.error(f'expected 0 <= shard < num-shards <= {COUNTS[a.dataset]}')
    if a.phase == 'gt' and a.method in ('ggpt_mapanything', 'ggpt_vggtomega'):
        p.error('this paper comparison evaluated only estimated geometry')
    data, cache, out = (path.resolve() for path in (a.data_root, a.cache_root, a.output))
    if out.is_relative_to(data) or cache.is_relative_to(data):
        p.error('place the cache and output outside the benchmark data root')
    cmd = command(a.method, a.dataset, a.phase, a.shard, a.num_shards, data, cache, out,
                  a.checkpoint.resolve() if a.checkpoint else None)
    if a.print_only:
        print(shlex.join(cmd))
        return
    split = data / DATASETS[a.dataset].rel_root
    if not split.is_dir() or input_tree(split) != TABLE['input_trees'][a.dataset]:
        p.error(f'files at {split} do not match the published split')
    post = a.method == 'core' or a.method.startswith('ggpt_')
    env = native_env(ggpt_post=post)
    if post:
        from scripts.release.dependencies.post_weights import FILENAME, verify
        verify(ROOT / 'third_party/GGPT/ckpts' / FILENAME)
    if a.method == 'ggpt_vggtomega':
        omega = Path(env.get('VGGT_OMEGA_CKPT', '')).resolve()
        if not omega.is_file() or file_digest(omega).hex() != OMEGA_512_SHA256:
            p.error('set VGGT_OMEGA_CKPT to the paper checkpoint vggt_omega_1b_512.pt')
        env['VGGT_OMEGA_CKPT'] = str(omega)
        env.pop('VGGT_OMEGA_IMAGE_RESOLUTION', None)
    subprocess.run(cmd, cwd=ROOT, env=env, check=True)


if __name__ == '__main__':
    main()
