# Prepare stage-4 validation data

These are **validation-only** inputs to the [final-stage trainer](../../TRAINING.md), not training sources. The original run used the GGPT benchmark splits for monitoring; validation loss is not a Table 1 reconstruction metric or evaluation on a previously untouched test set. There is no MV-dVRK validation root in this trainer.

| Key          | Input under GGPT data root | Scenes | Output under precomputed root |
|:-------------|:---------------------------|-------:|:------------------------------|
| scannetpp_4  | ind_data/scannetpp/4       |     29 | test_h10_scannetpp_4          |
| eth3d_4      | ind_data/eth3d/4           |     26 | test_h10_eth3d_4              |
| tandt_4      | ind_data/tandt/4           |     32 | test_h10_tandt_4              |
| 4ddress      | ood_data/4ddress           |     24 | test_h10_4ddress              |

**Split caveat:** ETH3D, Tanks & Temples and 4D-DRESS are not among the eleven final-stage training sources. ScanNet++ is. In the available ScanNet++ prepared training index, we independently matched RGB content and camera poses for at least 23 validation views from 15 of the 29 sequences. These images are eligible training-pair endpoints, not evidence that the historical run actually sampled them. Do not describe all four as disjoint from final-stage training. To establish strict scene exclusion for a *new* training experiment, obtain the complete source-scene mapping for the GGPT sequences and exclude those scenes from the training source before building draws. Do not change the published validation IDs or treat hashed sequence IDs as original ScanNet++ scene IDs.

## Prepare

From the release root, use the [training environment](../../TRAINING.md) and the GGPT/RoMaV2/VGGT dependencies from [INSTALL.md](../../INSTALL.md). Set GGPT_DATA to the extracted benchmark parent and PRECOMPUTED to the parent of your new stage-4 roots. The preparation script checks the exact scene IDs and full input-tree hashes in the benchmark config. If necessary, fetch just the four public splits, subject to the individual datasets' terms:

```bash
set -euo pipefail
: "${GGPT_DATA:?set the extracted benchmark parent}" "${PRECOMPUTED:?set your precomputed parent}"
: "${SCAFFOLD3D_RUNTIME:?set the installed RGB/SfM runtime}"
export GGPT_DATA OPENCV_IO_ENABLE_OPENEXR=1
export PYTHONPATH="$PWD:$PWD/third_party/GGPT/RoMaV2/src:$SCAFFOLD3D_RUNTIME/site-packages${PYTHONPATH:+:$PYTHONPATH}"
export TORCH_HOME="$SCAFFOLD3D_RUNTIME/torch"
python -c "from huggingface_hub import snapshot_download; import os; snapshot_download('YutongGoose/GGPT_eval', repo_type='dataset', revision='b947b657f277b68141631d724983d933ad579ddb', allow_patterns=['ind_data/scannetpp/4/*','ind_data/eth3d/4/*','ind_data/tandt/4/*','ood_data/4ddress/*'], local_dir=os.environ['GGPT_DATA'])"
for split in scannetpp_4 eth3d_4 tandt_4 4ddress; do
  python -m scripts.precompute.prepare_final_validation --split "$split" \
    --data-root "$GGPT_DATA" --precomputed "$PRECOMPUTED"
done
```

Each input scene contains contiguous zero-based images/000000.jpg and depths/000000.npy etc., extrinsics.npy (world-to-camera, N x 4 x 4) and intrinsics.npy (N x 3 x 3). Do not flatten the directories. The native loader reads depth and cameras to generate supervision and correspondences; these are not additional training examples. It keeps four views, selecting by camera baseline when 4D-DRESS offers more than four. This is the historical validation view selection, not a claim that the whole validation pipeline is RGB-only.

The commands call the unmodified native build_manifest (MASt3R GGPTEval, test, 512 x 384, rotate to landscape, dataset seed 72, sampler seed 0, 8192 correspondences, 0.5 negative fraction). Full mode uses one full-size batch per split as in H10; it uses fewer workers. Native precompute_ggptsfm then generates dense DLT using VGGT point head, RoMaV2-base, **estimated per-view PINHOLE** cameras. Do not enable known intrinsics or shared cameras. The historical builder also wrote sparse BA caches; the final validation loader only reads shard_all/ggptsfm_dlt. The recipe checks full ID coverage and refuses existing destination directories or missing caches. A skip is not a successful split; investigate rather than substituting GT or dropping the scene. A failed destination is kept for inspection. Choose a fresh parent to retry.

After preparation each validation directory contains index.jsonl, index_meta.json, samples/*.pt and shard_all/ggptsfm_dlt/*.pt. Place these four directories alongside (not inside) train_epoch00_h10_nomapillary_owg20480 for the trainer. Never combine test_h10_* records with the training manifest.

## Bounded check

To check the pipeline without building the full splits, run one real example from each of two datasets with your Scaffold3D checkpoint. These small draws stay in a separate `smoke/` directory.

```bash
set -euo pipefail
: "${CHECKPOINT:?set the release scaffold3d.safetensors}" "${SCRATCH:?set a private output parent}"
for split in eth3d_4 tandt_4; do
  python -m scripts.precompute.prepare_final_validation --smoke-one --split "$split" \
    --data-root "$GGPT_DATA" --precomputed "$SCRATCH"
done
python tests/smoke_validation_draw.py --precomputed "$SCRATCH/smoke" \
  --checkpoint "$CHECKPOINT" --splits eth3d_4 tandt_4
```

The check uses the configured first stored pair, the test criterion, symmetrized two-pass forwards, and the two explicitly named validation backends: gt (an oracle), then ggptsfm-precomputed (estimated DLT with no fallback). It uses eval mode and no gradients, optimizer, logging service or weight writes. New draws/losses are not an assertion of bit-identical historical samples or model retraining.
