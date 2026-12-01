# Prepare OmniWorld-Game

Try one sequence first: the download below is about 97 MiB and produces two four-view training examples. Run from the repository root in the [training environment](../../TRAINING.md), using data under the [provider’s terms](https://huggingface.co/datasets/InternRobotics/OmniWorld#license).

```bash
set -eu
WORK=$(mktemp -d)
scene=1e527547f893
out="$WORK/prepared"
export OPENCV_IO_ENABLE_OPENEXR=1
hf download InternRobotics/OmniWorld --repo-type dataset --revision 4e34897a2fcf8e1cc44b1ae8d2bbd0188c8f2841 \
  --include 'metadata/omniworld_game_metadata.csv' --include "videos/OmniWorld-Game/$scene/*_rgb_*.tar.gz" \
  --include "annotations/OmniWorld-Game/$scene/*_depth_*.tar.gz" --include "annotations/OmniWorld-Game/$scene/*_others.tar.gz" \
  --local-dir "$WORK/raw"
csv="$WORK/raw/metadata/omniworld_game_metadata.csv"
python -m dust3r.datasets_preprocess.extract_omniworld_game --raw_dir "$WORK/raw" --output_dir "$WORK/extracted"
python -m dust3r.datasets_preprocess.preprocess_omniworld --omniworld_dir "$WORK/extracted" --output_dir "$out" \
  --metadata_csv "$csv" --source_subset OmniWorld-Game --metadata_filename omniworld_game_all_splits.npz \
  --frame_stride 1 --max_frames_per_split 32 --z_far_m 72 --skip_invalid_camera_splits 1
python -m scripts.precompute.owg_train_index "$out" "$csv"
```

The last command excludes each sequence’s designated test splits. Use the resulting training index, not the all-splits index, to draw two examples:

```bash
DRAW="$WORK/draw"
python -m scripts.precompute.build_manifest --out_root "$DRAW" --max_samples 2 --batch_size 2 \
  --num_workers 0 --batch_workers 1 --seed 720 \
  --dataset "2 @ OmniWorldGame(ROOT='$out',metadata_filename='omniworld_game_train.npz',split='train',resolution=[(512,384)],num_views=[4],n_corres=8192,nneg=0.5)"
```

Continue in the same shell to [build both scaffold caches and check a training pair](FINAL_MIX.md#build-the-scaffold-caches).

For the **full mixture**, use a new work directory on a data volume instead of temporary storage, set `scene='*'` and `out="$PREPARED/omniworld_game_full_mf32_zfar72"` in the first block, then use the [full-mixture command](FINAL_MIX.md) in place of the two-example draw.
