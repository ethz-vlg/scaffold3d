# Prepare the final-stage training mixture

If this is your first run, [download one OmniWorld sequence and prepare two examples](OMNIWORLD_GAME.md) before allocating storage for the full mixture. For the full run, follow the source instructions below and put the eleven prepared training roots under one directory (symlinks are fine).

<details><summary>Download and preprocess the eleven training sources</summary>

Start in the release root. Obtain each dataset from its provider under its own terms. Set `RAW`, `PREPARED` and `PAIRS` to absolute directories for raw data, prepared data and the [DUSt3R pair lists](https://github.com/naver/dust3r#datasets), respectively. The scripts below use the following source layouts:

| Source | What to download or extract |
|---|---|
| [Co3D-v2](https://github.com/facebookresearch/co3d/tree/eb51d75) | Run the provider’s `co3d/download_dataset.py --download_folder "$RAW/co3d"` for the **full** dataset, not its single-sequence subset. |
| [ARKitScenes](https://github.com/apple/ARKitScenes/tree/7283761) | Download raw `lowres_depth`, `lowres_wide.traj`, `vga_wide` and `vga_wide_intrinsics`; point the converter at the directory containing `Training/`. Unzip [arkitscenes_pairs.zip](https://download.europe.naverlabs.com/ComputerVision/DUSt3R/arkitscenes_pairs.zip) under `$PAIRS`. Install `numpy-quaternion` for this converter. |
| [ScanNet++ v2](https://scannetpp.mlsg.cit.tum.de/scannetpp/) | Request access, download the meshes, camera reconstructions and images, and extract the iPhone RGB and masks with the [official toolbox](https://github.com/scannetpp/scannetpp). Unzip the **v2** [pair lists](https://download.europe.naverlabs.com/ComputerVision/DUSt3R/scannetpp_v2_pairs.zip) under `$PAIRS`. The [converter used in training](https://github.com/naver/dust3r/blob/4c24a6ebf04809f2cfe59915e51779c8984aaa40/datasets_preprocess/preprocess_scannetpp.py) requires `pyrender` and a working OpenGL/EGL renderer. |
| [BlendedMVS](https://github.com/YoYo000/BlendedMVS/releases) | Combine the scene directories from BlendedMVS, BlendedMVS+ and BlendedMVS++ under `$RAW/blendedmvs`. |
| [MegaDepth](https://www.cs.cornell.edu/projects/megadepth/) | Take both MegaDepth v1 and its SfM archive; under each scene ID, place the `dense*` RGB/depth directories alongside `sparse/manhattan/` with the camera files. Install `h5py` for this converter. |
| [StaticThings3D](https://github.com/lmb-freiburg/robustmvd/blob/627dffe/rmvd/data/scripts/download_staticthings3d.sh) | Use the provider’s script from its `rmvd/data` directory to download both image passes, depths, intrinsics and poses under one root. |
| [Waymo Open](https://waymo.com/open/download/) | Obtain the **v1.4.2 Perception** training TFRecords named in the `scenes` array of `waymo_pairs.npz` (189 segments); point the converter at their directory. Use a separate Linux x86-64 environment with PyTorch, torchvision, OpenCV and Waymo’s TensorFlow 2.12 reader (`waymo-open-dataset-tf-2-12-0==1.6.4`). |
| [WildRGB-D](https://github.com/wildrgbd/wildrgbd/tree/6c16e92) | Run the provider’s `python download.py --cat all`; each extracted category needs the scene folders and both `camera_eval_list.json` and `nvs_list.json`. |
| [Virtual KITTI 2](https://europe.naverlabs.com/research/computer-vision/proxy-virtual-worlds-vkitti-2/) | Place the v2.0.3 RGB, depth and text-ground-truth tar archives under `$RAW/virtualkitti2/raw_archives/`; do not extract them. |
| Habitat / OmniWorld-Game | Follow the [Habitat rendering and scene-list steps](../../dust3r/datasets_preprocess/habitat/README.md) and [OmniWorld download, extraction and train split](OMNIWORLD_GAME.md). |

Use the output names below so the mixture loader finds each dataset. Four loaders read a DUSt3R pair file directly from the prepared directory; the other converters write their own training indices.

```bash
mkdir -p "$PREPARED"
P=dust3r/datasets_preprocess
export PYTHONPATH="$PWD${PYTHONPATH:+:$PYTHONPATH}" OPENCV_IO_ENABLE_OPENEXR=1
base=https://download.europe.naverlabs.com/ComputerVision/DUSt3R
for item in blendedmvs/blendedmvs_pairs.npy megadepth/megadepth_pairs.npz staticthings3d/staticthings_pairs.npy waymo_open_dataset_v_1_4_2/waymo_pairs.npz; do
  mkdir -p "$PREPARED/${item%/*}"
  curl -fL --retry 2 "$base/${item##*/}" -o "$PREPARED/$item"
done
python "$P/preprocess_co3d.py" --co3d_dir "$RAW/co3d" --output_dir "$PREPARED/co3d"
python "$P/preprocess_arkitscenes.py" --arkitscenes_dir "$RAW/arkitscenes/raw" --precomputed_pairs "$PAIRS/arkitscenes_pairs" --output_dir "$PREPARED/arkitscenes"
PYOPENGL_PLATFORM=egl python "$P/preprocess_scannetpp.py" --scannetpp_dir "$RAW/scannetpp" --precomputed_pairs "$PAIRS/scannetpp_v2_pairs" --output_dir "$PREPARED/scannetpp"
python "$P/preprocess_blendedMVS.py" --blendedmvs_dir "$RAW/blendedmvs" --precomputed_pairs "$PREPARED/blendedmvs/blendedmvs_pairs.npy" --output_dir "$PREPARED/blendedmvs"
python "$P/preprocess_megadepth.py" --megadepth_dir "$RAW/megadepth" --precomputed_pairs "$PREPARED/megadepth/megadepth_pairs.npz" --output_dir "$PREPARED/megadepth"
python "$P/preprocess_staticthings3d.py" --StaticThings3D_dir "$RAW/staticthings3d" --precomputed_pairs "$PREPARED/staticthings3d/staticthings_pairs.npy" --output_dir "$PREPARED/staticthings3d"
python "$P/preprocess_wildrgbd.py" --wildrgbd_dir "$RAW/wildrgbd" --output_dir "$PREPARED/wildrgbd"
python "$P/preprocess_virtualkitti2.py" --virtualkitti2_dir "$RAW/virtualkitti2" --camera_id 0 --seed 72 --output_dir "$PREPARED/virtualkitti2"
# In the separate Waymo environment, from the same release root:
python "$P/preprocess_waymo.py" --waymo_dir "$RAW/waymo_open_dataset_v_1_4_2/training" --precomputed_pairs "$PREPARED/waymo_open_dataset_v_1_4_2/waymo_pairs.npz" --output_dir "$PREPARED/waymo_open_dataset_v_1_4_2"
```

</details>

We tested small raw samples for eight sources; for Habitat, MegaDepth and Waymo, we verified training from prepared data but did not repeat raw preprocessing.

## Draw the full mixture

Back in the training environment, set `PREPARED` to the parent of those eleven directories:

```bash
DRAW=/data/precomputed/train_epoch00_h10_nomapillary_owg20480
python -m scripts.precompute.build_manifest --final-mix "$PREPARED" --out_root "$DRAW" \
  --seed 720 --num_workers 2 --batch_workers 1
```

Choose a new output directory. The command writes one manifest and checks that its 179,616 samples match **every source count in Table B2**; it draws new views, crops and correspondences, not the paper's original examples. It keeps batches of 32 at one resolution and view count, using 3–6 views (3–5 for Habitat) and resolutions (width, height) of (512,384), (512,336), (512,288), (512,240) and (512,160).

Supply training indices rather than mixed train/test indices: the ScanNet++, Waymo and Virtual KITTI loaders do not filter held-out scenes for you. Keep the validation directories separate and see the [ScanNet++ overlap caveat](FINAL_VALIDATION.md).

## Build the scaffold caches

Set `DRAW` to your new mixture or the two-example draw above. Build one cache that estimates intrinsics and another that uses the provided training intrinsics; the first run also fetches [VGGT-1B](https://huggingface.co/facebook/VGGT-1B/tree/860abec7937da0a4c03c41d3c269c366e82abdf9). Use the CUDA environment and matcher weights from [installation](../../INSTALL.md).

```bash
set -euo pipefail
: "${DRAW:?set to the NEW completed draw}" "${SCAFFOLD3D_RUNTIME:?set to the installed RGB/SfM runtime}"
export PYTHONPATH="$PWD/third_party/GGPT/RoMaV2/src:$SCAFFOLD3D_RUNTIME/site-packages${PYTHONPATH:+:$PYTHONPATH}"
export TORCH_HOME="$SCAFFOLD3D_RUNTIME/torch"
sfm=(python -m scripts.precompute.precompute_ggptsfm --manifest_dir "$DRAW" --out_root "$DRAW"
     --feedforward_model vggt-point --match_models romav2-base --camera_type PINHOLE --variants dlt)
# For the smoke only: sfm+=(--end 1 --num_workers 0)
"${sfm[@]}"
"${sfm[@]}" --known_intrinsics
python tests/smoke_training_draw.py "$DRAW" --sample 0
```

The two caches are under `shard_all/ggptsfm_dlt/` and `shard_all/ggptsfm_dlt_known_intr/`. Check the processed, skipped and failed counts for each: some examples do not triangulate reliably. The last command reads both versions of sample 0 without substituting ground truth; choose another sample if either cache is missing.
