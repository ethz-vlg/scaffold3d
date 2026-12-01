# Training Scaffold3D

The paper model starts from MASt3R and uses four training stages. The [final-stage recipe](configs/scaffold3d/final-stage.json) is based on the arguments recorded by both the original run and its continuation. The release flags for the minimum scaffold point score and scale rule are `--sfm_min_point_score 0.0` and `--sfm_scale_mode pred`; their values are unchanged. The [launcher](scripts/train_scaffold3d_final.py) calls the existing `train_mast3r.py`; it does not implement a second trainer. Dataset, initialization and output paths are configurable, and W&B logging defaults to offline.

| Stage | Scaffold used for conditioning | Configured epochs | Global batch |
|---|---|---:|---:|
| 1 | 95% ground truth, 5% precomputed MP-SfM | 3 | 16 |
| 2 | Ground truth | 10 | 32 |
| 3 | 50% ground truth, 50% precomputed MP-SfM | 3 | 16 |
| 4 | 40% ground truth, 60% GGPT-SfM with known training intrinsics (before fallback) | 6 | 16 |

Only stage 4 used the 179,616-sample mixture reported in the paper. It used eight GPUs with two examples per GPU, a frozen image encoder, and AdamW with a learning rate of 0.00002, 1.2 epochs of warmup and cosine decay to 0.0000005. Point-token dropout ranged from 5% to 72%. Scaffold probabilities describe the configured draws: when a requested training cache is unusable, the final-stage loader can fall back to another cache or to ground truth.

## Final-stage recipe

Follow the [RGB installation guide](INSTALL.md), then install the two logging packages used by the original trainer in the same environment:

```sh
python -m pip install wandb==0.19.9 tensorboard==2.20.0
python -m pip check
```

If you don't have prepared data, build the [training mixture](scripts/precompute/FINAL_MIX.md) and the [four validation sets](scripts/precompute/FINAL_VALIDATION.md) under the same directory. Use that directory in place of `/data/precomputed` below.

Download the released checkpoint and preview the training command without allocating a GPU, then remove `--print-only` to train:

```sh
hf download ethz-vlg/scaffold3d scaffold3d.safetensors \
  --revision 0e3cd910643df684255ff2319145a0b86d8fc02e --local-dir weights

python scripts/train_scaffold3d_final.py \
  --precomputed /data/precomputed --pretrained weights/scaffold3d.safetensors \
  --output /runs/scaffold3d-finetune --print-only
```

This starts a new run from the final weights. The original stage 4 started from a stage-3 checkpoint that is not included in the release. To resume your own run with its optimizer state, keep the same arguments and output directory and add `--resume`. The validation loss on these four sets is not the scene-level reconstruction metric reported in the paper.

On two four-GPU nodes, start the command below once on **each** node using the same shared paths and rendezvous endpoint (replace `node0:29400` with a reachable host and free port). This preserves the global batch of 16 without requiring eight GPUs on one host.

```sh
torchrun --nnodes=2 --nproc-per-node=4 --rdzv-backend=c10d --rdzv-endpoint=node0:29400 \
  scripts/train_scaffold3d_final.py --precomputed /data/precomputed \
  --pretrained weights/scaffold3d.safetensors --output /runs/scaffold3d-finetune
```

**Expected inputs.** The precomputed root contains `train_epoch00_h10_nomapillary_owg20480` and the four validation directories. Each directory needs `index_meta.json`, its referenced samples, and per-sample scaffold files under `shard_all/ggptsfm_dlt/`; training also uses `shard_all/ggptsfm_dlt_known_intr/`. Preserve view order and the coordinate and crop metadata in the samples and caches. Known intrinsics are used to prepare the training caches, not supplied as ground truth to benchmark inference.

| Source | Retained examples | Source | Retained examples |
|---|---:|---|---:|
| [BlendedMVS](dust3r/datasets_preprocess/preprocess_blendedMVS.py) | 27,324 | [Habitat](dust3r/datasets_preprocess/habitat/README.md) | 16,959 |
| [MegaDepth](dust3r/datasets_preprocess/preprocess_megadepth.py) | 27,267 | [Co3D-v2](dust3r/datasets_preprocess/preprocess_co3d.py) | 11,445 |
| [ARKitScenes](dust3r/datasets_preprocess/preprocess_arkitscenes.py) | 21,656 | [WildRGBD](dust3r/datasets_preprocess/preprocess_wildrgbd.py) | 9,091 |
| [OmniWorld-Game: extract](dust3r/datasets_preprocess/extract_omniworld_game.py), [preprocess](dust3r/datasets_preprocess/preprocess_omniworld.py) | 20,480 | [StaticThings3D](dust3r/datasets_preprocess/preprocess_staticthings3d.py) | 9,089 |
| [ScanNet++ v2](dust3r/datasets_preprocess/preprocess_scannetpp.py) | 18,122 | [Virtual KITTI 2](dust3r/datasets_preprocess/preprocess_virtualkitti2.py) | 464 |
| [Waymo](dust3r/datasets_preprocess/preprocess_waymo.py) | 17,719 | **Total** | **179,616** |

The trainer selects a pair from each prepared example (3–6 views, or 3–5 for Habitat). After you [build both scaffold caches](scripts/precompute/FINAL_MIX.md#build-the-scaffold-caches), run `python tests/smoke_training_draw.py "$DRAW" --sample 0 --checkpoint weights/scaffold3d.safetensors --check-point-gradients` to verify that both ground-truth and estimated scaffolds produce a finite loss and update signal in the point encoder without taking an optimizer step.

**Reproduction limits.** We tested training pairs from all eleven prepared datasets, not a full retraining run. The original random draws, intermediate checkpoints and caches are not available as a complete set. The recovered stage-2 log ends at epoch 5 of 10 configured epochs. Stages 1 and 3 are listed for provenance; the release does not run MP-SfM.

For training visualizations, open a saved Rerun recording with the [Scaffold3D viewer layout](assets/mast3r_v2.rbl). The optional [Pi3X fine-tuning recipe](scripts/pi3x/train.py) is separate from Scaffold3D training.
