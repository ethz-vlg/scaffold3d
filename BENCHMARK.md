# Reproduce Table 1

After [installing Scaffold3D](INSTALL.md), run the following from the repository root to evaluate the released checkpoint on all 26 four-view ETH3D scenes:

```sh
hf download ethz-vlg/scaffold3d scaffold3d.safetensors \
  --revision 0e3cd910643df684255ff2319145a0b86d8fc02e --local-dir weights

hf download YutongGoose/GGPT_eval --repo-type dataset \
  --revision b947b657f277b68141631d724983d933ad579ddb \
  --include 'ind_data/eth3d/4/*' --local-dir data/GGPT_eval

python scripts/benchmark_scaffold3d.py --method scaffold3d --dataset eth3d_4 \
  --data-root data/GGPT_eval --checkpoint weights/scaffold3d.safetensors \
  --run results/scaffold3d-eth3d
```

To evaluate a fine-tune, point `--checkpoint` at your weights and use a new output directory. The command saves per-scene results and prints your scores beside the paper’s values. To check a saved result on CPU:

```sh
python scripts/benchmark_scaffold3d.py --method scaffold3d --dataset eth3d_4 --check path/to/result.json
```

[Set up another baseline](docs/baseline-setup.md) · [Compare release reruns with Table 1](docs/reproduction-results.md)

For the appendix’s standard- versus full-resolution GGPT comparison, [install the GGPT propagation dependencies](scripts/release/dependencies/GGPT-POST.md) and run one matching protocol at a time:

```sh
python scripts/eval/camera_ready_ggpt_standard.py --dataset eth3d_4 --protocol fullres \
  --data-root data/GGPT_eval --cache-root cache/eth3d-fullres --output results/eth3d-fullres
```

For `--protocol standard`, use a separate cache and output directory. Reuse that standard cache for the [ground-truth geometry comparison](scripts/eval/camera_ready_full_gt.py) so the estimated and ground-truth runs start from the same scaffold support.

## Download the published results

```sh
hf download ethz-vlg/scaffold3d --revision 0e3cd910643df684255ff2319145a0b86d8fc02e \
  --include 'paper-results/*' --local-dir results/published
```

In `paper-results/`, look up a table row in `table-run-index.tsv` and use its source hash to find the available per-scene scores in `original-runs.jsonl.gz`; `tables/` contains the printed values even where no original log was recovered, and the [worked example](https://huggingface.co/ethz-vlg/scaffold3d/blob/0e3cd910643df684255ff2319145a0b86d8fc02e/paper-results/README.md) shows how to retrieve a row.

<details><summary>Prepare DexYCB for appendix Tables E1–E3</summary>

Extract the [MVTracker DexYCB archive](https://huggingface.co/datasets/ethz-vlg/mv3dpt-datasets/blob/cccb9128fb95d302c662151e65a09377175c2a3a/dex-ycb-multiview.tar.gz) (1.23 GB) under `data/`; no predicted-depth archive is needed.

```sh
for split in 4a:0,1,2,3 4b:2,3,4,5 4c:4,5,6,7 8:0,1,2,3,4,5,6,7; do
  python scripts/preprocess_dexycb_for_ggpt.py --src_root data/dex-ycb-multiview \
    --out_root "data/GGPT_eval/ood_data/dexycb_lt2m_${split%:*}" --views "${split#*:}" --max_depth_m 2
done
```

Each split contains the middle and last frame of the same ten sequences; ground-truth depths beyond two meters are excluded.
</details>
