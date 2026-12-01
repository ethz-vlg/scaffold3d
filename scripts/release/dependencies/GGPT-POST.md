# Native GGPT point propagation

Start from a fresh nonrecursive release checkout:

```bash
D=scripts/release/dependencies
python3 -I -B "$D/install.py" --ggpt-post
python3 -I -B "$D/install.py" --ggpt-post --verify-only
python3 -I -B "$D/post_weights.py" --fetch
python3 -I -B "$D/post_weights.py"           # offline size and SHA-256 verification
```

This profile includes the Scaffold3D dependencies and the **unchanged** upstream `ggpt/model/base.py` and `ggpt/model/pointtransformer_v3.py` from `ChenYutongTHU/GGPT@18b99d3319345d31a0223dffae9a4a640e997765`. The separate validation-only patch supplies the original H16 scene-cache/clone, input-filter switch and CRC32-seeded chunk sampling. It changes neither GGPT nor Pointcept model code. The native H16 chunked path consumes `ff_pts_out` and `ff_pts_conf_out`; these are not the Scaffold3D two-view outputs. Native GGPT's auxiliary geometry outputs are named `geo_*` in this public version, versus `dlt_*` in the training fork. Do not substitute private dense-GGPT experiments for this baseline.

The upstream [checkpoint](https://huggingface.co/YutongGoose/GGPT/blob/d5adabedc96638d5a86a4a6f4b6654b51c426246/model.step228000.pth) is 213,826,807 bytes, SHA-256 `12d275da11e34ebae2ff629cf5c38b458488e79c0b69fd8fcf5883167b6012df`, identical to the stored H16 input. H16 resolves `configs/benchmark_ggpt.yaml:common_config.load_ckpt` to `ckpts/model.step228000.pth` (absent a custom checkpoint/run override). The Hydra target is `ggpt.model.base.BasePredictor` with PTv3, flash attention, four stride-2 reductions, grid resolution 384, a residual head and width 256. This is **not** the H10 checkpoint. The public [GGPT license statement](https://github.com/ChenYutongTHU/GGPT/blob/18b99d3319345d31a0223dffae9a4a640e997765/README.md#license) covers the GGPT code and point-transformer weights; external dependencies/datasets retain their own terms.

**GPU environment.** For Linux x86-64 and CPython 3.12, start with the Python environment and runtime in [INSTALL.md](../../../INSTALL.md), using the `--ggpt-post` source profile above **instead of** `--scaffold3d`. Add the native CUDA packages from the repository root:

```bash
python -m pip install -r "$D/requirements-ggpt-post.txt"
python -m pip check
python -IB "$D/smoke.py" --python "$VIRTUAL_ENV/bin/python" \
  --site "$SCAFFOLD3D_RUNTIME/site-packages" --groups sfm ggpt-post
```

These public wheels were tested together on an H200 with PyTorch 2.5.1+cu124: a fresh environment loaded all 495 native GGPT weight tensors and propagated a real chunk of 7,988 points. This does not test other platforms; for a different Python, PyTorch or CUDA ABI, follow the [upstream PTv3 build instructions](https://github.com/ChenYutongTHU/GGPT/blob/18b99d3319345d31a0223dffae9a4a640e997765/ptv3_env.sh). Use the Pointcept sources installed by the release, not an editable checkout elsewhere.

**One real chunk, no matching/BA:** use a pair of trusted four-view H16 FF/geometry caches from the same scene, backend, resolution and ordered RGBs. The geometry must be estimated SfM, not GT-at-support. CPU preparation calls GGPT's alignment, chunk sampler and normalizer, retains the first chunk with both supported and unsupported points and writes only four fields (no images or GT). The 8192-point cap is **smoke-only**; it is not the H16 scene chunk budget. The forward strictly loads the verified native state dict and requires finite outputs and a changed unsupported point.

```bash
PY=/path/to/python/in/compatible/environment
"$PY" -I -B "$D/post_case.py" prepare --scene 13c51268b26dcb4c \
    --ff "$FF_CACHE" --geom "$GEOM_CACHE" --out /private/work/real-chunk.npz
# On an allocated GPU with the native extensions:
"$PY" -I -B "$D/post_case.py" forward --chunk /private/work/real-chunk.npz
```

This is a cached point-propagation smoke only: no cold image reconstruction, whole-scene aggregation, metric, or paper-parity claim. Real H16 comparison still uses the existing benchmark entry point, original GT comparison masks, and historical per-dataset input-filter rules (notably the Tanks ROI and 4D-DRESS foreground).
