# Setting up Table 1 baselines

Install only the method you plan to evaluate, then follow the [benchmark commands](../BENCHMARK.md) from the repository root.

For GGPT point propagation, use the [GGPT post setup](../scripts/release/dependencies/GGPT-POST.md) in a separate checkout.

For the stock `dust3r` and `mast3r` rows, place the official [DUSt3R 512 DPT](https://download.europe.naverlabs.com/ComputerVision/DUSt3R/DUSt3R_ViTLarge_BaseDecoder_512_dpt.pth) or [MASt3R 512 metric](https://download.europe.naverlabs.com/ComputerVision/MASt3R/MASt3R_ViTLarge_BaseDecoder_512_catmlpdpt_metric.pth) file in `checkpoints/` at the root of this checkout, keeping its filename. The launcher verifies that the weights match the file used for the paper before loading it. This is not the `mast3r-unconditioned` row, which uses Scaffold3D's weights.

The standard installer fetches the [official VGGT source](https://github.com/facebookresearch/vggt/tree/44b3afbd1869d8bde4894dd8ea1e293112dd5eba) used for the stock baseline. The VGGT, Pi3 and Pi3X baselines load pinned [VGGT](https://huggingface.co/facebook/VGGT-1B/tree/860abec7937da0a4c03c41d3c269c366e82abdf9), [Pi3](https://huggingface.co/yyfz233/Pi3/tree/ae722e7039287d0c8fde9f11f197f804f44b510c) and [Pi3X](https://huggingface.co/yyfz233/Pi3X/tree/bb1deea4d7423de5b30691739cb451a3f57dc1d5) weights. These are the off-the-shelf models, not the separately fine-tuned appendix variants.

For Pow3R, clone the upstream repository **beside** Scaffold3D and install its pinned DUSt3R and CroCo dependencies:

```sh
git clone --no-checkout https://github.com/naver/pow3r.git ../pow3r
git -C ../pow3r checkout --detach 25d7bb68e01336585b5277d5d6aafadddf9e1b8d
git -C ../pow3r submodule update --init --recursive
```

The native adapter downloads the [official 512-pixel checkpoint](https://download.europe.naverlabs.com/ComputerVision/Pow3R/Pow3R_ViTLarge_BaseDecoder_512_linear.pth) to `~/.cache/pow3r/checkpoints/` and verifies its SHA-256 before loading it. The three Pow3R Table 1 rows use this same checkpoint.

For each baseline below, get the linked public revision and follow that project's dependency and weight instructions. The environment variables select the source directory and, where applicable, its Python interpreter.

| Baseline | Source | Setup for this evaluator |
|---|---|---|
| OMNI-DC | [princeton-vl/OMNI-DC](https://github.com/princeton-vl/OMNI-DC/tree/cc1a037733494a26d8797ce447f24a74585e9b8f) | `OMNIDC_REPO_ROOT`, `OMNIDC_PYTHON` |
| Marigold-DC | [prs-eth/Marigold-DC](https://github.com/prs-eth/Marigold-DC/tree/c6d756b2873ce4022bb44eb21b933f198f1b0fe1) | `MARIGOLDDC_REPO_ROOT`, `MARIGOLDDC_PYTHON` |
| CAPA (VGGT) | [nv-dvl/capa](https://github.com/nv-dvl/capa/tree/dcd255479ef4c90b2329bd367c3794c2b5186c7f) | `CAPA_REPO_ROOT`, `CAPA_VGGT_PYTHON` |
| MVSAnywhere | [nianticlabs/mvsanywhere](https://github.com/nianticlabs/mvsanywhere/tree/52534320dd6aecdd4bee277b835e036c073ed21e) | Set `MVSANYWHERE_REPO_ROOT`; install its dependencies in the evaluator environment. |
| MapAnything | [facebookresearch/map-anything](https://github.com/facebookresearch/map-anything/tree/f065d13383ae84a7f80f0e0104a4d12afc7c7c82) | Install the package in the evaluator environment so it can import `mapanything`. |
| VGGT-Omega | [facebookresearch/vggt-omega](https://github.com/facebookresearch/vggt-omega/tree/39a0cb8af88554f15ddcb5354cd52bde588fa014) | Set `VGGT_OMEGA_REPO_ROOT` or clone into `third_party/vggt-omega`. For Table 1, [request access](https://huggingface.co/facebook/VGGT-Omega) and pass `vggt_omega_1b_512.pt` via `--omega-checkpoint` (the [authors recommend different weights for new benchmarks](https://github.com/facebookresearch/vggt-omega/blob/48b23c8ce72c9a8fcf987f0d7f43d8e4870759f6/reproduction.md)). |

**MapAnything.** For the two Table 1 rows, you can add the following inference packages to the [RGB environment](../INSTALL.md) without installing a viewer or changing PyTorch:

```sh
python -m pip install --no-deps 'mapanything @ git+https://github.com/facebookresearch/map-anything.git@f065d13383ae84a7f80f0e0104a4d12afc7c7c82' \
  uniception==0.1.6 jaxtyping==0.3.7 wadler-lindig==0.1.7 orjson==3.11.7 \
  pillow-heif==1.1.1 python-box==7.4.1 natsort==8.4.0
```

Both rows load the same [MapAnything weights and configuration](https://huggingface.co/facebook/map-anything/tree/a1d87e9086706fb9974f3be5a3e3a0ca5401c5aa). Its encoder also uses Torch Hub: for an offline run, place [this DINOv2 checkout](https://github.com/facebookresearch/dinov2/tree/7764ea0f912e53c92e82eb78a2a1631e92725fc8) at `$SCAFFOLD3D_RUNTIME/torch/hub/facebookresearch_dinov2_main` and the [official ViT-g/14 weights](https://dl.fbaipublicfiles.com/dinov2/dinov2_vitg14/dinov2_vitg14_pretrain.pth) in its sibling `checkpoints/` directory (SHA-256 `baf8467e50af277596bbbafa06887c177ee899ab46033649c383577d7e9309d3`).

**OMNI-DC.** Both rows use [the same OMNI-DC weights](https://huggingface.co/zuoym15/OMNI-DC/tree/9ec01f0a9c3060579d26dd9327abd4e07e4abcf0), [Depth Anything V2 Large](https://huggingface.co/depth-anything/Depth-Anything-V2-Large/tree/cbbb86a30ce19b5684b7a05155dc7e6cbc7685b9), and torchvision's ResNet-34 ImageNet V1 weights. Once these are cached, OMNI-DC inference can run without network access. On one four-view ETH3D input the offline and original online loaders returned identical depth values at every pixel.

Use the current benchmark worker with the release's PyTorch version, not the upstream training recipe's PyTorch 1.10. From the Scaffold3D root, with `OMNIDC_REPO_ROOT` pointing to the writable checkout pinned above:

```sh
python3.12 -m venv .venv-omnidc
export OMNIDC_PYTHON="$PWD/.venv-omnidc/bin/python"
"$OMNIDC_PYTHON" -m pip install -r requirements.txt mmengine==0.10.7
"$OMNIDC_PYTHON" -m pip check
```

The worker uses MMEngine to load the backbone; it does not require a separate MMCV or MMSegmentation installation. On an H200 this fresh environment reproduced all 786,432 output depths from the reference worker on one four-view ETH3D input.

**CAPA.** Both rows use the VGGT backbone with LoRA adaptation. From the Scaffold3D root, set `CAPA_REPO_ROOT` to the public checkout linked above and create a separate worker environment:

```sh
python3.12 -m venv .venv-capa
export CAPA_VGGT_PYTHON="$PWD/.venv-capa/bin/python"
"$CAPA_VGGT_PYTHON" -m pip install -r scripts/release/dependencies/requirements-capa.txt
"$CAPA_VGGT_PYTHON" -m pip check
```

The evaluator downloads the same pinned VGGT weights as the stock VGGT row and passes the local snapshot to CAPA without editing its checkout. For an offline run, first cache both `config.json` and `model.safetensors` from that revision in the evaluator's Hugging Face cache. Pinning the backbone does not make test-time adaptation deterministic.

**MVSAnywhere.** Table 1 uses [Hero](https://storage.googleapis.com/niantic-lon-static/research/mvsanywhere/mvsanywhere_hero.ckpt), not Dot. The adapter checks the Hero download and existing cache at `~/.cache/mvsanywhere/checkpoints/mvsanywhere_hero.ckpt`. For offline use, place the same DINOv2 source as for MapAnything in the Torch Hub cache, but use [ViT-B/14](https://dl.fbaipublicfiles.com/dinov2/dinov2_vitb14/dinov2_vitb14_pretrain.pth) and [antialiased ResNet-18](https://antialiased-cnns.s3.us-east-2.amazonaws.com/weights_v0.1/resnet18_lpf4_finetune-8cc58f59.pth) in its `checkpoints/` directory.

## MASt3R-SfM

The Table 1 baseline uses [MAtCha’s unposed MASt3R solver](https://github.com/Anttwo/MAtCha/tree/b119fd96e484fc81eb40623c1ea92ad3dbd3c21e/mast3r), not Scaffold3D’s pointmap predictor. In the benchmark environment, fetch its source, retrieval tools and three [official weights](https://github.com/naver/mast3r/blob/f5209afc300cec36239a7ac992263f36847bbba0/README.md):

```sh
git clone --filter=blob:none --sparse --no-checkout https://github.com/Anttwo/MAtCha.git third_party/MAtCha
git -C third_party/MAtCha sparse-checkout set mast3r
git -C third_party/MAtCha checkout --detach b119fd96e484fc81eb40623c1ea92ad3dbd3c21e
python -m pip install 'numpy<2' 'faiss-cpu==1.13.2' 'asmk==0.1.1' scikit-learn roma trimesh
mkdir -p checkpoints
model=MASt3R_ViTLarge_BaseDecoder_512_catmlpdpt_metric
for suffix in .pth _retrieval_trainingfree.pth _retrieval_codebook.pkl; do
  curl -fL "https://download.europe.naverlabs.com/ComputerVision/MASt3R/${model}${suffix}" -o "checkpoints/${model}${suffix}"
done
```

Use `--method mast3r-sfm` in the [benchmark command](../BENCHMARK.md); it checks the weights before loading them and scores dense points rather than the filtered COLMAP export. The [MASt3R license](https://github.com/Anttwo/MAtCha/blob/b119fd96e484fc81eb40623c1ea92ad3dbd3c21e/mast3r/LICENSE) and [checkpoint terms](https://github.com/naver/mast3r/blob/f5209afc300cec36239a7ac992263f36847bbba0/CHECKPOINTS_NOTICE) apply.
