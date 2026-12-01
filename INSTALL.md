# Install Scaffold3D for RGB reconstruction

We tested this setup on Linux x86-64 with CPython 3.12, an NVIDIA GPU and the PyTorch 2.5.1 CUDA 12.4 wheel. Start from a fresh checkout.

```bash
python3.12 -m venv .venv
source .venv/bin/activate
python -m pip install -r requirements.txt
python -m pip check
python -c 'import torch; print(torch.__version__, torch.version.cuda); assert torch.cuda.is_available()'

D=scripts/release/dependencies
python -I -B "$D/install.py" --scaffold3d
python -I -B "$D/install.py" --scaffold3d --verify-only
# Choose a new directory outside the checkout for the model runtime.
export SCAFFOLD3D_RUNTIME="$(dirname "$(pwd -P)")/scaffold3d-runtime"
python -I -B "$D/runtime.py" "$SCAFFOLD3D_RUNTIME" --python "$VIRTUAL_ENV/bin/python"
python -I -B "$D/smoke.py" --python "$VIRTUAL_ENV/bin/python" \
  --site "$SCAFFOLD3D_RUNTIME/site-packages" --groups core roma2 pi3 vggt sfm
```

From the repository root, download the two matcher weights from their providers and verify their checksums (existing files are checked rather than overwritten):

```bash
(
  set -eu
  checksums="$PWD/scripts/release/dependencies/matcher-weights.sha256"
  mkdir -p "$SCAFFOLD3D_RUNTIME/torch/hub/checkpoints"
  cd "$SCAFFOLD3D_RUNTIME/torch/hub/checkpoints"
  test -f romav2.pt || curl -fL --retry 2 --remove-on-error -o romav2.pt https://github.com/Parskatt/RoMaV2/releases/download/weights/romav2.pt
  test -f superpoint_v1.pth || curl -fL --retry 2 --remove-on-error -o superpoint_v1.pth https://github.com/cvg/LightGlue/releases/download/v0.1_arxiv/superpoint_v1.pth
  sha256sum --check "$checksums"
)
```

The environment is ready. To [reconstruct your own photos](README.md#reconstruct-your-own-photos), continue in this shell; if you open a new one, reactivate the environment and set `SCAFFOLD3D_RUNTIME` to the same absolute path.
