## Steps to reproduce synthetic training data using the Habitat-Sim simulator

### Create a conda environment

```bash
conda create -n habitat python=3.8 habitat-sim=0.2.1 headless=2.0 -c aihabitat -c conda-forge
conda activate habitat
conda install pytorch -c pytorch
pip install opencv-python tqdm
```

If the binary lacks headless EGL support, build Habitat-Sim from source instead:

```
git clone --branch v0.3.3 https://github.com/facebookresearch/habitat-sim.git
cd habitat-sim

conda create -n habitat-headless python=3.9
conda activate habitat-headless
python -m pip install "cmake<4" "ninja<2" setuptools wheel
HEADLESS=true python -m pip install . -v --no-build-isolation
conda install pytorch -c pytorch
pip install opencv-python tqdm
```

### Download Habitat-Sim scenes

Download Habitat-Sim scenes:

- Download links can be found here: https://github.com/facebookresearch/habitat-sim/blob/main/DATASETS.md
- We used scenes from the HM3D, habitat-test-scenes, ReplicaCad and ScanNet datasets.
- Put the scenes under `$SCENES_DIR` as shown below, following each provider’s access terms; use [ReplicaCAD baked lighting](https://huggingface.co/datasets/ai-habitat/ReplicaCAD_baked_lighting) for the matching ReplicaCAD assets.

```
$SCENES_DIR/
├──hm3d/
├──gibson/
├──habitat-test-scenes/
├──ReplicaCAD_baked_lighting/
└──scannet/
```

### Download renderings metadata

Download metadata corresponding to each scene and extract them into a directory `$METADATA_DIR`

```bash
wget https://download.europe.naverlabs.com/ComputerVision/DUSt3R/habitat_5views_v1_512x512_metadata.tar.gz
tar -xvzf habitat_5views_v1_512x512_metadata.tar.gz
```

### Render the scenes

From the Scaffold3D repository root, run the renderer in the Habitat environment; the parallel command needs GNU Parallel.

```bash
export METADATA_DIR="/path/to/habitat/5views_v1_512x512_metadata"
export SCENES_DIR="/path/to/habitat/data/scene_datasets/"
export OUTPUT_DIR="/path/to/prepared/habitat"
cd dust3r/datasets_preprocess/habitat
# Print commandlines to generate images corresponding to each scene
python preprocess_habitat.py --scenes_dir="$SCENES_DIR" --metadata_dir="$METADATA_DIR" --output_dir="$OUTPUT_DIR"
# Launch these commandlines in parallel e.g. using GNU-Parallel as follows:
python preprocess_habitat.py --scenes_dir="$SCENES_DIR" --metadata_dir="$METADATA_DIR" --output_dir="$OUTPUT_DIR" | parallel -j 16
```

### Make a list of scenes

```bash
python find_scenes.py --root "$OUTPUT_DIR" --n_scenes 100000
test -s "$OUTPUT_DIR/Habitat_100000_scenes_train.txt"
```

On the first run, answer `y` to scan the rendered folders; the list is only written if at least 100,000 multiview examples belong to the training split.
