"""RGB-only Table 1 MASt3R-SfM worker. Run in an isolated process, never in the evaluator's module namespace."""
import argparse
import hashlib
import json
import os
from pathlib import Path
import subprocess
import sys
import tempfile


PIN = "b119fd96e484fc81eb40623c1ea92ad3dbd3c21e"
NAME = "MASt3R_ViTLarge_BaseDecoder_512_catmlpdpt_metric"
WEIGHTS = {
    NAME + ".pth": "e28f91b488554653e2b46ddae9c78c1143e0bcb2e27d3e26cdb0b717f1568eb2",
    NAME + "_retrieval_trainingfree.pth": "000a324f06f9369ab3e32d03dd4b8a838d48e98e3f3bf9d7dd034dce1bfd4c50",
    NAME + "_retrieval_codebook.pkl": "700af9e31ad0ca6159955dc80b4fd6e14234780b52f5c91884f6553991933c1a",
}
ROOT = Path(__file__).resolve().parents[3]


def digest(path):
    h = hashlib.sha256()
    with path.open("rb") as f:
        for block in iter(lambda: f.read(4 << 20), b""):
            h.update(block)
    return h.hexdigest()


def image_key(ids):
    return hashlib.sha256("".join(ids).encode("ascii")).hexdigest()


def check_source(repo):
    def git(*args):
        return subprocess.check_output(["git", "-C", str(repo), *args], text=True).strip()
    if (not (repo / "mast3r/mast3r/image_pairs.py").is_file()
            or Path(git("rev-parse", "--show-toplevel")).resolve() != repo.resolve()
            or git("rev-parse", "HEAD") != PIN
            or git("status", "--porcelain", "--untracked-files=all", "--", "mast3r")):
        raise ValueError(f"Expected clean Anttwo/MAtCha at {PIN} in {repo}")


def ordered_pairs(manifest, expected, n):
    """Validate a recorded graph without sorting, deduplicating or completing it."""
    if {k: v for k, v in manifest.items() if k != "pairs"} != expected:
        raise ValueError("Graph does not match this ordered input, raster or retrieval matrix")
    edges = manifest.get("pairs")
    if not isinstance(edges, list) or not edges or len(edges) % 2:
        raise ValueError("Incomplete symmetrized graph")
    for e in edges:
        if not isinstance(e, list) or len(e) != 2 or not all(type(v) is int and 0 <= v < n for v in e):
            raise ValueError("Invalid graph edge")
    half = len(edges) // 2
    if edges[half:] != [e[::-1] for e in edges[:half]] or {i for edge in edges for i in edge} != set(range(n)):
        raise ValueError("Graph symmetry or view coverage mismatch")
    return edges


def verify_outputs(out):
    info = json.loads((out / "provenance.json").read_text())
    if (info["model_revision"] != PIN or info["weights"] != WEIGHTS
            or info["graph_sha256"] != digest(out / "graph.json")
            or info["result_sha256"] != digest(out / "result.npz")):
        raise ValueError("Output provenance mismatch")
    return info


def select_graph(imgs, similarity, header, make_pairs, replay):
    """Keep upstream FPS for ordinary inference. Only paired experiments supply edges."""
    if replay is not None:
        graph = json.loads(replay.read_text())
        return [(imgs[i], imgs[j]) for i, j in ordered_pairs(graph, header, len(imgs))], graph
    pairs = make_pairs(imgs, scene_graph=header["pairing"], prefilter=None, symmetrize=True, sim_mat=similarity)
    graph = dict(header, pairs=[[int(a["idx"]), int(b["idx"])] for a, b in pairs])
    ordered_pairs(graph, header, len(imgs))
    return pairs, graph


def run(args):
    # These upstream model/retrieval files include a pickled argparse config and ASMK codebook.
    # Verify the official bytes *before* allowing their legacy deserializers to run.
    check_source(args.matcha)
    for name, want in WEIGHTS.items():
        if digest(args.weights / name) != want:
            raise ValueError(f"Wrong official weight: {name}")
    os.environ["TORCH_FORCE_NO_WEIGHTS_ONLY_LOAD"] = "1"
    sys.path.insert(0, str(args.matcha.resolve() / "mast3r"))
    import numpy as np
    import torch
    from PIL import Image
    from mast3r.cloud_opt.sparse_ga import sparse_global_alignment
    from mast3r.image_pairs import make_pairs
    from mast3r.model import AsymmetricMASt3R
    from mast3r.retrieval.processor import Retriever
    from dust3r.utils.image import load_images

    def source_modules():
        modules = {}
        for name, mod in tuple(sys.modules.items()):
            if name.split(".")[0] in ("mast3r", "dust3r", "croco", "models") and getattr(mod, "__file__", None):
                path = Path(mod.__file__).resolve()
                modules[name] = [str(path.relative_to(args.matcha.resolve())), digest(path)]
        return modules
    source_modules()  # Reject mixed imports before inference.

    files = sorted(args.images.glob("*.png"))
    if len(files) < 2:
        raise ValueError("Expected at least two ordered RGB PNGs on the evaluation raster")
    sizes, ids = [], []
    for path in files:
        with Image.open(path) as im:
            sizes.append([im.height, im.width])
            ids.append(hashlib.sha256(im.convert("RGB").tobytes()).hexdigest())
    if len({tuple(s) for s in sizes}) != 1:
        raise ValueError("Views must already be on one common evaluation raster")
    h, w = sizes[0]
    paths = [str(p.resolve()) for p in files]
    args.out.mkdir(parents=True, exist_ok=False)
    torch.cuda.set_device(args.gpu)
    device = torch.device("cuda", args.gpu)
    model = AsymmetricMASt3R.from_pretrained(str(args.weights / (NAME + ".pth"))).to(device)
    imgs = load_images(paths, size=512, verbose=False)
    if len(imgs) != len(files) or any(tuple(i["img"].shape[-2:]) != (h, w) for i in imgs):
        raise ValueError("Preprocess with mast3r_512x384 first; refusing to change the output pixel grid")
    retriever = Retriever(str(args.weights / (NAME + "_retrieval_trainingfree.pth")), backbone=model, device=device)
    with torch.no_grad():
        similarity = retriever(paths)
    del retriever
    torch.cuda.empty_cache()
    n = len(files)
    pairing = f"retrieval-{min(20,n)}-{min(10,n-1)}"
    header = dict(schema=1, images=ids, raster=[h,w], pairing=pairing, symmetrize=True,
                  retrieval_sha256=hashlib.sha256(np.ascontiguousarray(similarity).tobytes()).hexdigest())
    pairs, graph = select_graph(imgs, similarity, header, make_pairs, args.replay_graph)
    graph_path = args.out / "graph.json"
    graph_path.write_text(json.dumps(graph, indent=2) + "\n")

    # H16 uses a shared focal, a fixed principal point, free poses and per-view depth.
    # The public COLMAP exporter thresholds confidence; the paper evaluates dense XYZ instead.
    with tempfile.TemporaryDirectory(dir=args.out) as cache:
        scene = sparse_global_alignment(paths, pairs, cache, model, device=device, shared_intrinsics=True,
            lr1=.07, niter1=1000, lr2=.01, niter2=1000, opt_depth=True, opt_pp=False, opt_focal=True,
            opt_quat=True, opt_tran=True, opt_size=True, matching_conf_thr=0, init={})
        f = scene.get_focals().detach().cpu()
        c2w = scene.get_im_poses().detach().cpu().numpy()
        xyz, _, _ = scene.get_dense_pts3d(clean_depth=True)
        points = np.stack([v.detach().cpu().numpy() for v in xyz]).reshape(n,h,w,3)
        fovs = [torch.rad2deg(2 * torch.atan(f.new_tensor(float(d)) / (2 * f))).numpy() for d in (w,h)]
    result = args.out / "result.npz"
    np.savez(result, points=points, c2w=c2w, fovx=fovs[0], fovy=fovs[1])
    info = dict(model_revision=PIN, weights=WEIGHTS, modules=source_modules(),
                graph_mode="replayed" if args.replay_graph else "generated",
                graph_sha256=digest(graph_path), result_sha256=digest(result), torch=str(torch.__version__),
                cuda=torch.version.cuda, gpu=torch.cuda.get_device_name(device))
    (args.out / "provenance.json").write_text(json.dumps(info,indent=2) + "\n")


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--images", required=True, type=Path)
    p.add_argument("--out", required=True, type=Path, help="New output directory")
    p.add_argument("--matcha", type=Path, default=ROOT / "third_party/MAtCha")
    p.add_argument("--weights", type=Path, default=ROOT / "checkpoints")
    p.add_argument("--replay-graph", type=Path, help="Explicitly replay the exact ordered graph of this input")
    p.add_argument("--gpu", type=int, default=0)
    run(p.parse_args())
