"""Offline CPU import check. Never constructs a model or treats a skipped baseline as passing."""
import argparse
import hashlib
import importlib
import json
import os
from pathlib import Path
import subprocess
import sys
import sysconfig
import tempfile


ROOT = Path(__file__).resolve().parents[3]
GGPT = ROOT / "third_party/GGPT"
GROUPS = {
    "core": ([ROOT], {"mast3r.model": "mast3r/model.py", "models.croco": "croco/models/croco.py"}),
    "sfm": ([GGPT, ROOT], {"feedforward": "third_party/GGPT/feedforward/__init__.py",
                           "sfm.sfm_func": "third_party/GGPT/sfm/sfm_func.py",
                           "ggpt.dataloader.base_dataset": "third_party/GGPT/ggpt/dataloader/base_dataset.py",
                           "ggpt_evaluation.iterative_mast3r": "ggpt_evaluation/iterative_mast3r.py"}),
    "roma2": ([GGPT/"RoMaV2/src", ROOT], {"romav2": "third_party/GGPT/RoMaV2/src/romav2/__init__.py"}),
    "roma1": ([GGPT/"RoMa", ROOT], {"romatch": "third_party/GGPT/RoMa/romatch/__init__.py"}),
    "vggt": ([GGPT/"vggt", ROOT], {"vggt.models.vggt": "third_party/GGPT/vggt/vggt/models/vggt.py"}),
    "pi3": ([ROOT/"third_party/pi3", ROOT], {"pi3.models.pi3": "third_party/pi3/pi3/models/pi3.py",
                                            "pi3.models.pi3x": "third_party/pi3/pi3/models/pi3x.py"}),
    "ggpt-post": ([GGPT/"Pointcept", GGPT/"vggt", GGPT, ROOT],
                  {"ggpt.model.base": "third_party/GGPT/ggpt/model/base.py"}),
}


def interpreter_packages():
    # Before Python 3.14, -S skips pyvenv.cfg and leaves sys.prefix at the *base* interpreter.
    # Do not resolve the executable symlink: its parent identifies the selected venv.
    executable = Path(sys.executable).absolute()
    env = executable.parent.parent
    overrides = {"base": str(env), "platbase": str(env)} if (env / "pyvenv.cfg").is_file() else None
    scheme = "venv" if overrides else sysconfig.get_default_scheme()
    return list(dict.fromkeys(Path(sysconfig.get_path(n, scheme=scheme, vars=overrides)).resolve()
                              for n in ("purelib", "platlib")))


def worker(group, site):
    if not (sys.flags.isolated and sys.flags.no_site and sys.dont_write_bytecode and os.environ["CUDA_VISIBLE_DEVICES"]==""):
        raise RuntimeError("smoke worker requires isolation")
    def offline(event, args):
        if event in ("socket.connect", "socket.getaddrinfo"):
            raise PermissionError("network disabled during import smoke")
    sys.addaudithook(offline)
    packages = interpreter_packages()
    sys.path.extend(map(str, packages))
    if site:
        sys.path.insert(0, str(site))
    paths, wanted = GROUPS[group]
    sys.path[:0] = list(map(str, paths))
    if group in ("sfm", "ggpt-post"):
        marker = GGPT/".git/scaffold3d-dependency-v1"
        allowed_modes = {"ggpt-post", "scaffold3d"} if group == "sfm" else {"ggpt-post"}
        if not marker.is_file() or marker.read_text().strip() not in allowed_modes:
            raise RuntimeError(f"{group} requires an installed source profile in {sorted(allowed_modes)}")
    origins = {}
    for name, relative in wanted.items():
        f = Path(importlib.import_module(name).__file__).resolve()
        if f != ROOT / relative:
            raise RuntimeError(f"unexpected import origin for {name}: {f}")
        origins[name] = [relative, hashlib.sha256(f.read_bytes()).hexdigest()]
    if group == "sfm":
        from omegaconf import OmegaConf
        for cfg in ("benchmark_sfm", "benchmark_ggpt"):
            if OmegaConf.load(GGPT/"configs"/(cfg+".yaml")).common_config is None:
                raise RuntimeError(f"missing common_config: {cfg}")
    allowed = [ROOT, *packages]
    stdlib = [Path(sysconfig.get_path(n)).resolve() for n in ("stdlib", "platstdlib")]
    if site:
        allowed.append(site)
    generated = {}
    for name, mod in list(sys.modules.items()):
        f = getattr(mod, "__file__", None)
        if not f or f.startswith("<"):
            continue
        if (name, f) in {("torch.classes","_classes.py"),("torch.ops","_ops.py")} and not Path(f).exists():
            continue
        f = Path(f).resolve()
        if any(f.is_relative_to(p) for p in allowed):
            continue
        if any(f.is_relative_to(p) for p in stdlib) and not {"site-packages", "dist-packages"}.intersection(f.parts):
            continue
        if (f.name == "_remote_module_non_scriptable.py" and f.is_relative_to(Path(os.environ["TMPDIR"]))
                and f.parent.name.startswith("tmp") and f.is_file()):
            generated[f.name] = hashlib.sha256(f.read_bytes()).hexdigest()
            continue
        raise RuntimeError(f"module loaded outside checkout and interpreter: {name}: {f}")
    print(json.dumps(dict(group=group, python=sys.version.split()[0], packages=list(map(str, packages)),
                          origins=origins, generated=generated)))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--python", type=Path, default=Path(sys.executable))
    parser.add_argument("--site", type=Path, help="isolated package target from runtime.py")
    parser.add_argument("--groups", nargs="+", choices=GROUPS, default=["core","roma2","pi3"])
    parser.add_argument("--worker", choices=GROUPS, help=argparse.SUPPRESS)
    args = parser.parse_args()
    site = None if args.site is None else args.site.resolve(strict=True)
    if args.worker:
        worker(args.worker, site)
        return
    failures = []
    for group in args.groups:
        with tempfile.TemporaryDirectory() as directory:
            env = {k:v for k,v in os.environ.items() if k in ("PATH","LANG","LC_ALL","LD_LIBRARY_PATH")}
            env.update(HOME=directory, TMPDIR=directory, CUDA_VISIBLE_DEVICES="", HF_HUB_OFFLINE="1",
                       TRANSFORMERS_OFFLINE="1", OMP_NUM_THREADS="1", OPENBLAS_NUM_THREADS="1", MKL_NUM_THREADS="1")
            cmd = [args.python.absolute(), "-I", "-S", "-B", Path(__file__).resolve(), "--worker", group]
            if site:
                cmd += ["--site", site]
            if subprocess.run(cmd, env=env, cwd=directory).returncode:
                failures.append(group)
    if failures:
        raise SystemExit("failed groups: "+", ".join(failures))


if __name__ == "__main__":
    main()
