"""Install the public LightGlue Python sources and pinned DINOv3 Torch Hub sources; no weights."""
import argparse
from pathlib import Path
import subprocess
import sys
sys.path.insert(0, str(Path(__file__).resolve().parent))
from install import ROOT, LOCK, anonymous_env, digest, fetch, local_path, require


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("prefix", type=Path, help="new writable runtime directory, outside the checkout")
    parser.add_argument("--python", type=Path, default=Path(sys.executable),
                        help="runtime Python with pip, setuptools and wheel")
    args = parser.parse_args()
    prefix = args.prefix.absolute()
    require(prefix.resolve() == prefix and not prefix.is_relative_to(ROOT), "use a new real directory outside the checkout")
    prefix.mkdir(parents=True, exist_ok=False)
    with anonymous_env() as env:
        env.update(PIP_CONFIG_FILE="/dev/null", PIP_NO_INDEX="1", PIP_DISABLE_PIP_VERSION_CHECK="1",
                   PIP_NO_INPUT="1", CUDA_VISIBLE_DEVICES="")
        for name, spec in sorted(LOCK["auxiliary"].items()):
            where = ("sources/lightglue" if name == "lightglue" else
                     "torch/hub/facebookresearch_dinov3_" + spec["commit"])
            source = local_path(prefix, where)
            fetch(source, spec, [name], env)
            roots = [source]
            if name == "lightglue":
                site = prefix / "site-packages"
                subprocess.run([args.python.absolute(), "-I", "-B", "-m", "pip", "install", "--no-index",
                                "--no-deps", "--no-build-isolation", "--no-compile", "--target", site, source],
                               cwd=prefix, env=env, check=True)
                roots.append(site)
            for tree in roots:
                for rel, expected in spec["files"].items():
                    require(digest(local_path(tree, rel)) == expected, f"source mismatch: {tree/rel}")
            print(f"{name}: {len(spec['files'])} historical import hashes verified")
    print(f"LightGlue site: {prefix/'site-packages'}\nTORCH_HOME={prefix/'torch'}")


if __name__ == "__main__":
    main()
