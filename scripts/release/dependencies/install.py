"""Provision original-layout source dependencies without a recursive/private submodule update."""
import argparse
from contextlib import contextmanager
import hashlib
import json
import os
from pathlib import Path
import subprocess
import tempfile


HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[2]
LOCK = json.loads((HERE / "sources.json").read_bytes())
MARKER = "scaffold3d-dependency-v1"


def require(check, message):
    if not check:
        raise ValueError(message)


def digest(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def local_path(root, relative):
    path = root / relative
    require(not Path(relative).is_absolute() and ".." not in Path(relative).parts
            and path.resolve() == path, f"expected original path without symlinks: {path}")
    return path


@contextmanager
def anonymous_env():
    with tempfile.TemporaryDirectory() as home:
        env = {k: v for k, v in os.environ.items() if k in (
            "PATH", "LANG", "LC_ALL", "HTTP_PROXY", "HTTPS_PROXY", "NO_PROXY",
            "http_proxy", "https_proxy", "no_proxy", "SSL_CERT_FILE", "GIT_SSL_CAINFO")}
        env.update(HOME=home, GIT_CONFIG_NOSYSTEM="1", GIT_CONFIG_GLOBAL=os.devnull,
                   GIT_ALLOW_PROTOCOL="https", GIT_TERMINAL_PROMPT="0", GIT_ASKPASS="/bin/false",
                   GIT_LFS_SKIP_SMUDGE="1", PYTHONDONTWRITEBYTECODE="1")
        yield env


def git(repo, env, *args):
    return subprocess.check_output(["git", "-C", str(repo), "-c", "credential.helper=",
                                    "-c", "core.hooksPath=/dev/null", "-c", "submodule.recurse=false",
                                    *args], env=env).decode().strip()


def owner(relative):
    candidates = [(len(s["path"]), n) for n, s in LOCK["projects"].items()
                  if relative.startswith(s["path"] + "/")]
    return max(candidates)[1]


def trees(name):
    base = LOCK["projects"][name]["path"] + "/"
    return sorted({p[len(base):].split("/")[0] for p in LOCK["files"]
                   if owner(p) == name and "/" in p[len(base):]})


def check_git(repo, spec, env):
    require((repo / ".git").is_dir() and not (repo / ".git").is_symlink(), f"expected a standalone Git clone: {repo}")
    require(not (repo / ".git/objects/info/alternates").exists(), f"unexpected object fallback: {repo}")
    require(git(repo, env, "rev-parse", "--show-toplevel") == str(repo), f"wrong Git root: {repo}")
    require(git(repo, env, "rev-parse", "HEAD") == spec["commit"], f"wrong revision: {repo}")
    require(git(repo, env, "remote", "get-url", "origin") == spec["url"], f"wrong remote: {repo}")


def fetch(repo, spec, directories, env):
    require(not repo.exists() or (repo.is_dir() and not any(repo.iterdir())),
            f"refusing existing files in {repo}; use a fresh checkout")
    repo.mkdir(parents=True, exist_ok=True)
    git(repo, env, "init", "-q")
    git(repo, env, "remote", "add", "origin", spec["url"])
    git(repo, env, "fetch", "-q", "--depth=1", "--filter=blob:none", "origin", spec["commit"])
    git(repo, env, "sparse-checkout", "set", "--cone", *directories)
    git(repo, env, "checkout", "-q", "--detach", spec["commit"])
    check_git(repo, spec, env)


def verify_notices(name, repo):
    for filename, expected in LOCK["notices"][name].items():
        data = local_path(repo, filename).read_bytes()
        obj = hashlib.sha1(b"blob " + str(len(data)).encode() + b"\0" + data).hexdigest()
        require(obj == expected, f"upstream notice mismatch: {repo/filename}")


def projects_for_profile(mode, with_roma1=False):
    require(mode in ("scaffold3d", "ggpt-post", "public"), f"unknown source profile: {mode}")
    names = set(LOCK["projects"])
    if mode in ("scaffold3d", "ggpt-post"):
        if mode != "ggpt-post":
            names.remove("pointcept")
        if not with_roma1:
            names.remove("roma")
    return names


def install(root, mode, verify=False, with_roma1=False):
    root = root.absolute()
    require(root.resolve() == root and (root/"mast3r/model.py").is_file(), "expected real Scaffold3D checkout")
    selected = projects_for_profile(mode, with_roma1)
    ggpt_post = mode == "ggpt-post"
    small = json.loads((HERE / "scaffold3d.json").read_bytes()) if mode != "public" else None
    if small:
        patch = HERE / "scaffold3d-sfm.patch"
        require(digest(patch) == small["patch_sha256"], "packaged GGPT patch hash mismatch")
        patches = [patch]
        if ggpt_post:
            post = json.loads((HERE / "ggpt-post.json").read_bytes())
            val_patch = HERE / "ggpt-post-val.patch"
            require(post["public_commit"] == small["public_commit"]
                    and digest(val_patch) == post["patch_sha256"], "GGPT-post source/patch mismatch")
            small["sparse_paths"].extend(post["sparse_paths"])
            small["files"].update(post["files"])
            patches.append(val_patch)
    projects = LOCK["projects"]
    with anonymous_env() as env:
        for name in sorted((n for n in projects if n in selected), key=lambda k: len(projects[k]["path"].split("/"))):
            spec = projects[name]
            if name == "ggpt" and small:
                spec = dict(spec, commit=small["public_commit"])
            repo = local_path(root, spec["path"])
            if name == "croco":
                verify_notices(name, repo)
                continue  # The tracked model is NOT upstream CroCo HEAD.
            wanted = mode if name == "ggpt" else "public"
            marker = repo / ".git" / MARKER
            if not marker.is_file():
                require(not verify, f"dependency not installed: {repo}")
                # In public mode do not expose upstream GGPT code as the released SfM implementation.
                fetch(repo, spec, [] if name == "ggpt" else trees(name), env)
                if name == "ggpt" and small:
                    git(repo, env, "sparse-checkout", "set", "--no-cone",
                        *("/" + rel for rel in small["sparse_paths"]))
                    for delta in patches:
                        git(repo, env, "apply", "--check", str(delta))
                        git(repo, env, "apply", "--whitespace=nowarn", str(delta))
                    marker.write_text(wanted + "\n")
                else:
                    marker.write_text("public\n")
            check_git(repo, spec, env)
            current = marker.read_text().strip()
            require(current == wanted,
                    f"{repo}: installed mode {current}, requested {wanted}; use a separate checkout")
            if name == "ggpt" and wanted == "public":
                require(not (repo/"configs/benchmark_sfm.yaml").exists() and not (repo/"sfm").exists()
                        and not (repo/"matching").exists(), "unverified GGPT runtime in public-only tree")
            verify_notices(name, repo)
            if name == "ggpt" and small:
                for rel, expected in small["files"].items():
                    require(digest(local_path(repo, rel)) == expected, f"GGPT profile mismatch: {rel}")
                forbidden = ["ggpt/train.py", "ggpt/dataloader/train_dataset.py", "ggpt/loss.py"]
                if not ggpt_post:
                    forbidden.append("ggpt/model")
                for rel in forbidden:
                    require(not (repo / rel).exists(), f"unexpected training/post source: {rel}")
    checked = 0
    for path, expected in LOCK["files"].items():
        name = owner(path)
        if name not in selected or name == "ggpt":
            continue
        require(digest(local_path(root, path)) == expected, f"source mismatch: {path}")
        checked += 1
    if small:
        print(f"{checked} dependency and {len(small['files'])} GGPT files verified ({mode} profile).")
        return
    print(f"{checked} source/config hashes verified. GGPT/SfM: NOT installed (public-only)")


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--root", type=Path, default=ROOT)
    g = p.add_mutually_exclusive_group(required=True)
    g.add_argument("--public-only", dest="profile", action="store_const", const="public",
                   help="baseline sources without the SfM solver")
    g.add_argument("--scaffold3d", dest="profile", action="store_const", const="scaffold3d",
                   help="paper Scaffold3D with RoMaV2, no GGPT-post or research fork needed; fresh checkout")
    g.add_argument("--ggpt-post", dest="profile", action="store_const", const="ggpt-post",
                   help="Scaffold3D dependencies plus native public GGPT point predictor and H16 val adapter")
    p.add_argument("--verify-only", action="store_true", help="no fetch or modifications")
    p.add_argument("--with-roma1", action="store_true", help="also fetch or verify RoMa v1 for the alternative-matcher experiment (default: RoMaV2)")
    args = p.parse_args()
    install(args.root, args.profile, args.verify_only, with_roma1=args.with_roma1)


if __name__ == "__main__":
    main()
