import json
from pathlib import Path
import subprocess
import tempfile
import unittest
import venv
from scripts.release.dependencies.install import LOCK, ROOT, digest, projects_for_profile


class IsolatedInstall(unittest.TestCase):
    def test_bundled_croco_files_match_install_manifest(self):
        for path, expected in LOCK["files"].items():
            if path.startswith("croco/"):
                with self.subTest(path=path):
                    self.assertEqual(digest(ROOT / path), expected)

    def test_source_profiles_include_only_requested_matcher_and_point_model(self):
        core = {"croco", "ggpt", "pi3", "roma2fork", "vggt"}
        self.assertEqual(projects_for_profile("scaffold3d"), core)
        self.assertEqual(projects_for_profile("ggpt-post"), core | {"pointcept"})
        self.assertEqual(projects_for_profile("scaffold3d", with_roma1=True), core | {"roma"})
        self.assertEqual(projects_for_profile("ggpt-post", with_roma1=True), core | {"roma", "pointcept"})
        self.assertEqual(projects_for_profile("public"), core | {"roma", "pointcept"})
        with self.assertRaises(ValueError):
            projects_for_profile("exact")

    def test_no_site_worker_uses_selected_virtualenv(self):
        smoke = Path(__file__).resolve().parents[1] / "scripts/release/dependencies/smoke.py"
        with tempfile.TemporaryDirectory() as tmp:
            env = Path(tmp).resolve() / "test-env"
            venv.EnvBuilder(with_pip=False).create(env)
            code = ("import json,runpy,sys; m=runpy.run_path(sys.argv[1]); "
                    "print(json.dumps([str(p) for p in m['interpreter_packages']()]))")
            raw = subprocess.check_output([env/"bin/python", "-I", "-S", "-B", "-c", code, smoke], text=True)
            reference = ("import json,sysconfig; "
                         "print(json.dumps([sysconfig.get_path(n) for n in ('purelib', 'platlib')]))")
            expected = subprocess.check_output([env/"bin/python", "-I", "-c", reference], text=True)
            self.assertEqual(set(map(Path, json.loads(raw))), {Path(p).resolve() for p in json.loads(expected)})
