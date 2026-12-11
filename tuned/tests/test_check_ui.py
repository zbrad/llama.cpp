"""Tests for tuned/check_ui.py, against a synthetic tarball, build directory and git repo."""

import gzip
import hashlib
import io
import subprocess
import sys
import tarfile
from pathlib import Path

import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from check_ui import GZ_SUBDIR, CheckUi  # noqa: E402

ASSETS = {"index.html": b"<html>ui</html>", "_app/app.js": b"console.log(1)"}


class _Fixture:
    """A git repo with a ui/ tree, a llama-ui-tuned tarball built from it, and a build dir."""

    def __init__(self, root: Path) -> None:
        """Create all three under <root>."""
        self.repo = root / "repo"
        (self.repo / "ui").mkdir(parents=True)
        (self.repo / "ui" / "package.json").write_text("{}", encoding="utf-8")
        self.git("init", "-q")
        self.git("add", "-A")
        self.git(
            "-c",
            "user.name=t",
            "-c",
            "user.email=t@example.invalid",
            "commit",
            "-q",
            "-m",
            "ui",
        )
        self.commit = self.git("rev-parse", "HEAD")
        self.tarball = root / "dist" / "llama-ui-tuned-20260101.tar.gz"
        self.write_tarball(self.tarball, ASSETS, self.commit)
        self.build_dir = root / "build"
        self.write_build(ASSETS)

    def git(self, *args: str) -> str:
        """Run git in the repo; stripped stdout."""
        return subprocess.run(
            ["git", "-C", str(self.repo), *args],
            capture_output=True,
            text=True,
            check=True,
        ).stdout.strip()

    @staticmethod
    def write_tarball(path: Path, assets: dict[str, bytes], commit: str) -> None:
        """A tarball with one top directory holding ui/<assets> and BUILD_INFO, plus .sha256."""
        path.parent.mkdir(parents=True, exist_ok=True)
        files = {f"top/ui/{k}": v for k, v in assets.items()}
        files["top/BUILD_INFO"] = (
            f"name={path.name[:-7]}\nsource_commit={commit}\n".encode()
        )
        with tarfile.open(path, "w:gz") as tar:
            for name, data in files.items():
                info = tarfile.TarInfo(name)
                info.size = len(data)
                tar.addfile(info, io.BytesIO(data))
        digest = hashlib.sha256(path.read_bytes()).hexdigest()
        Path(f"{path}.sha256").write_text(f"{digest}  {path.name}\n", encoding="utf-8")

    def write_build(self, assets: dict[str, bytes]) -> None:
        """The build's gzipped copies of <assets>."""
        for name, data in assets.items():
            out = self.build_dir / GZ_SUBDIR / name
            out.parent.mkdir(parents=True, exist_ok=True)
            out.write_bytes(gzip.compress(data))

    def check(self) -> str:
        """Run the check."""
        return CheckUi(self.build_dir, self.tarball, self.repo).run()


@pytest.fixture
def fx(tmp_path: Path) -> _Fixture:
    """A matching tarball, build and repo."""
    return _Fixture(tmp_path)


def test_run_matching_ui_passes(fx: _Fixture) -> None:
    name, digest = fx.check().split()
    assert name == "llama-ui-tuned-20260101"
    assert digest == hashlib.sha256(fx.tarball.read_bytes()).hexdigest()


def test_run_changed_asset_fails(fx: _Fixture) -> None:
    fx.write_build({"index.html": b"<html>other</html>"})
    with pytest.raises(ValueError, match="not the llama-ui-tuned build"):
        fx.check()


def test_run_extra_asset_fails(fx: _Fixture) -> None:
    fx.write_build({"extra.js": b"x"})
    with pytest.raises(ValueError, match="not the llama-ui-tuned build"):
        fx.check()


def test_run_bad_sha256_fails(fx: _Fixture) -> None:
    Path(f"{fx.tarball}.sha256").write_text(
        f"{'0' * 64}  {fx.tarball.name}\n", encoding="utf-8"
    )
    with pytest.raises(ValueError, match="does not match"):
        fx.check()


def test_run_ui_tree_changed_since_source_fails(fx: _Fixture) -> None:
    (fx.repo / "ui" / "package.json").write_text('{"v": 2}', encoding="utf-8")
    fx.git(
        "-c",
        "user.name=t",
        "-c",
        "user.email=t@example.invalid",
        "commit",
        "-q",
        "-am",
        "ui2",
    )
    with pytest.raises(ValueError, match="ui/ differs"):
        fx.check()


def test_run_unrelated_commit_passes(fx: _Fixture) -> None:
    (fx.repo / "README").write_text("x", encoding="utf-8")
    fx.git("add", "README")
    fx.git(
        "-c",
        "user.name=t",
        "-c",
        "user.email=t@example.invalid",
        "commit",
        "-q",
        "-m",
        "doc",
    )
    assert fx.check().startswith("llama-ui-tuned-20260101 ")


def test_run_unknown_source_commit_fails(fx: _Fixture) -> None:
    fx.write_tarball(fx.tarball, ASSETS, "f" * 40)
    with pytest.raises(ValueError, match="not in this checkout"):
        fx.check()


def test_run_without_gzip_dir_fails(fx: _Fixture, tmp_path: Path) -> None:
    with pytest.raises(ValueError, match="no gzipped UI assets"):
        CheckUi(tmp_path / "empty", fx.tarball, fx.repo).run()


def test_find_tarball_picks_newest(fx: _Fixture) -> None:
    newer = fx.tarball.parent / "llama-ui-tuned-20260202.tar.gz"
    newer.write_bytes(b"")
    ui_repo = str(fx.tarball.parent.parent)
    assert CheckUi.find_tarball({"LLAMA_UI_REPO": ui_repo}) == newer


def test_find_tarball_env_override_wins(fx: _Fixture) -> None:
    assert CheckUi.find_tarball({"LLAMA_UI_TARBALL": "x.tar.gz"}) == Path("x.tar.gz")


def test_find_tarball_none_fails(tmp_path: Path) -> None:
    with pytest.raises(ValueError):
        CheckUi.find_tarball({"LLAMA_UI_REPO": str(tmp_path)})
