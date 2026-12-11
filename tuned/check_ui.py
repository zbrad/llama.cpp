"""tuned/check_ui.py <build-dir> -- refuse unless the web UI embedded in a build is the audited one.

Python replacement for tuned/check-ui.sh, so the check runs the same on Linux and native
Windows. It refuses unless the UI embedded in <build-dir>'s llama-server is the one built by
the llama-ui-tuned repo (patched dependency set, audited), and that UI was built from the same
ui/ sources (ui/apps/chat and the ui/lib packages it builds from) this checkout has.

Why: upstream's CMake falls back to `npm ci` of upstream's lockfile, or to a download, when
ui/apps/chat/dist is absent. Either would ship an unaudited bundle without any visible sign.

Two checks:
  1. Content: every asset the build embedded (<build-dir>/ui/apps/chat/ui-gzip/_gzip/*, the
     gzipped files ui.cpp is generated from) decompresses to the same bytes as the same path
     in the llama-ui-tuned tarball's ui/ tree, and the file sets are equal.
  2. Skew: the tarball's BUILD_INFO source_commit has the same ui/ tree as HEAD. Compared by
     tree, not by commit: unrelated llama.cpp commits do not make the UI stale.

The tarball is $LLAMA_UI_TARBALL, else the newest dist/llama-ui-tuned-*.tar.gz in
$LLAMA_UI_REPO (default ~/gh/llama-ui-tuned); its .sha256 file must verify.
On success the last stdout line is "<ui name> <tarball sha256>".
"""

import gzip
import hashlib
import logging
import os
import sys
import tarfile
import tempfile
from pathlib import Path

REPO = Path(__file__).resolve().parent.parent
# The vendored tuned_common package (tuned/common-py), ahead of any installed copy.
sys.path.insert(0, str(REPO / "tuned" / "common-py"))

from tuned_common.git_repo import GitRepo  # noqa: E402

logger = logging.getLogger("tuned.check_ui")

GZ_SUBDIR = Path("ui") / "apps" / "chat" / "ui-gzip" / "_gzip"
TARBALL_GLOB = "llama-ui-tuned-*.tar.gz"
# Differences listed before giving up, as check-ui.sh's `diff | head -20`.
MAX_LISTED = 20


class CheckUi:
    """Checks the UI embedded in one build directory against a llama-ui-tuned tarball."""

    def __init__(self, build_dir: Path, tarball: Path, repo: Path = REPO) -> None:
        """Remember what to compare; nothing is read yet."""
        self.build_dir = build_dir
        self.tarball = tarball
        self.repo = repo

    @staticmethod
    def find_tarball(env: dict[str, str]) -> Path:
        """$LLAMA_UI_TARBALL, else the newest tarball in $LLAMA_UI_REPO/dist.

        Raises:
            ValueError: none found.
        """
        named = env.get("LLAMA_UI_TARBALL")
        if named:
            return Path(named)
        ui_repo = Path(
            env.get("LLAMA_UI_REPO") or Path.home() / "gh" / "llama-ui-tuned"
        )
        found = sorted((ui_repo / "dist").glob(TARBALL_GLOB), key=lambda p: p.name)
        if not found:
            raise ValueError("no llama-ui-tuned tarball found (set LLAMA_UI_TARBALL).")
        return found[-1]

    @staticmethod
    def sha256(data: bytes) -> str:
        """Hex SHA-256 of <data>."""
        return hashlib.sha256(data).hexdigest()

    @classmethod
    def verify_sha256(cls, tarball: Path) -> str:
        """Check <tarball> against <tarball>.sha256 (sha256sum format); return the digest.

        Raises:
            ValueError: the file is missing, names another file, or does not match.
        """
        sums = Path(f"{tarball}.sha256")
        if not tarball.is_file():
            raise ValueError(f"{tarball} not found.")
        if not sums.is_file():
            raise ValueError(f"{sums} not found.")
        fields = sums.read_text(encoding="utf-8").split()
        if len(fields) != 2 or fields[1].lstrip("*") != tarball.name:
            raise ValueError(f"{sums} is not one '<sha256>  {tarball.name}' line.")
        digest = cls.sha256(tarball.read_bytes())
        if digest != fields[0].lower():
            raise ValueError(f"{tarball} does not match its .sha256.")
        return digest

    @staticmethod
    def tree_digests(root: Path, decompress: bool) -> dict[str, str]:
        """{posix path relative to <root>: SHA-256 of the content}, gunzipped if asked."""
        out = {}
        for path in sorted(p for p in root.rglob("*") if p.is_file()):
            data = path.read_bytes()
            if decompress:
                data = gzip.decompress(data)
            out[path.relative_to(root).as_posix()] = CheckUi.sha256(data)
        return out

    @staticmethod
    def differences(want: dict[str, str], have: dict[str, str]) -> list[str]:
        """Human-readable lines for each path missing, extra or different, sorted by path."""
        lines = []
        for name in sorted(want.keys() | have.keys()):
            if name not in have:
                lines.append(f"missing from the build: {name}")
            elif name not in want:
                lines.append(f"not in the tarball: {name}")
            elif want[name] != have[name]:
                lines.append(f"differs: {name}")
        return lines

    @staticmethod
    def read_build_info(path: Path) -> dict[str, str]:
        """BUILD_INFO's key=value lines as a dict."""
        info = {}
        for line in path.read_text(encoding="utf-8").splitlines():
            key, sep, value = line.partition("=")
            if sep:
                info[key.strip()] = value.strip()
        return info

    @staticmethod
    def extract(tarball: Path, dest: Path) -> Path:
        """Extract <tarball> into <dest> and return its single top-level directory.

        Raises:
            ValueError: the archive does not hold exactly one top-level directory.
        """
        with tarfile.open(tarball, "r:gz") as tar:
            tar.extractall(dest, filter="data")
        tops = list(dest.iterdir())
        if len(tops) != 1 or not tops[0].is_dir():
            raise ValueError(f"{tarball} does not hold one top-level directory.")
        return tops[0]

    def check_skew(self, source_commit: str) -> str:
        """Require ui/ at <source_commit> to be the same tree as HEAD's; return the tree id.

        Raises:
            ValueError: the commit is unknown here, or the trees differ.
        """
        git = GitRepo(self.repo)
        ui_tree = git.output("rev-parse", f"{source_commit}:ui")
        if ui_tree is None:
            raise ValueError(
                f"source commit {source_commit} not in this checkout; fetch it, or rebuild the "
                "UI from this checkout (tuned/sync-upstream.sh in llama-ui-tuned)."
            )
        head_tree = git.output("rev-parse", "HEAD:ui")
        if ui_tree != head_tree:
            raise ValueError(
                f"ui/ differs between the UI's source {source_commit[:9]} and HEAD; rebuild "
                "the UI (re-run tuned/sync-upstream.sh in llama-ui-tuned)."
            )
        return ui_tree

    def run(self) -> str:
        """Run both checks; return "<ui name> <tarball sha256>".

        Raises:
            ValueError: a check fails.
        """
        gz_dir = self.build_dir / GZ_SUBDIR
        if not gz_dir.is_dir():
            raise ValueError(
                f"{gz_dir} not found: this build embedded no gzipped UI assets (needs "
                "LLAMA_UI_GZIP=ON and a dist from llama-ui-tuned)."
            )
        digest = self.verify_sha256(self.tarball)
        with tempfile.TemporaryDirectory() as work:
            root = self.extract(self.tarball, Path(work))
            if not (root / "ui").is_dir() or not (root / "BUILD_INFO").is_file():
                raise ValueError(f"{self.tarball} has no ui/ tree or BUILD_INFO.")
            want = self.tree_digests(root / "ui", decompress=False)
            info = self.read_build_info(root / "BUILD_INFO")
        have = self.tree_digests(gz_dir, decompress=True)
        diffs = self.differences(want, have)
        if diffs:
            for line in diffs[:MAX_LISTED]:
                logger.error("%s", line)
            raise ValueError(
                f"the UI embedded in {self.build_dir} is not the llama-ui-tuned build "
                f"{self.tarball.name}."
            )
        source_commit = info.get("source_commit", "")
        if not source_commit:
            raise ValueError("BUILD_INFO has no source_commit.")
        tree = self.check_skew(source_commit)
        name = info.get("name", "")
        logger.info(
            "UI ok: %s, %d assets identical, ui/ tree %s == source %s",
            name,
            len(want),
            tree[:9],
            source_commit[:9],
        )
        return f"{name} {digest}"

    @classmethod
    def main(cls, argv: list[str]) -> int:
        """CLI entry: 0 and the result line on stdout, or 1 with a message on stderr."""
        logging.basicConfig(level=logging.INFO, format="%(message)s")
        if len(argv) != 1:
            print("usage: tuned/check_ui.py <build-dir>", file=sys.stderr)
            return 1
        try:
            tarball = cls.find_tarball(dict(os.environ))
            print(cls(Path(argv[0]), tarball).run())
        except ValueError as e:
            print(f"ERROR (check-ui): {e}", file=sys.stderr)
            return 1
        return 0


if __name__ == "__main__":
    sys.exit(CheckUi.main(sys.argv[1:]))
