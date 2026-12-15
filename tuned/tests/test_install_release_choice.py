"""Tests for install.sh's automatic release choice: pre-releases are skipped unless asked for,
and every implicit choice is explained.

install.sh runs against a fake `curl` that serves a releases JSON fixture for the GitHub API
listing and fails every other request, so the script stops at the asset lookup, after it has
printed its choice. No network and no GPU are needed.
"""

import json
import os
import stat
import subprocess
from pathlib import Path
from typing import Optional

import pytest

INSTALL_SH = Path(__file__).resolve().parents[2] / "install.sh"

FAKE_CURL = """#!/bin/bash
# Serve the fixture for the releases listing; fail anything else (asset lookups, downloads).
for a in "$@"; do
    case "$a" in
        *api.github.com/repos/*/releases\\?per_page=*) cat "$FAKE_RELEASES_JSON"; exit 0 ;;
    esac
done
exit 22
"""


class install_run:
    """One install.sh run against a fixture release list."""

    def __init__(self, tmp_path: Path, releases: list[tuple[str, bool]], compact: bool = False) -> None:
        """Write the fixture and the fake curl.

        Args:
            tmp_path: pytest's per-test directory.
            releases: (tag, is_prerelease) in the order GitHub would list them.
            compact: write the JSON on one line instead of pretty-printed.
        """
        self.tmp_path = tmp_path
        objects = [
            {
                "url": f"https://api.github.com/repos/zbrad/llama.cpp/releases/{i}",
                "author": {"login": "someone", "type": "User"},
                "tag_name": tag,
                "draft": False,
                "prerelease": pre,
                "assets": [{"name": f"llama-cpp-{tag[1:]}.tar.gz", "uploader": {"login": "someone"}}],
            }
            for i, (tag, pre) in enumerate(releases)
        ]
        fixture = tmp_path / "releases.json"
        fixture.write_text(json.dumps(objects) if compact else json.dumps(objects, indent=2), encoding="utf-8")
        bin_dir = tmp_path / "bin"
        bin_dir.mkdir()
        curl = bin_dir / "curl"
        curl.write_text(FAKE_CURL, encoding="utf-8")
        curl.chmod(curl.stat().st_mode | stat.S_IEXEC)
        self.env = {
            "PATH": f"{bin_dir}:{os.environ['PATH']}",
            "HOME": str(tmp_path),
            "FAKE_RELEASES_JSON": str(fixture),
            "LLAMA_CPP_VARIANT": "gb10",
        }

    def run(self, cuda_version: str = "13.5", extra_env: Optional[dict[str, str]] = None) -> str:
        """Run install.sh and return its stderr (where it prints its choices).

        Args:
            cuda_version: LLAMA_CPP_CUDA_VERSION for the run.
            extra_env: more environment variables.

        Returns:
            The combined stderr text.
        """
        env = dict(self.env, LLAMA_CPP_CUDA_VERSION=cuda_version, **(extra_env or {}))
        proc = subprocess.run(
            ["bash", str(INSTALL_SH), "--dir", str(self.tmp_path / "install")],
            env=env,
            capture_output=True,
            text=True,
            timeout=60,
            check=False,
        )
        return proc.stderr


RELEASES = [
    ("v1.1.1-20261210.1-gb10-cu135", True),
    ("v1.1.1-20261210.0-gb10-cu134", True),
    ("v1.1.1-20261210.0-rtx40-cu135", False),
    ("v1.1.1-20261204.0-gb10-cu135", False),
    ("v1.1.1-20261204.0-gb10-cu134", False),
    ("v1.0.0-20261115.1-gb10-cu135", False),
]


@pytest.mark.parametrize("compact", [False, True])
def test_release_choice_skips_prerelease_by_default(tmp_path: Path, compact: bool) -> None:
    err = install_run(tmp_path, RELEASES, compact=compact).run()
    assert ">>> Release: v1.1.1-20261204.0-gb10-cu135\n" in err
    assert "newest release for gb10 cu135 (of 2;" in err
    assert "skipped 1 newer pre-release(s): v1.1.1-20261210.1-gb10-cu135" in err
    assert "LLAMA_CPP_PRERELEASE=1" in err


def test_release_choice_includes_prerelease_when_asked(tmp_path: Path) -> None:
    err = install_run(tmp_path, RELEASES).run(extra_env={"LLAMA_CPP_PRERELEASE": "1"})
    assert ">>> Release: v1.1.1-20261210.1-gb10-cu135\n" in err
    assert "newest release or pre-release (LLAMA_CPP_PRERELEASE=1) for gb10 cu135 (of 3;" in err
    assert "skipped" not in err


def test_release_choice_pinned_tag_may_be_prerelease(tmp_path: Path) -> None:
    err = install_run(tmp_path, RELEASES).run(extra_env={"LLAMA_CPP_TAG": "v1.1.1-20261210.0-gb10-cu134"})
    assert ">>> Release: v1.1.1-20261210.0-gb10-cu134\n" in err
    assert ">>>   from LLAMA_CPP_TAG" in err


def test_release_choice_fallback_explains_minor_compat(tmp_path: Path) -> None:
    err = install_run(tmp_path, RELEASES).run(cuda_version="13.6")
    assert ">>> Release: v1.1.1-20261204.0-gb10-cu135\n" in err
    assert "no release for gb10 cu136, so the newest for CUDA 13.x (of 3)" in err
    assert "skipped 2 newer pre-release(s)" in err


def test_release_choice_only_prereleases_names_override(tmp_path: Path) -> None:
    err = install_run(tmp_path, [("v1.1.1-20261210.1-gb10-cu135", True)]).run()
    assert "only pre-releases (newest: v1.1.1-20261210.1-gb10-cu135)" in err
    assert "LLAMA_CPP_TAG=v1.1.1-20261210.1-gb10-cu135" in err


def test_release_choice_explains_variant_cuda_dir_and_ref(tmp_path: Path) -> None:
    err = install_run(tmp_path, RELEASES).run()
    assert "Variant:      gb10 (from LLAMA_CPP_VARIANT)" in err
    assert "CUDA version: 13.5 (cu135; from LLAMA_CPP_CUDA_VERSION)" in err
    assert "(from --dir)" in err
    assert "Helper files: from v1.1.1-20261204.0-gb10-cu135 (the release's own tag; set REPO_REF to override)" in err


def test_release_choice_stamp_outranks_older_labels(tmp_path: Path) -> None:
    """A UTC stamp tag (2026-12-15) ranks above every <date>.<seq> tag, even a later day's."""
    releases = [
        ("v1.1.1-20261216.3-gb10-cu135", False),
        ("v1.1.1-202612150004-gb10-cu135", False),
        ("v1.1.1-20261215.1-gb10-cu135", False),
    ]
    err = install_run(tmp_path, releases).run()
    assert ">>> Release: v1.1.1-202612150004-gb10-cu135\n" in err


def test_release_choice_later_stamp_wins(tmp_path: Path) -> None:
    releases = [
        ("v1.1.1-202612152359-gb10-cu135", False),
        ("v1.1.1-202612160001-gb10-cu135", False),
    ]
    err = install_run(tmp_path, releases).run()
    assert ">>> Release: v1.1.1-202612160001-gb10-cu135\n" in err
