"""Tests for tuned/full_test.py (the native-Windows ctest driver): its pure helpers only."""

import os
import sys
from pathlib import Path

import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from full_test import WindowsFullTest  # noqa: E402


def test_summary_line_pass_matches_full_test_sh() -> None:
    assert (
        WindowsFullTest.summary_line(0)
        == "=== Full test suite summary: ctest passed ==="
    )


def test_summary_line_failure_names_the_exit_status() -> None:
    assert (
        WindowsFullTest.summary_line(8)
        == "=== Full test suite summary: ctest FAILED (exit 8) ==="
    )


def test_ensure_python3_copies_python_exe(tmp_path: Path) -> None:
    scripts = tmp_path / "Scripts"
    scripts.mkdir()
    (scripts / "python.exe").write_bytes(b"launcher")
    python3 = WindowsFullTest.ensure_python3(tmp_path)
    assert python3 == scripts / "python3.exe"
    assert python3.read_bytes() == b"launcher"


def test_ensure_python3_keeps_an_existing_one(tmp_path: Path) -> None:
    scripts = tmp_path / "Scripts"
    scripts.mkdir()
    (scripts / "python.exe").write_bytes(b"new")
    (scripts / "python3.exe").write_bytes(b"old")
    assert WindowsFullTest.ensure_python3(tmp_path).read_bytes() == b"old"


def test_ensure_python3_without_python_exe_fails(tmp_path: Path) -> None:
    with pytest.raises(ValueError):
        WindowsFullTest.ensure_python3(tmp_path)


def test_venv_path_puts_scripts_first(tmp_path: Path) -> None:
    path = WindowsFullTest.venv_path(tmp_path, "C:\\a")
    assert path.split(os.pathsep) == [str(tmp_path / "Scripts"), "C:\\a"]


@pytest.mark.skipif(sys.platform != "win32", reason="Windows executable lookup")
def test_resolved_python3_finds_the_venv_copy_first(tmp_path: Path) -> None:
    scripts = tmp_path / "Scripts"
    scripts.mkdir()
    (scripts / "python.exe").write_bytes(b"x")
    python3 = WindowsFullTest.ensure_python3(tmp_path)
    path = WindowsFullTest.venv_path(tmp_path, os.environ.get("PATH", ""))
    assert WindowsFullTest.resolved_python3(path) == python3


def test_linux_variant_is_refused() -> None:
    with pytest.raises(ValueError, match="full_test.sh"):
        WindowsFullTest("gb10")
