"""Tests for tuned/full_test.py (the native-Windows ctest driver): its pure helpers only."""

import os
import re
import sys
from pathlib import Path

import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from build import PATHMAP_NAME  # noqa: E402
from full_test import PATH_TRIMMED_TESTS, WindowsFullTest  # noqa: E402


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


def test_exclude_regex_matches_only_the_exact_names() -> None:
    rx = re.compile(WindowsFullTest.exclude_regex(PATH_TRIMMED_TESTS))
    assert all(rx.search(n) for n in PATH_TRIMMED_TESTS)
    assert not rx.search("test-jinja-other") and not rx.search("x-test-jinja")


def test_trimmed_cwd_is_the_parent_of_a_checkout_named_for_pathmap(
    tmp_path: Path,
) -> None:
    repo = tmp_path / PATHMAP_NAME
    assert WindowsFullTest.trimmed_cwd(repo) == tmp_path


def test_trimmed_cwd_refuses_another_checkout_name(tmp_path: Path) -> None:
    with pytest.raises(ValueError):
        WindowsFullTest.trimmed_cwd(tmp_path / "llama.cpp-2")


SHOW_ONLY = {
    "tests": [
        {
            "name": "test-jinja-py",
            "command": ["C:/b/bin/test-jinja.exe", "-py"],
            "properties": [
                {"name": "LABELS", "value": ["python behavior"]},
                {"name": "WORKING_DIRECTORY", "value": "."},
            ],
        },
        {"name": "test-other", "command": ["C:/b/bin/test-other.exe"]},
    ]
}


def test_commands_from_show_only_keeps_the_arguments() -> None:
    commands = WindowsFullTest.commands_from_show_only(SHOW_ONLY, ("test-jinja-py",))
    assert commands == {"test-jinja-py": ["C:/b/bin/test-jinja.exe", "-py"]}


def test_commands_from_show_only_missing_test_fails() -> None:
    with pytest.raises(ValueError, match="PATH_TRIMMED_TESTS"):
        WindowsFullTest.commands_from_show_only(SHOW_ONLY, ("test-gone",))


def test_commands_from_show_only_unapplied_property_fails() -> None:
    show = {
        "tests": [
            {
                "name": "t",
                "command": ["t.exe"],
                "properties": [{"name": "ENVIRONMENT", "value": ["A=1"]}],
            }
        ]
    }
    with pytest.raises(ValueError, match="ENVIRONMENT"):
        WindowsFullTest.commands_from_show_only(show, ("t",))


def test_linux_variant_is_refused() -> None:
    with pytest.raises(ValueError, match="full_test.sh"):
        WindowsFullTest("gb10")
