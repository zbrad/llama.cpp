"""Tests for tuned/build.py (the native-Windows build driver): its pure helpers only."""

import sys
from pathlib import Path

import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from build import REPO, WindowsBuild  # noqa: E402


def test_repo_cmake_flags_reads_tracked_repo_env() -> None:
    flags = WindowsBuild.repo_cmake_flags(REPO / "tuned" / "repo.env")
    assert "-DGGML_CUDA=ON" in flags and "-DGGML_CUDA_NCCL=ON" in flags


def test_repo_cmake_flags_rejects_shell(tmp_path: Path) -> None:
    f = tmp_path / "repo.env"
    f.write_text("LLAMA_TUNED_CMAKE_FLAGS=(\n    -DX=$(id)\n)\n", encoding="utf-8")
    with pytest.raises(ValueError):
        WindowsBuild.repo_cmake_flags(f)


def test_repo_cmake_flags_missing_array_fails(tmp_path: Path) -> None:
    f = tmp_path / "repo.env"
    f.write_text("OTHER=1\n", encoding="utf-8")
    with pytest.raises(ValueError):
        WindowsBuild.repo_cmake_flags(f)


def test_windows_flags_turns_nccl_off_and_adds_boringssl() -> None:
    out = WindowsBuild.windows_flags(["-DGGML_CUDA=ON", "-DGGML_CUDA_NCCL=ON"])
    assert out == [
        "-DGGML_CUDA=ON",
        "-DGGML_CUDA_NCCL=OFF",
        "-DLLAMA_BUILD_BORINGSSL=ON",
    ]


def test_upstream_version_reads_cmakelists() -> None:
    assert WindowsBuild.upstream_version(REPO / "CMakeLists.txt").count(".") == 2


def test_check_cache_refuses_other_nvcc(tmp_path: Path) -> None:
    (tmp_path / "CMakeCache.txt").write_text(
        "CMAKE_CUDA_COMPILER:FILEPATH=C:/other/nvcc.exe\n", encoding="utf-8"
    )
    with pytest.raises(ValueError):
        WindowsBuild.check_cache(tmp_path, Path("C:/cuda/bin/nvcc.exe"))


def test_check_cache_accepts_same_nvcc(tmp_path: Path) -> None:
    (tmp_path / "CMakeCache.txt").write_text(
        f"CMAKE_CUDA_COMPILER:FILEPATH=C:/cuda/bin/nvcc.exe\nCMAKE_HOME_DIRECTORY:INTERNAL={REPO.as_posix()}\n",
        encoding="utf-8",
    )
    WindowsBuild.check_cache(tmp_path, Path("C:/cuda/bin/nvcc.exe"))


def test_check_python_accepts_minimum_and_newer() -> None:
    for version in ((3, 14, 10), (3, 14, 11, "final", 0), (3, 15, 0)):
        WindowsBuild.check_python(version)


def test_check_python_refuses_older() -> None:
    for version in ((3, 14, 8), (3, 13, 11), (3, 14, 9, "final", 0)):
        with pytest.raises(ValueError, match="older than 3.14.10"):
            WindowsBuild.check_python(version)
