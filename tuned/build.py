"""tuned/build.py <variant> -- configure and build llama.cpp for ONE native-Windows variant.

Python counterpart of tuned/build.sh for the variants whose device file declares
GPU_TUNED_HOST_OS=windows (rtx50-win first). Linux variants keep using build.sh; this
script refuses them, so the two never disagree about one variant.

    CUDA_TAG=cu134 TUNED_COMMON_DIR=<tuned-common checkout> python tuned/build.py rtx50-win

Run it through tuned/win-build.ps1, which sets up MSVC, CUDA, CMake and Ninja first.

The shared library and data come from python/tuned_common and devices/, toolkits/ in the
tuned-common checkout TUNED_COMMON_DIR names, and its commit is recorded beside the build,
because Python vendoring (a port of sync-common.sh) does not exist yet. Output layout
and the release label match build.sh: tuned/build/<cuda-tag>/cmake/, release-label.

Windows differences from build.sh, each deliberate:
  - GGML_CUDA_NCCL=OFF: there is no Windows NCCL. repo.env's ON is overridden here.
  - LLAMA_BUILD_BORINGSSL=ON: TLS from upstream's pinned BoringSSL (FetchContent tag
    BORINGSSL_VERSION in vendor/cpp-httplib), since Windows has no system libssl.
  - Path trimming (CL=/experimental:deterministic /pathmap, _LINK_=/DEBUG:NONE) so no
    local path is compiled into the binaries. Needs a fresh build directory.
"""

import logging
import os
import re
import sys
from pathlib import Path
from subprocess import run

REPO = Path(__file__).resolve().parent.parent

logger = logging.getLogger("tuned.build")


class WindowsBuild:
    """Configures and builds one native-Windows variant into tuned/build/<cuda-tag>/cmake."""

    # repo.env keys this script changes on Windows, and to what (see the module docstring).
    WINDOWS_FLAGS = {"GGML_CUDA_NCCL": "OFF", "LLAMA_BUILD_BORINGSSL": "ON"}

    @staticmethod
    def repo_cmake_flags(repo_env: Path) -> list[str]:
        """Read the LLAMA_TUNED_CMAKE_FLAGS=( ... ) array from repo.env, without a shell.

        Raises:
            ValueError: no such array, or an entry that is not a plain -D option.
        """
        text = repo_env.read_text(encoding="utf-8")
        match = re.search(r"^LLAMA_TUNED_CMAKE_FLAGS=\(\n(.*?)^\)", text, re.M | re.S)
        if match is None:
            raise ValueError(f"{repo_env}: no LLAMA_TUNED_CMAKE_FLAGS=( ... ) array")
        flags = []
        for line in match.group(1).splitlines():
            entry = line.split("#", 1)[0].strip()
            if not entry:
                continue
            if re.fullmatch(r"-D[A-Z0-9_]+=[A-Za-z0-9_.-]+", entry) is None:
                raise ValueError(f"{repo_env}: not a plain -D option: {entry!r}")
            flags.append(entry)
        return flags

    @classmethod
    def windows_flags(cls, flags: list[str]) -> list[str]:
        """Apply WINDOWS_FLAGS to repo.env's flags, replacing or adding each key."""
        out = [f for f in flags if f[2:].split("=", 1)[0] not in cls.WINDOWS_FLAGS]
        out += [f"-D{k}={v}" for k, v in cls.WINDOWS_FLAGS.items()]
        return out

    @staticmethod
    def upstream_version(cmakelists: Path) -> str:
        """MAJOR.MINOR.PATCH from CMakeLists.txt's LLAMA_VERSION_* (llama_tuned_upstream_version).

        Raises:
            ValueError: a part is missing.
        """
        text = cmakelists.read_text(encoding="utf-8")
        parts = []
        for part in ("MAJOR", "MINOR", "PATCH"):
            m = re.search(rf"^set\(LLAMA_VERSION_{part} ([0-9]+)\)$", text, re.M)
            if m is None:
                raise ValueError(f"no LLAMA_VERSION_{part} in {cmakelists}")
            parts.append(m.group(1))
        return ".".join(parts)

    @staticmethod
    def check_cache(build_dir: Path, nvcc: Path) -> None:
        """Refuse a CMake cache configured with another nvcc or another source tree.

        Raises:
            ValueError: the cache disagrees; remove the build directory first.
        """
        cache = build_dir / "CMakeCache.txt"
        if not cache.is_file():
            return
        text = cache.read_text(encoding="utf-8", errors="replace")
        for key, want in (
            ("CMAKE_CUDA_COMPILER", nvcc),
            ("CMAKE_HOME_DIRECTORY", REPO),
        ):
            m = re.search(rf"^{key}:[A-Z]*=(.*)$", text, re.M)
            if m and m.group(1) and Path(m.group(1)) != want:
                raise ValueError(
                    f"{cache} has {key}={m.group(1)}, expected {want}; remove {build_dir} first"
                )

    @staticmethod
    def git(repo: Path, *args: str) -> str:
        """Run git in <repo> and return stripped stdout (raises on failure)."""
        return run(
            ["git", "-C", str(repo), *args], capture_output=True, text=True, check=True
        ).stdout.strip()

    @classmethod
    def main(cls, argv: list[str]) -> int:
        """Build the variant named in argv[0]; 0 on success, 1 with a message otherwise."""
        logging.basicConfig(level=logging.INFO, format="[tuned/build] %(message)s")
        if len(argv) != 1:
            print("usage: tuned/build.py <variant>", file=sys.stderr)
            return 1
        common_dir = Path(os.environ.get("TUNED_COMMON_DIR", ""))
        if not (common_dir / "python" / "tuned_common").is_dir():
            print(
                "ERROR: set TUNED_COMMON_DIR to a tuned-common checkout with python/tuned_common.",
                file=sys.stderr,
            )
            return 1
        sys.path.insert(0, str(common_dir / "python"))
        try:
            cls(common_dir, argv[0]).build()
        except ValueError as e:
            print(f"ERROR: {e}", file=sys.stderr)
            return 1
        return 0

    def __init__(self, common_dir: Path, variant: str) -> None:
        """Load and check the variant and toolkit; nothing is written yet.

        Raises:
            ValueError: a check fails.
        """
        from tuned_common.build_jobs import BuildJobs
        from tuned_common.build_target import BuildTarget
        from tuned_common.build_tree import BuildTree
        from tuned_common.device_spec import DeviceSpec
        from tuned_common.git_repo import GitRepo
        from tuned_common.host_platform import HostPlatform
        from tuned_common.release_label import ReleaseLabel
        from tuned_common.toolkit_spec import ToolkitSpec

        self._labels = ReleaseLabel
        self._repo = GitRepo(REPO)
        self._jobs = BuildJobs.default()
        self.common_dir = common_dir
        self.device = DeviceSpec.load(common_dir, variant)
        if self.device.host_os != "windows":
            raise ValueError(
                f"{variant} is a {self.device.host_os} variant: use tuned/build.sh"
            )
        HostPlatform.assert_matches(self.device)
        self.toolkit = ToolkitSpec.select(common_dir, variant)
        self.nvcc_version = self.toolkit.nvcc_version()
        self.toolkit.check_path(os.environ.get("PATH", ""))
        self.target = BuildTarget(variant, self.toolkit.tag)
        self.tree = BuildTree(REPO, self.target)
        self.build_dir = Path(
            os.environ.get("LLAMA_TUNED_BUILD_DIR") or self.tree.out_dir("build")
        )

    def build(self) -> None:
        """Allocate the release tag, configure with CMake and build.

        Raises:
            ValueError: a missing UI, a stale cache, or a failed CMake step.
        """
        if not (REPO / "ui" / "apps" / "chat" / "dist" / "index.html").is_file():
            raise ValueError(
                f"{REPO / 'ui/apps/chat/dist/index.html'} not found. Extract the ui/ tree of a "
                "llama-ui-tuned tarball there first; a build without it would fetch or "
                "npm-build an unaudited UI."
            )
        self.check_cache(self.build_dir, self.toolkit.nvcc)
        self.tree.claim()
        label = self._labels.allocate(self._repo)
        tag = self._labels.native_tag(
            self.target, label, self.upstream_version(REPO / "CMakeLists.txt")
        )
        self.build_dir.mkdir(parents=True, exist_ok=True)
        (self.build_dir / "release-label").write_text(
            tag + "\n", encoding="utf-8", newline="\n"
        )
        common_commit = self.git(self.common_dir, "rev-parse", "HEAD")
        dirty = self.git(self.common_dir, "status", "--porcelain")
        (self.build_dir / "tuned-common-commit").write_text(
            f"{common_commit}{' (dirty)' if dirty else ''}\n",
            encoding="utf-8",
            newline="\n",
        )
        env = dict(os.environ)
        env["CL"] = (
            f"/experimental:deterministic /pathmap:{REPO}=llama.cpp "
            f"/pathmap:{self.build_dir}=build"
        )
        env["_LINK_"] = "/DEBUG:NONE"
        flags = self.windows_flags(self.repo_cmake_flags(REPO / "tuned" / "repo.env"))
        commit = self.git(REPO, "rev-parse", "--short", "HEAD")
        logger.info(
            "llama.cpp %s (commit %s, tuned-common %s): %s (nvcc %s), sm_%s",
            tag,
            commit,
            common_commit[:9],
            self.toolkit.tag,
            self.nvcc_version,
            self.device.cuda_arch,
        )
        logger.info(
            "build dir %s; CL=%s; _LINK_=%s", self.build_dir, env["CL"], env["_LINK_"]
        )
        configure = [
            "cmake",
            "-S",
            str(REPO),
            "-B",
            str(self.build_dir),
            "-G",
            "Ninja",
            *flags,
            f"-DLLAMA_TUNED_RELEASE={tag}",
            f"-DCMAKE_CUDA_COMPILER={self.toolkit.nvcc.as_posix()}",
            f"-DCMAKE_CUDA_ARCHITECTURES={self.device.cmake_arch}",
        ]
        if run(configure, env=env, check=False).returncode != 0:
            raise ValueError("cmake configure failed")
        compile_cmd = [
            "cmake",
            "--build",
            str(self.build_dir),
            "--config",
            "Release",
            "-j",
            str(self._jobs),
        ]
        if run(compile_cmd, env=env, check=False).returncode != 0:
            raise ValueError("cmake build failed")
        logger.info("built %s", self.build_dir / "bin")


if __name__ == "__main__":
    sys.exit(WindowsBuild.main(sys.argv[1:]))
