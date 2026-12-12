"""tuned/full_test.py <variant> -- run llama.cpp's ctest suite for ONE native-Windows variant.

Python counterpart of tuned/full_test.sh for the variants whose device file declares
GPU_TUNED_HOST_OS=windows (rtx50-win first); it refuses Linux variants, as build.py does.

    pwsh -File tuned/win-build.ps1 rtx50-win -Toolkit cu134 -Step test

Run it through tuned/win-build.ps1, which sets up the toolchain (the CUDA DLLs, ctest) and
loads HF_TOKEN from ~/.secrets/env/huggingface.env when it is unset.

The log has full_test.sh's name and shape: tuned/build/<cuda-tag>/releases/
TEST_RESULTS_<variant>.log, ending with a "Full test suite summary" line. The whole suite
runs, including the "model" tests, which fetch small models from Hugging Face.

The ctest "python" tests run `python3` from PATH and import the converter (torch, numpy,
...). As on Linux, they get a per-toolkit venv, tuned/build/<cuda-tag>/test-venv, with
tuned/test-requirements.txt and this checkout's gguf-py (editable), first on PATH. A
Windows venv has no python3.exe, so its python.exe is copied to that name.

Three tests find their data files from __FILE__ (tests/../models/templates/..., ../scripts/
...), which the build's /pathmap rewrites to the relative llama.cpp\\tests. ctest runs every
test from the build directory, where that path does not exist, so ctest skips them
(PATH_TRIMMED_TESTS) and this script runs their ctest commands itself from the checkout's
parent directory, where llama.cpp\\tests is the real tests/ directory. Their output and
results go in the same log, and any failure fails the run.
"""

import json
import logging
import os
import re
import shutil
import sys
from datetime import datetime, timezone
from pathlib import Path
from subprocess import PIPE, STDOUT, Popen, run
from typing import Optional, TextIO

REPO = Path(__file__).resolve().parent.parent
DATA_DIR = REPO / "tuned" / "common-data"
# The vendored tuned_common package (tuned/common-py), ahead of any installed copy.
sys.path.insert(0, str(REPO / "tuned" / "common-py"))

from tuned_common.build_target import BuildTarget  # noqa: E402
from tuned_common.build_tree import BuildTree  # noqa: E402
from tuned_common.device_spec import DeviceSpec  # noqa: E402
from tuned_common.host_platform import HostPlatform  # noqa: E402
from tuned_common.toolkit_spec import ToolkitSpec  # noqa: E402

from build import PATHMAP_NAME, WindowsBuild  # noqa: E402

logger = logging.getLogger("tuned.full_test")

PIP_QUIET = ["--quiet", "--disable-pip-version-check"]
CTEST = ["ctest", "-C", "Release"]
# ctest test names whose data paths come from __FILE__ (see the module docstring).
PATH_TRIMMED_TESTS = ("test-jinja", "test-jinja-py", "test-mtmd-impl")


class WindowsFullTest:
    """Runs ctest on the build tuned/build.py made, logging to TEST_RESULTS_<variant>.log."""

    @staticmethod
    def utc_now() -> str:
        """The current UTC time as full_test.sh writes it (2026-12-11T01:02:03Z)."""
        return datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ")

    @staticmethod
    def summary_line(status: int) -> str:
        """full_test.sh's last result line, which release gates read."""
        if status == 0:
            return "=== Full test suite summary: ctest passed ==="
        return f"=== Full test suite summary: ctest FAILED (exit {status}) ==="

    @staticmethod
    def venv_path(venv: Path, path: str) -> str:
        """PATH with the venv's Scripts directory first."""
        return os.pathsep.join([str(venv / "Scripts"), path])

    @staticmethod
    def ensure_python3(venv: Path) -> Path:
        """Give the venv a python3.exe (a copy of its python.exe) for ctest's `python3`.

        Raises:
            ValueError: the venv has no python.exe.
        """
        scripts = venv / "Scripts"
        python = scripts / "python.exe"
        if not python.is_file():
            raise ValueError(f"{python} not found: not a Windows venv")
        python3 = scripts / "python3.exe"
        if not python3.is_file():
            shutil.copy2(python, python3)
        return python3

    @staticmethod
    def resolved_python3(path: str) -> Optional[Path]:
        """The python3 a child process started with <path> would run, or None."""
        found = shutil.which("python3", path=path)
        return Path(found) if found else None

    @staticmethod
    def exclude_regex(names: tuple[str, ...]) -> str:
        """A ctest -E regex matching exactly <names>."""
        return "^(" + "|".join(re.escape(n) for n in names) + ")$"

    @staticmethod
    def trimmed_cwd(repo: Path) -> Path:
        """The directory in which PATHMAP_NAME\\tests is this checkout's tests/.

        Raises:
            ValueError: the checkout's directory is not named PATHMAP_NAME.
        """
        if repo.name != PATHMAP_NAME:
            raise ValueError(
                f"{repo} is not named {PATHMAP_NAME}: the binaries' trimmed paths "
                f"({PATHMAP_NAME}\\tests) cannot resolve to its tests/"
            )
        return repo.parent

    @staticmethod
    def commands_from_show_only(
        show_only: dict, names: tuple[str, ...]
    ) -> dict[str, list[str]]:
        """Each named test's command from ctest --show-only=json-v1 output.

        Raises:
            ValueError: a name is not a ctest test (renamed upstream?), or it sets
                properties this runner does not apply.
        """
        tests = {t["name"]: t for t in show_only.get("tests", [])}
        commands = {}
        for name in names:
            test = tests.get(name)
            if test is None:
                raise ValueError(f"ctest has no test {name}: update PATH_TRIMMED_TESTS")
            extra = {p["name"] for p in test.get("properties", [])} - {
                "LABELS",
                "WORKING_DIRECTORY",
            }
            if extra:
                raise ValueError(f"{name} sets {sorted(extra)}, which are not applied")
            commands[name] = list(test["command"])
        return commands

    @staticmethod
    def stream(cmd: list[str], cwd: Path, env: dict[str, str], log: TextIO) -> int:
        """Run <cmd>, copying its output to stdout and <log>; its exit status."""
        proc = Popen(
            cmd,
            cwd=cwd,
            env=env,
            stdout=PIPE,
            stderr=STDOUT,
            text=True,
            encoding="utf-8",
            errors="replace",
        )
        assert proc.stdout is not None
        for line in proc.stdout:
            sys.stdout.write(line)
            log.write(line)
        return proc.wait()

    @classmethod
    def main(cls, argv: list[str]) -> int:
        """Test the variant named in argv[0]; ctest's exit status, or 1 with a message."""
        logging.basicConfig(level=logging.INFO, format="[tuned/full_test] %(message)s")
        if len(argv) != 1:
            print("usage: tuned/full_test.py <variant>", file=sys.stderr)
            return 1
        try:
            return cls(argv[0]).run()
        except ValueError as e:
            print(f"ERROR: {e}", file=sys.stderr)
            return 1

    def __init__(self, variant: str) -> None:
        """Load and check the variant and toolkit, and find the finished build.

        Raises:
            ValueError: a check fails, or there is no finished build.
        """
        WindowsBuild.check_python(sys.version_info)
        self.device = DeviceSpec.load(DATA_DIR, variant)
        if self.device.host_os != "windows":
            raise ValueError(
                f"{variant} is a {self.device.host_os} variant: use tuned/full_test.sh"
            )
        HostPlatform.assert_matches(self.device)
        self.toolkit = ToolkitSpec.select(DATA_DIR, variant)
        self.toolkit.check_path(os.environ.get("PATH", ""))
        self.target = BuildTarget(variant, self.toolkit.tag)
        self.tree = BuildTree(REPO, self.target)
        self.build_dir = Path(
            os.environ.get("LLAMA_TUNED_BUILD_DIR") or self.tree.out_dir("build")
        )
        self.log = self.tree.out_dir("releases") / f"TEST_RESULTS_{variant}.log"
        self.venv = self.tree.root / "test-venv"
        if (
            not (self.build_dir / "CTestTestfile.cmake").is_file()
            or not (self.build_dir / "bin" / "llama-server.exe").is_file()
        ):
            raise ValueError(
                f"no finished build in {self.build_dir}. Run tuned/build.py {variant} "
                f"for {self.toolkit.tag} first."
            )

    def setup_venv(self) -> str:
        """Create or update the test venv; return the PATH that puts it first.

        Raises:
            ValueError: a venv or pip step fails, or python3 does not resolve to the venv.
        """
        if not (self.venv / "pyvenv.cfg").is_file():
            logger.info("creating the test venv %s", self.venv)
            if run([sys.executable, "-m", "venv", str(self.venv)]).returncode != 0:
                raise ValueError(f"could not create the test venv {self.venv}")
        python = self.venv / "Scripts" / "python.exe"
        requirements = REPO / "tuned" / "test-requirements.txt"
        steps = (
            ([*PIP_QUIET, "-r", str(requirements)], f"install {requirements}"),
            ([*PIP_QUIET, "--no-deps", "-e", str(REPO / "gguf-py")], "install gguf-py"),
        )
        for args, what in steps:
            if run([str(python), "-m", "pip", "install", *args]).returncode != 0:
                raise ValueError(f"could not {what} into {self.venv}")
        python3 = self.ensure_python3(self.venv)
        path = self.venv_path(self.venv, os.environ.get("PATH", ""))
        resolved = self.resolved_python3(path)
        if resolved is None or resolved.resolve() != python3.resolve():
            raise ValueError(
                f"python3 resolves to {resolved}, not the venv's {python3}"
            )
        return path

    def header(self, path: str) -> list[str]:
        """The log's opening lines, as full_test.sh writes them."""
        info_file = self.build_dir / "build-info.json"
        release = "unknown"
        commit = "unknown"
        if info_file.is_file():
            info = json.loads(info_file.read_text(encoding="utf-8"))
            release = info.get("release", release)
            commit = info.get("llama_cpp", {}).get("commit", commit)
        python3 = self.venv / "Scripts" / "python3.exe"
        probe = run(
            [
                str(python3),
                "-c",
                "import sys, torch; print(sys.version.split()[0], torch.__version__)",
            ],
            capture_output=True,
            text=True,
            env={**os.environ, "PATH": path},
        )
        versions = probe.stdout.strip() if probe.returncode == 0 else "torch missing"
        return [
            f"llama.cpp full test suite -- variant={self.target.variant} "
            f"cuda={self.toolkit.nvcc_version()} ({self.toolkit.tag})",
            f"started: {self.utc_now()}",
            f"commit:  {commit}",
            f"release: {release}",
            f"build:   {self.build_dir}",
            "gates: toolkit bin first on PATH (ToolkitSpec.check_path)",
            "tests:   ctest, all labels (main, model, python); "
            f"{', '.join(PATH_TRIMMED_TESTS)} run directly from "
            f"{self.trimmed_cwd(REPO)} (trimmed __FILE__)",
            f"python:  {versions} in {self.venv}",
            f"hf token: {'set' if os.environ.get('HF_TOKEN') else 'unset (anonymous)'}",
            "",
        ]

    def direct_commands(self, env: dict[str, str]) -> dict[str, list[str]]:
        """The ctest commands of PATH_TRIMMED_TESTS, as ctest would run them.

        Raises:
            ValueError: ctest cannot list the tests, or a test is missing.
        """
        listing = run(
            [*CTEST, "--show-only=json-v1"],
            cwd=self.build_dir,
            env=env,
            capture_output=True,
            text=True,
        )
        if listing.returncode != 0:
            raise ValueError(f"ctest --show-only failed: {listing.stderr.strip()}")
        return self.commands_from_show_only(
            json.loads(listing.stdout), PATH_TRIMMED_TESTS
        )

    def run(self) -> int:
        """Set up the venv, run ctest and the direct tests into the log.

        Returns:
            ctest's exit status, else the first failing direct test's, else 0.

        Raises:
            ValueError: the venv cannot be set up, or the direct tests cannot be found.
        """
        path = self.setup_venv()
        env = {**os.environ, "PATH": path}
        cwd = self.trimmed_cwd(REPO)
        direct = self.direct_commands(env)
        self.log.parent.mkdir(parents=True, exist_ok=True)
        with self.log.open("w", encoding="utf-8", newline="\n") as log:
            log.write("\n".join(self.header(path)) + "\n")
            log.flush()
            ctest = [
                *CTEST,
                "--output-on-failure",
                "--no-tests=error",
                "-E",
                self.exclude_regex(PATH_TRIMMED_TESTS),
            ]
            status = self.stream(ctest, self.build_dir, env, log)
            for name, cmd in direct.items():
                log.write(f"\n--- {name} (run directly from {cwd}): {' '.join(cmd)}\n")
                rc = self.stream(cmd, cwd, env, log)
                result = "Passed" if rc == 0 else f"Failed (exit {rc})"
                line = f"--- {name}: {result}\n"
                sys.stdout.write(line)
                log.write(line)
                if rc != 0 and status == 0:
                    status = rc
            summary = self.summary_line(status)
            log.write(f"\n{summary}\nfinished: {self.utc_now()}\n")
        print(summary)
        print(f"Results written to {self.log}")
        return status


if __name__ == "__main__":
    sys.exit(WindowsFullTest.main(sys.argv[1:]))
