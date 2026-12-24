"""The zbrad .venv package validation check (H15): a build or test venv holds zbrad's
build of every package zbrad publishes, never another build of the same package.

User, 2026-12-19: "if we have a zbrad/* package, there should not be a different version
installed in a venv we are using for testing or build". A stray PyPI wheel silently
changes what is built against or tested; gpu_tuned_audit_pinned only warns, and only for
the packages each repo thinks to name, so this check is separate and fails.

What zbrad publishes is the table below, taken from every wheel attached to a zbrad
GitHub release on 2026-12-19 (`gh api repos/zbrad/<repo>/releases`, every repo). Each
entry says how zbrad's build is told apart from anyone else's:

- VARIANT: the local version starts with the venv's variant ("-" read as ".", as PEP 440
  normalizes it) and ".cu": torch 2.15.0+gb10.cu134.20261112.0, flash_attn 2.8.4+gb10.cu133;
- a fixed prefix: rmm-cu13 26.10.0+shared.cu134..., pyzmq 27.3.0+ipc.20261110.0;
- ORIGIN: no local version at all (faiss 1.14.1), so only pip's record of where the
  wheel came from (direct_url.json) can tell; it must name github.com/zbrad/.

Pin files (requirements files) add a second rule: a package pinned to a zbrad release URL
(`name @ https://github.com/zbrad/...whl`) must be installed at exactly that version.

The venv is read from its site-packages (dist-info), not by running its interpreter.
"""

from importlib.metadata import Distribution, distributions
from logging import getLogger
from pathlib import Path
from re import compile as compile_re, sub
from typing import Optional
from urllib.parse import unquote

from tuned_common.venv_check import ERR, OUT, Lines

logger = getLogger(__name__)

VARIANT = "<variant>.cu"
ORIGIN = "<origin>"
_ZBRAD_URL = "github.com/zbrad/"
_PIN_RE = compile_re(r"^\s*([A-Za-z0-9][A-Za-z0-9._-]*)\s*@\s*([^\s;]+)")


class ZbradVenvCheck:
    """Checks a venv's zbrad-published packages; rc 1 for any other build of one."""

    # distribution name (normalized) -> (zbrad repo, how its build is recognized)
    PUBLISHED: dict[str, tuple[str, str]] = {
        "torch": ("pytorch", VARIANT),
        "torchvision": ("vision", VARIANT),
        "flashinfer-python": ("flashinfer", VARIANT),
        "flashinfer-jit-cache": ("flashinfer", VARIANT),
        "flashinfer-jit-cache-sm89": ("flashinfer", VARIANT),
        "flashinfer-jit-cache-sm120a": ("flashinfer", VARIANT),
        "flashinfer-jit-cache-sm121a": ("flashinfer", VARIANT),
        "vllm": ("vllm", VARIANT),
        "vllm-flash-attn": ("flash-attention-vllm", VARIANT),
        "flash-attn": ("flash-attention", VARIANT),
        "sglang": ("sglang", VARIANT),
        "sglang-kernel": ("sglang", VARIANT),
        "libraft-gb10-cu13": ("raft", VARIANT),
        "pylibraft-gb10-cu13": ("raft", VARIANT),
        "raft-dask-gb10-cu13": ("raft", VARIANT),
        "rmm-cu13": ("raft", "shared.cu"),
        "librmm-cu13": ("raft", "shared.cu"),
        "pyzmq": ("pyzmq", "ipc."),
        "faiss": ("faiss", ORIGIN),
        "faiss-gpu-cu132": ("faiss", ORIGIN),
    }

    @staticmethod
    def normalize(name: str) -> str:
        """The PEP 503 form of a distribution name."""
        return sub(r"[-_.]+", "-", name).lower()

    @staticmethod
    def site_packages(venv_dir: str) -> Optional[Path]:
        """The venv's site-packages (lib/python3.*/ on POSIX, Lib/ on Windows)."""
        venv = Path(venv_dir)
        found = sorted(venv.glob("lib/python3.*/site-packages"))
        if not found and (venv / "Lib" / "site-packages").is_dir():
            found = [venv / "Lib" / "site-packages"]
        return found[0] if len(found) == 1 else None

    @staticmethod
    def pins(pin_files: list[str]) -> dict[str, str]:
        """name -> version for each requirement pinned to a zbrad release wheel URL."""
        pinned: dict[str, str] = {}
        for pin_file in pin_files:
            for line in Path(pin_file).read_text(errors="replace").splitlines():
                found = _PIN_RE.match(line)
                if not found or _ZBRAD_URL not in found.group(2):
                    continue
                wheel = unquote(found.group(2).rsplit("/", 1)[-1])
                if wheel.endswith(".whl") and wheel.count("-") >= 4:
                    name = ZbradVenvCheck.normalize(found.group(1))
                    pinned[name] = wheel.split("-")[1]
        return pinned

    @staticmethod
    def check(venv_dir: str, variant: str, pin_files: list[str]) -> tuple[int, Lines]:
        """rc 0 when every zbrad-published package in the venv is zbrad's, else 1."""
        site = ZbradVenvCheck.site_packages(venv_dir)
        if site is None:
            return 1, [(ERR, f"ERROR: no single site-packages under {venv_dir}")]
        pinned = ZbradVenvCheck.pins(pin_files)
        variant_prefix = variant.replace("-", ".") + ".cu"
        lines: Lines = []
        errors = 0
        for dist in sorted(
            distributions(path=[str(site)]),
            key=lambda d: ZbradVenvCheck.normalize(d.metadata["Name"] or ""),
        ):
            name = ZbradVenvCheck.normalize(dist.metadata["Name"] or "")
            if name not in ZbradVenvCheck.PUBLISHED:
                continue
            repo, form = ZbradVenvCheck.PUBLISHED[name]
            problem = ZbradVenvCheck._problem(dist, form, variant_prefix, repo)
            if problem is None and name in pinned and dist.version != pinned[name]:
                problem = f"pinned to zbrad/{repo} {pinned[name]}"
            if problem is None:
                lines.append((OUT, f"  {name}: {dist.version} (zbrad/{repo}, OK)"))
                continue
            errors += 1
            message = (
                f"ERROR: gpu_tuned_check_zbrad_builds: {name} {dist.version} is installed,"
                f" but {problem}. Install the zbrad/{repo} build"
                f" (gh release list -R zbrad/{repo})."
            )
            lines.append((ERR, message))
        return (1 if errors else 0), lines

    @staticmethod
    def _problem(
        dist: Distribution, form: str, variant_prefix: str, repo: str
    ) -> Optional[str]:
        """Why <dist> is not zbrad's build, or None when it is."""
        local = dist.version.split("+", 1)[1] if "+" in dist.version else ""
        if form == ORIGIN:
            origin = dist.read_text("direct_url.json") or ""
            if _ZBRAD_URL in origin:
                return None
            return (
                f"zbrad/{repo} builds carry no version label and pip did not record"
                f" a zbrad/{repo} download for it"
            )
        expected = variant_prefix if form == VARIANT else form
        if local.startswith(expected):
            return None
        return f"zbrad/{repo} builds carry the local version label '+{expected.rstrip(".")}...'"
