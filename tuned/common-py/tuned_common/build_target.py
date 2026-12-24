"""What a build is for: one variant on one CUDA toolkit (gb10 + cu134).

Port of tuned-common.sh: gpu_tuned_valid_variant and the cu<NNN> check its callers share,
as a value type validated once, so release tags and build trees take one argument.
"""

from logging import getLogger
from re import compile as re_compile
from dataclasses import dataclass

logger = getLogger(__name__)

_VARIANT_RE = re_compile(r"^[a-z][a-z0-9]*(?:-[a-z0-9]+)*$")
_CUDA_TAG_RE = re_compile(r"^cu[0-9]+$")


@dataclass(frozen=True)
class BuildTarget:
    """A variant (gb10, rtx50-win) and a CUDA toolkit tag (cu134)."""

    variant: str
    cuda_tag: str

    def __post_init__(self) -> None:
        """Raises ValueError for a malformed variant or cuda tag."""
        if not self.valid_variant(self.variant):
            raise ValueError(
                f"variant {self.variant!r} is malformed (e.g. gb10, rtx50-win)"
            )
        if _CUDA_TAG_RE.match(self.cuda_tag) is None:
            raise ValueError(
                f"cuda tag {self.cuda_tag!r} is not of the form cu<digits> (e.g. cu134)"
            )

    @staticmethod
    def valid_variant(variant: str) -> bool:
        """Lowercase alphanumeric segments joined by single hyphens (gb10, rtx50-win)."""
        return _VARIANT_RE.match(variant) is not None
