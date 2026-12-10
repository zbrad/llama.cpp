"""Git queries for one repository, shared by the tuned_common modules and tools.

Every git call in the package goes through GitRepo, so the tools ported from bash
(vendor, tuned_compliance, and upstream-sync when it is ported) reuse one runner instead of each
growing its own subprocess wrapper.
"""

import logging
import os
from collections.abc import Mapping
from pathlib import Path
from subprocess import CompletedProcess, run
from typing import Optional, TypeAlias, TypeVar

from tuned_common.commit_info import CommitInfo
from tuned_common.git_fields import GitFields

logger = logging.getLogger(__name__)

# A keyword option's value: True -> --name, False -> left out, else --name=<value>.
GitOption: TypeAlias = str | int | bool

T = TypeVar("T")


class GitRepo:
    """A git working tree (or worktree) addressed by path; every call is git -C <path>."""

    def __init__(self, path: Path) -> None:
        """Remember the repository path; nothing is run until a query is made."""
        self.path = Path(path)

    @staticmethod
    def options_to_args(options: Mapping[str, GitOption]) -> list[str]:
        """Long options from keyword arguments, in the order given.

        format="%cd" -> --format=%cd, list=True -> --list, a False value is left out,
        and underscores become hyphens (max_count=1 -> --max-count=1).
        """
        args = []
        for name, value in options.items():
            flag = "--" + name.replace("_", "-")
            if value is True:
                args.append(flag)
            elif value is not False:
                args.append(f"{flag}={value}")
        return args

    def output(
        self,
        command: str,
        *args: str,
        env: Optional[Mapping[str, str]] = None,
        **options: GitOption,
    ) -> Optional[str]:
        """Run git <command> <options> <args>; its stripped stdout, or None on failure.

        Args:
            command: the git subcommand (log, tag, ls-remote, ...).
            *args: positional arguments after the options (revisions, remotes, paths).
            env: extra environment variables for this call only.
            **options: long options, as options_to_args spells them.
        """
        argv = [command, *self.options_to_args(options), *args]
        full_env = dict(os.environ, **env) if env else None
        result = run(
            ["git", "-C", str(self.path), *argv],
            capture_output=True,
            text=True,
            env=full_env,
            check=False,
        )
        if result.returncode != 0:
            logger.debug(
                "git %s failed (%d): %s",
                " ".join(argv),
                result.returncode,
                result.stderr,
            )
            return None
        return result.stdout.strip()

    def raw(self, *args: str) -> CompletedProcess[bytes]:
        """Run git <args> and return the finished process, stdout and stderr as bytes.

        For callers that need git's exit code (git merge-file counts conflicts in it)
        or byte-exact output (file content, which text mode would re-encode).
        """
        return run(
            ["git", "-C", str(self.path), *args], capture_output=True, check=False
        )

    def log_record(
        self,
        rev: str,
        record_type: type[T],
        env: Optional[Mapping[str, str]] = None,
        **options: GitOption,
    ) -> Optional[T]:
        """One commit read into <record_type>, a dataclass of GitFields.field()s.

        Args:
            rev: the commit to read (HEAD, a sha, a tag).
            record_type: names the fields wanted, e.g. CommitInfo.
            env: extra environment variables for this call only.
            **options: further git log options (date="short", ...).

        Returns:
            The record, or None when git fails (an unknown rev, not a repository).
        """
        text = self.output(
            "log",
            rev,
            env=env,
            max_count=1,
            format=GitFields.format_of(record_type),
            **options,
        )
        return None if text is None else GitFields.parse(record_type, text)

    def head_date(self) -> Optional[str]:
        """The UTC committer date of HEAD as YYYYMMDD (not the wall clock), or None."""
        commit = self.log_record(
            "HEAD", CommitInfo, env={"TZ": "UTC"}, date="format-local:%Y%m%d"
        )
        return None if commit is None else commit.committer_date

    def tag_names(self, remote: str = "origin") -> Optional[set[str]]:
        """Every tag name in <remote> and locally, or None when the remote cannot be read.

        Peeled entries (<tag>^{}) are folded into their tag. None rather than local tags
        only, so a caller never mistakes an unreachable remote for one without tags.
        """
        remote_out = self.output("ls-remote", remote, tags=True)
        if remote_out is None:
            return None
        local_out = self.output("tag", list=True)
        if local_out is None:
            return None
        names = {
            fields[1].removeprefix("refs/tags/").removesuffix("^{}")
            for fields in (line.split() for line in remote_out.splitlines())
            if len(fields) == 2
        }
        names.update(local_out.split())
        return names
