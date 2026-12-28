"""Releases bimpolars: checks, bumps the version, commits, tags and pushes.

``uv run task release 0.2.0`` (or ``patch``, ``minor``, ``major``) runs this from an
up-to-date ``main``. The pushed tag ``py-0.2.0`` starts ``.github/workflows/release-python.yml``,
which builds the wheel and sdist and publishes them to PyPI. A script rather than a task chain:
taskipy runs a task in cmd.exe on Windows, which takes one command per task.
"""

import subprocess
import sys

BUMPS = {"major", "minor", "patch"}


def run(*cmd: str) -> None:
    """Runs a command and stops the release if it fails.

    Args:
        *cmd: The command and its arguments.
    """
    print(f"$ {' '.join(cmd)}", flush=True)
    if subprocess.run(cmd).returncode != 0:
        sys.exit(f"release stopped: {' '.join(cmd)} failed")


def output(*cmd: str) -> str:
    """Runs a command and returns what it printed, without the trailing newline.

    Args:
        *cmd: The command and its arguments.

    Returns:
        The command's standard output, stripped.
    """
    result = subprocess.run(cmd, capture_output=True, text=True)
    if result.returncode != 0:
        sys.exit(f"release stopped: {' '.join(cmd)} failed\n{result.stderr}")
    return result.stdout.strip()


def main() -> None:
    """Checks the tree and the code, then bumps, commits, tags and pushes the release."""
    if len(sys.argv) != 2:
        sys.exit("usage: uv run task release <version | major | minor | patch>")
    target = ["--bump", sys.argv[1]] if sys.argv[1] in BUMPS else [sys.argv[1]]

    # the tag goes on main as GitHub has it, so CI builds the commit the checks ran on
    if output("git", "branch", "--show-current") != "main":
        sys.exit("release stopped: check out main first")
    if output("git", "status", "--porcelain", "--untracked-files=no"):
        sys.exit("release stopped: commit or stash your changes first")
    run("git", "fetch", "origin", "main", "--tags")
    if output("git", "rev-parse", "HEAD") != output("git", "rev-parse", "origin/main"):
        sys.exit("release stopped: main differs from origin/main, pull or push first")

    current = output("uv", "version", "--short")
    version = output("uv", "version", *target, "--short", "--dry-run")
    # polars' tag scheme: py-<version>, which leaves rs-<version> to a Rust crate
    tag = f"py-{version}"
    if output("git", "tag", "--list", tag):
        sys.exit(f"release stopped: the tag {tag} exists already")

    run("uv", "run", "task", "lint")
    run("uv", "run", "task", "format", "--check")
    run("uv", "run", "task", "typecheck")
    run("uv", "run", "task", "test")

    # the same version tags the current commit: the first release, 0.1.0, needs no bump
    if version != current:
        run("uv", "version", *target, "--no-sync")
        run("git", "commit", "-m", f"Release {tag}", "pyproject.toml", "uv.lock")
    run("git", "tag", "-a", tag, "-m", f"Release {tag}")
    # both or neither, so a pushed tag never lacks its commit
    run("git", "push", "--atomic", "origin", "main", tag)
    print(
        f"Pushed {tag}: https://github.com/bedrock-engineer/bimpolars/actions/workflows/release-python.yml"
    )


if __name__ == "__main__":
    main()
