"""Put one file on the ``badges`` branch, where shields.io reads the badges of the version matrices.

The pandas and the polars matrix start on the same pushes and both write to that branch, so a push can be refused because the other one was faster.
The file is then put on top of the new state of the branch and pushed again.

Usage: ``GH_TOKEN=... python scripts/ci_publish_badge.py --file pandas.json --repository owner/name --message "pandas badge: success"``.
Only the standard library is imported: this is the step that holds a token which can write to the repository.
"""

from __future__ import annotations

import argparse
import base64
import os
import shutil
import subprocess  # nosec B404 - runs git with arguments that come from the workflow
import sys
import tempfile
import time
from pathlib import Path
from typing import Callable, Dict, List, Optional

BRANCH = "badges"
ATTEMPTS = 5
IDENTITY = ("github-actions[bot]", "41898282+github-actions[bot]@users.noreply.github.com")


def _environment(token: str) -> Dict[str, str]:
    """The environment for git: who commits, and the token as a header, so that it is in no command line and in no address that git prints."""
    name, email = IDENTITY
    env = {**os.environ, "GIT_TERMINAL_PROMPT": "0"}
    env.update({f"GIT_{role}_{key}": value for role in ("AUTHOR", "COMMITTER") for key, value in (("NAME", name), ("EMAIL", email))})
    env.pop("GH_TOKEN", None)
    if token:
        login = base64.b64encode(f"x-access-token:{token}".encode()).decode()
        env.update({"GIT_CONFIG_COUNT": "1", "GIT_CONFIG_KEY_0": "http.https://github.com/.extraheader", "GIT_CONFIG_VALUE_0": f"AUTHORIZATION: basic {login}"})
    return env


def git(folder: Path, env: Dict[str, str], *arguments: str, check: bool = True) -> int:
    """Run git in ``folder`` and return its exit code; with ``check`` an error raises."""
    return subprocess.run(["git", *arguments], cwd=folder, env=env, check=check).returncode  # noqa: S607  # nosec B603 B607 - no shell, git from the runner's PATH


def publish_once(source: Path, remote: str, message: str, env: Dict[str, str]) -> bool:
    """Commit ``source`` on top of the branch as it is now and push it; False when the push was refused."""
    with tempfile.TemporaryDirectory(ignore_cleanup_errors=True) if sys.version_info >= (3, 10) else tempfile.TemporaryDirectory() as raw:
        folder = Path(raw)
        git(folder, env, "init", "--quiet")
        if git(folder, env, "ls-remote", "--exit-code", "--heads", remote, BRANCH, check=False) == 0:
            git(folder, env, "fetch", "--quiet", "--depth=1", remote, BRANCH)
            git(folder, env, "checkout", "--quiet", "-B", BRANCH, "FETCH_HEAD")
        else:
            git(folder, env, "checkout", "--quiet", "--orphan", BRANCH)
        shutil.copyfile(source, folder / source.name)
        git(folder, env, "add", source.name)
        if git(folder, env, "diff", "--cached", "--quiet", check=False) == 0:
            print("the badge has not changed")
            return True
        git(folder, env, "commit", "--quiet", "--message", message)
        return git(folder, env, "push", remote, f"HEAD:{BRANCH}", check=False) == 0


def main(argv: Optional[List[str]] = None, sleep: Callable[[float], None] = time.sleep) -> int:
    """Publish the file named in ``argv`` and return the exit code."""
    parser = argparse.ArgumentParser(description=__doc__.split("\n", 1)[0])
    parser.add_argument("--file", required=True, type=Path)
    parser.add_argument("--message", required=True)
    target = parser.add_mutually_exclusive_group(required=True)
    target.add_argument("--repository", help="owner/name on GitHub")
    target.add_argument("--remote", help="the address or folder of any other repository")
    args = parser.parse_args(argv)
    remote = args.remote or f"https://github.com/{args.repository}.git"
    env = _environment(os.environ.get("GH_TOKEN", ""))
    for attempt in range(1, ATTEMPTS + 1):
        if publish_once(args.file, remote, args.message, env):
            return 0
        print(f"the push was refused (attempt {attempt} of {ATTEMPTS})", flush=True)
        if attempt < ATTEMPTS:
            sleep(3.0 * attempt)
    return 1


if __name__ == "__main__":
    sys.exit(main())
