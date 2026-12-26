"""scripts/ci_publish_badge.py: the badge of one matrix reaches the branch even when the other matrix has just pushed its own.

The pushes go to a bare repository in a temporary folder.
"""

from __future__ import annotations

import base64
import shutil
import os
import subprocess
import sys

import pytest

from tests.ci_script_support import SCRIPTS, ci_script

pytestmark = pytest.mark.skipif(shutil.which("git") is None, reason="git is not on PATH")


def _git_env():
    """The environment without the GIT_* variables of a hook, which would point git at another repository."""
    return {name: value for name, value in os.environ.items() if not name.startswith("GIT_")}


@pytest.fixture
def script(monkeypatch):
    monkeypatch.delenv("GH_TOKEN", raising=False)
    with ci_script("ci_publish_badge") as module:
        yield module


@pytest.fixture
def remote(tmp_path):
    folder = tmp_path / "remote.git"
    subprocess.run(["git", "init", "--quiet", "--bare", str(folder)], check=True, env=_git_env())  # noqa: S607 - from PATH
    return folder


def _badge(tmp_path, name, text):
    path = tmp_path / name
    path.write_text(text, encoding="utf-8")
    return path


def _branch(remote):
    """The files on the branch with their text, and the messages of its commits, the newest first."""

    def git(*arguments):
        return subprocess.run(["git", *arguments], cwd=remote, check=True, capture_output=True, text=True, encoding="utf-8", env=_git_env()).stdout  # noqa: S607 - from PATH

    files = git("ls-tree", "--name-only", "badges").split()
    return {name: git("show", f"badges:{name}") for name in files}, git("log", "--format=%s", "badges").splitlines()


def test_the_branch_is_made_by_the_first_badge_and_grows_by_the_next(script, remote, tmp_path, capfd):
    first, second = _badge(tmp_path, "pandas.json", "1"), _badge(tmp_path, "polars.json", "2")
    assert script.main(["--file", str(first), "--remote", str(remote), "--message", "pandas badge: success"]) == 0
    assert script.main(["--file", str(second), "--remote", str(remote), "--message", "polars badge: failure"]) == 0
    assert _branch(remote) == ({"pandas.json": "1", "polars.json": "2"}, ["polars badge: failure", "pandas badge: success"])

    assert script.main(["--file", str(second), "--remote", str(remote), "--message", "polars badge: failure"]) == 0
    assert "the badge has not changed" in capfd.readouterr().out
    assert len(_branch(remote)[1]) == 2, "an unchanged badge makes no commit"


def test_a_push_that_comes_second_is_repeated_on_top_of_the_first(script, remote, tmp_path, monkeypatch):
    ours, theirs = _badge(tmp_path, "pandas.json", "ours"), _badge(tmp_path, "polars.json", "theirs")
    env = script._environment("")
    plain_git = script.git
    competitors = [theirs]

    def git(folder, env, *arguments, check=True):
        if arguments[0] == "push" and competitors:
            assert script.publish_once(competitors.pop(), str(remote), "polars badge: success", env)
        return plain_git(folder, env, *arguments, check=check)

    assert script.publish_once(_badge(tmp_path, "readme.txt", "x"), str(remote), "start", env)
    monkeypatch.setattr(script, "git", git)
    pauses = []
    assert script.main(["--file", str(ours), "--remote", str(remote), "--message", "pandas badge: success"], sleep=pauses.append) == 0
    files, messages = _branch(remote)
    assert files == {"pandas.json": "ours", "polars.json": "theirs", "readme.txt": "x"}
    assert messages == ["pandas badge: success", "polars badge: success", "start"]
    assert len(pauses) == 1


def test_a_push_that_is_always_refused_fails_the_step(script, monkeypatch, tmp_path):
    monkeypatch.setattr(script, "publish_once", lambda *arguments: False)
    pauses = []
    assert script.main(["--file", str(tmp_path / "pandas.json"), "--repository", "owner/name", "--message", "m"], sleep=pauses.append) == 1
    assert len(pauses) == script.ATTEMPTS - 1
    assert pauses == sorted(pauses) and pauses[0] > 0


def test_the_token_is_in_the_environment_only(script, monkeypatch, tmp_path):
    """git prints the address of the remote when a push fails, and a command line can be read by every process of the machine."""
    token = "a-token-for-the-test"  # pragma: allowlist secret
    monkeypatch.setenv("GH_TOKEN", token)
    seen = []

    def run(command, cwd, env, check):
        seen.append((command, env))
        return subprocess.CompletedProcess(command, 0)

    monkeypatch.setattr(script.subprocess, "run", run)
    assert script.main(["--file", str(_badge(tmp_path, "pandas.json", "1")), "--repository", "owner/name", "--message", "m"]) == 0
    assert ["https://github.com/owner/name.git" in command for command, _ in seen].count(True) >= 2
    for command, env in seen:
        encoded = base64.b64encode(f"x-access-token:{token}".encode()).decode()
        assert not any(token in word or encoded in word for word in command)
        assert "GH_TOKEN" not in env
        assert env["GIT_CONFIG_VALUE_0"] == f"AUTHORIZATION: basic {encoded}"


@pytest.mark.parametrize("name", ["ci_publish_badge.py", "ci_version_matrix.py"])
def test_the_job_with_the_token_needs_no_installed_package(name):
    """-S leaves site-packages out, as in a job that has installed nothing."""
    run = subprocess.run([sys.executable, "-I", "-S", str(SCRIPTS / name), "--help"], capture_output=True, text=True, check=False)
    assert run.returncode == 0, run.stderr
