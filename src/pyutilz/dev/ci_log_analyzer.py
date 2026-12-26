"""Aggregate FAILED/ERROR lines and pytest warning summaries across every job of a GitHub Actions
run, so a 66-shard matrix can be triaged from one consolidated report instead of opening each job's
log by hand.

Shells out to the ``gh`` CLI (reuses the caller's existing auth) rather than talking to the GitHub
API directly, so no token handling lives here.

CLI usage::

    python -m pyutilz.dev.ci_log_analyzer OWNER/REPO RUN_ID [--conclusion failure] [--top 30]

Library usage::

    from pyutilz.dev.ci_log_analyzer import analyze_run
    report = analyze_run("fingoldo/mlframe", "32500615829")
    print(report.render())
"""

from __future__ import annotations

import argparse
from pyutilz.core import jsonlib
from pyutilz.core._programs import find_program, run_program
import re
import subprocess  # nosec B404 - only its exceptions are used here; run_program starts `gh`, without a shell
from dataclasses import dataclass, field
from typing import Any, Sequence

# Seconds that `gh` may take for one answer. The log of a big job has tens of megabytes.
_GH_TIMEOUT_S = 600.0

# Colours and the other sequences for terminals; with FORCE_COLOR, which many workflows set, pytest writes them around the word FAILED.
_TERMINAL_RE = re.compile(r"\x1b\[[0-?]*[ -/]*[@-~]")
# Strips the leading GH Actions log timestamp ("2026-08-21T20:27:50.7200744Z ") so lines compare cleanly.
_TS_RE = re.compile(r"^\d{4}-\d{2}-\d{2}T[\d:.]+Z\s?")
# Warning lines from pytest's "warnings summary" section look like:
#   "  /path/to/file.py:123: SomeWarning: the message text"
# Collapse the path/line-number to a category key so the same warning from different call sites
# (or across shards hitting different test files) groups together; keep one example path per group.
_WARNING_RE = re.compile(r"^\s*(?P<path>\S+\.py):(?P<line>\d+):\s*(?P<category>\w+Warning):\s*(?P<message>.*)$")
# "FAILED path/test_x.py::test_a[some value] - the reason". The value in brackets can be any text, also one with spaces and with " - ".
_FAILED_RE = re.compile(r"^(?P<kind>FAILED|ERROR)\s+(?P<nodeid>[^\s\[]+(?:\[.*?\])?)(?:\s+-\s+(?P<reason>.*))?\s*$")


def _parse_failure(line: str) -> re.Match[str] | None:
    """The match of a line that reports a failing test or a file that could not be collected, None for any other line that begins with the word ERROR."""
    found = _FAILED_RE.match(line)
    return found if found and ("::" in found.group("nodeid") or found.group("nodeid").endswith(".py")) else None


@dataclass
class WarningGroup:
    """One pytest-warning category, collapsed across every job and call site that emitted it."""

    category: str
    message_prefix: str
    count: int = 0
    example_path: str = ""
    jobs: set[str] = field(default_factory=set)


@dataclass
class FailureEntry:
    """One failing test node id, with every job that reported it."""

    kind: str  # "FAILED" or "ERROR"
    nodeid: str
    reason: str
    jobs: set[str] = field(default_factory=set)


@dataclass
class CIReport:
    """Deduplicated failures + warning groups aggregated across all jobs of one run."""

    run_id: str
    repo: str
    failures: dict[str, FailureEntry] = field(default_factory=dict)  # nodeid -> FailureEntry
    warnings: dict[tuple[str, str], WarningGroup] = field(default_factory=dict)  # (category, message_prefix) -> WarningGroup
    job_names: dict[str, str] = field(default_factory=dict)  # job_id -> name
    fetch_errors: list[str] = field(default_factory=list)  # "<job name> (job id <id>): <reason>" for each job whose log couldn't be fetched

    def render(self, top: int = 30) -> str:
        """Human-readable summary: failures first (deduped, with every job they hit), then the
        top-N warning categories by total occurrence count across all jobs."""
        lines = [f"CI report for {self.repo} run {self.run_id}", ""]

        if self.fetch_errors:
            lines.append(f"WARNING: could not fetch logs for {len(self.fetch_errors)} job(s): {self.fetch_errors}")
            lines.append("")

        lines.append(f"=== Failures ({len(self.failures)} distinct) ===")
        if not self.failures:
            lines.append("(none)")
        for entry in sorted(self.failures.values(), key=lambda e: (-len(e.jobs), e.nodeid)):
            job_list = ", ".join(sorted(self.job_names.get(j, j) for j in entry.jobs))
            lines.append(f"[{entry.kind}] {entry.nodeid}  ({len(entry.jobs)} job(s): {job_list})")
            if entry.reason:
                lines.append(f"    {entry.reason[:300]}")
        lines.append("")

        lines.append(f"=== Top {top} warning categories by total occurrences ===")
        ranked = sorted(self.warnings.values(), key=lambda w: -w.count)
        if not ranked:
            lines.append("(none)")
        for w in ranked[:top]:
            job_list = ", ".join(sorted(self.job_names.get(j, j) for j in w.jobs))
            lines.append(f"[{w.category}] x{w.count} across {len(w.jobs)} job(s) ({job_list})")
            lines.append(f"    e.g. {w.example_path}: {w.message_prefix[:200]}")
        return "\n".join(lines)


def _gh(args: Sequence[str]) -> str:
    """What the `gh` CLI prints for ``args``.

    Args:
        args: The arguments of ``gh``.

    Returns:
        Its standard output.

    Raises:
        FileNotFoundError: `gh` is not installed.
        subprocess.CalledProcessError: It reported a failure; what it said is in ``stderr``.
        subprocess.TimeoutExpired: It gave no answer within ``_GH_TIMEOUT_S`` seconds.
    """
    gh = find_program("gh")
    if gh is None:
        raise FileNotFoundError("the GitHub CLI `gh` is not on PATH")
    run = run_program([gh, *args], timeout=_GH_TIMEOUT_S)
    run.check_returncode()
    # The logs are UTF-8 on every platform. The code page of the console (cp1251 on a Russian Windows) would garble them, or lose a log to one byte without a
    # meaning in it.
    return run.stdout.decode("utf-8", errors="replace").replace("\r\n", "\n")


def _gh_json(args: list[str]) -> Any:
    """Run a `gh` CLI command expecting JSON output; raises on non-zero exit.

    Returns ``Any`` deliberately: the shape is whatever the requested ``--json`` fields
    produce, so each caller annotates the concrete shape it asked for at its own use site.
    """
    return jsonlib.loads(_gh(args))


def _list_job_ids(repo: str, run_id: str, conclusion: str | None) -> dict[str, str]:
    """Returns {job_id: job_name} for every job in the run, optionally filtered by conclusion
    (e.g. "failure" to skip the (usually much larger) set of passing jobs' logs)."""
    jobs: list[dict[str, Any]] = _gh_json(["run", "view", run_id, "--repo", repo, "--json", "jobs", "--jq", ".jobs"])
    out: dict[str, str] = {}
    for j in jobs:
        if conclusion is not None and j.get("conclusion") != conclusion:
            continue
        out[str(j["databaseId"])] = j["name"]
    return out


def _fetch_job_log(repo: str, job_id: str) -> str:
    """Raw log text for one job. Raises ``CalledProcessError`` when the log is unavailable --
    notably while the run is still in progress, and after GitHub's retention window expires."""
    return _gh(["api", f"repos/{repo}/actions/jobs/{job_id}/logs"])


def _why(error: Exception) -> str:
    """Why a `gh` call failed, in one line: what `gh` said itself (404 when the log has expired), or that it did not answer. Empty when nothing was said."""
    if isinstance(error, subprocess.CalledProcessError):
        return " ".join((error.stderr or b"").decode("utf-8", errors="replace").split())
    if isinstance(error, subprocess.TimeoutExpired):
        return f"no answer within {error.timeout:.0f} s"
    return str(error)


def _message_prefix(message: str, words: int = 12) -> str:
    """First N words of a warning message, used as a grouping key so near-identical messages
    (e.g. the same warning with a different numeric value interpolated) still collapse together."""
    return " ".join(message.split()[:words])


def analyze_log_text(text: str, job_id: str, job_name: str, report: CIReport) -> None:
    """Scan one job's raw log text, updating `report` in place."""
    # Only at the line ends of the log: splitlines() also cuts at characters such as U+2028, which can stand inside a message.
    for raw_line in text.split("\n"):
        line = _TS_RE.sub("", _TERMINAL_RE.sub("", raw_line.rstrip("\r")))

        m = _parse_failure(line)
        if m:
            nodeid = m.group("nodeid")
            entry = report.failures.setdefault(nodeid, FailureEntry(kind=m.group("kind"), nodeid=nodeid, reason=m.group("reason") or ""))
            entry.jobs.add(job_id)
            if not entry.reason and m.group("reason"):
                entry.reason = m.group("reason")
            continue

        m = _WARNING_RE.match(line)
        if m:
            prefix = _message_prefix(m.group("message"))
            key = (m.group("category"), prefix)
            group = report.warnings.setdefault(key, WarningGroup(category=m.group("category"), message_prefix=prefix))
            group.count += 1
            group.jobs.add(job_id)
            if not group.example_path:
                group.example_path = f"{m.group('path')}:{m.group('line')}"

    report.job_names[job_id] = job_name


def analyze_run(repo: str, run_id: str, conclusion: str | None = "failure") -> CIReport:
    """Fetch and analyze every job's log for one GitHub Actions run.

    Args:
        repo: "owner/repo".
        run_id: the GH Actions run ID (as shown in `gh run list` / the Actions URL).
        conclusion: only fetch logs for jobs with this conclusion (default "failure", the common
            case: passing jobs rarely need triage and their logs are the bulk of the volume).
            Pass None to fetch every job regardless of conclusion.

    Returns:
        The CIReport holding the warnings found in each fetched job log, plus any fetch errors.

    Raises:
        FileNotFoundError: The `gh` CLI is not installed.
        subprocess.CalledProcessError: `gh` cannot list the jobs of the run, for example because there is no such run or nobody is logged in.
    """
    report = CIReport(run_id=run_id, repo=repo)
    job_ids = _list_job_ids(repo, run_id, conclusion)
    for job_id, job_name in job_ids.items():
        try:
            text = _fetch_job_log(repo, job_id)
        except (subprocess.CalledProcessError, subprocess.TimeoutExpired) as e:
            # Name first: the raw numeric id is the least useful identifier for exactly the leg
            # that failed ("tests (windows-latest, 3.8)" is what the reader needs).
            report.fetch_errors.append(": ".join(part for part in (f"{job_name} (job id {job_id})", _why(e)) if part))
            continue
        analyze_log_text(text, job_id, job_name, report)
    return report


def main() -> None:
    """CLI entry point: fetch one run's job logs and print the consolidated report."""
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("repo", help="owner/repo, e.g. fingoldo/mlframe")
    parser.add_argument("run_id", help="GitHub Actions run ID")
    parser.add_argument("--conclusion", default="failure", help="Only analyze jobs with this conclusion (default: failure). Use 'all' for every job.")
    parser.add_argument("--top", type=int, default=30, help="Number of top warning categories to print (default: 30)")
    args = parser.parse_args()

    conclusion = None if args.conclusion == "all" else args.conclusion
    try:
        report = analyze_run(args.repo, args.run_id, conclusion=conclusion)
    except (OSError, subprocess.SubprocessError) as e:
        parser.exit(1, f"{parser.prog}: {_why(e) or e}\n")
    print(report.render(top=args.top))  # noqa: T201 -- this IS the CLI's output; a logger would send the report to stderr/nowhere


if __name__ == "__main__":
    main()
