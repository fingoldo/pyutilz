"""Download the language data that the tests need and check that it loads: nltk's ``punkt_tab`` and spaCy's ``en_core_web_sm``.

pip installs the two libraries without their data. Tests that need the model are skipped when it is absent, so a failed download used to end in a
green run that had not tested them. The servers refuse a request now and then, so a download is repeated before the step fails.

Usage, from anywhere: ``python scripts/ci_language_data.py``. The exit code is 0 when everything that this interpreter can use is there.
"""

from __future__ import annotations

import importlib.util
import subprocess  # nosec B404 - runs this interpreter with fixed arguments
import sys
import time
from typing import Callable

ATTEMPTS = 4
PAUSE_SECONDS = 15.0
MODEL = "en_core_web_sm"


def repeated(action: Callable[[], bool], what: str, sleep: Callable[[float], None] = time.sleep) -> bool:
    """Run ``action`` until it returns True, at most ``ATTEMPTS`` times and with a longer pause after each failure."""
    for attempt in range(1, ATTEMPTS + 1):
        if action():
            return True
        print(f"{what}: attempt {attempt} of {ATTEMPTS} failed", flush=True)
        if attempt < ATTEMPTS:
            sleep(PAUSE_SECONDS * attempt)
    return False


def _python(*arguments: str) -> bool:
    """Whether this interpreter, started with ``arguments``, ends without an error."""
    return subprocess.run([sys.executable, *arguments], check=False).returncode == 0  # nosec B603 - fixed argv, no shell


def fetch_punkt() -> bool:
    """Download punkt_tab and split a text with it: ``nltk.download`` tells of a failure only by its return value."""
    return _python("-c", "import nltk; nltk.download('punkt_tab'); assert nltk.sent_tokenize('One. Two.') == ['One.', 'Two.']")


def fetch_model() -> bool:
    """Download the spaCy model and load it."""
    return _python("-m", "spacy", "download", MODEL) and _python("-c", f"import spacy; spacy.load({MODEL!r})")


def main() -> int:
    """Fetch both and return the exit code."""
    failed = []
    if not repeated(fetch_punkt, "nltk punkt_tab"):
        failed.append("nltk punkt_tab")
    if importlib.util.find_spec("spacy") is None:
        print(f"{MODEL} is left out: spaCy is not installed (the nlp extra has it from Python 3.10 on)")
    elif not repeated(fetch_model, MODEL):
        failed.append(MODEL)
    if failed:
        print(f"::error::The tests need data that could not be downloaded or loaded: {', '.join(failed)}")
    return 1 if failed else 0


if __name__ == "__main__":
    sys.exit(main())
