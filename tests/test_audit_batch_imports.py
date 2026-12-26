"""Legacy aliases, imports that wait, and JSON that is the same whichever backend is installed."""

import ast
import os
import subprocess
import sys

import pytest

import pyutilz

from pyutilz.core import jsonlib
from pyutilz.performance.kernel_tuning.code_versioning import compute_code_version


def _run(code) -> str:
    """What a new interpreter wrote to stderr when ``code`` failed in it, empty when it passed."""
    source = os.path.dirname(os.path.dirname(pyutilz.__file__))  # the tree under test, not an installed copy
    done = subprocess.run([sys.executable, "-c", code], capture_output=True, text=True, check=False, timeout=200, env={**os.environ, "PYTHONPATH": source})
    return "" if done.returncode == 0 else done.stderr or f"exit code {done.returncode}"


def test_a_submodule_imported_through_an_alias_is_the_real_module():
    assert not _run(
        "import pyutilz\n"
        "import pyutilz.strings.jsonutils as early\n"
        "import pyutilz.text.strings.jsonutils as real\n"
        "assert early is real and real.__spec__.name == 'pyutilz.text.strings.jsonutils'\n"
    )


def test_a_star_import_from_an_alias_binds_names():
    assert not _run("from pyutilz.strings import *\nimport pyutilz.text.strings as real\nassert [n for n in dir(real) if not n.startswith('_') and n in globals()]\n")


def test_text_helpers_import_neither_joblib_nor_portalocker():
    assert not _run("import sys\nimport pyutilz.text.strings\nassert 'joblib' not in sys.modules and 'portalocker' not in sys.modules\n")


@pytest.mark.parametrize("text", ["18446744073709551617", '{"wei": 123456789012345678901234567890}', b"[-99999999999999999999]"])
def test_big_integers_stay_integers(text):
    loaded = jsonlib.loads(text)
    value = loaded if isinstance(loaded, int) else next(iter(loaded.values())) if isinstance(loaded, dict) else loaded[0]
    assert isinstance(value, int) and str(abs(value)) in str(text)


def test_number_keys_are_sorted_by_their_text_in_the_stdlib_form_too():
    assert jsonlib._stdlib_dumps({10: 1, 9: 2}, None, True, False) == '{"10":1,"9":2}'


@pytest.mark.parametrize("unparse", [True, False], ids=["unparse", "without unparse, as in Python 3.8"])
def test_only_jit_arguments_of_decorators_count(tmp_path, monkeypatch, unparse):
    if not unparse:
        monkeypatch.delattr(ast, "unparse", raising=False)

    def version(decorator):
        name = f"mod_{abs(hash((decorator, unparse)))}"
        (tmp_path / f"{name}.py").write_text(f"def label(**kw):\n    return lambda f: f\nnjit = label\n\n@{decorator}\ndef kernel(x):\n    return x\n")
        monkeypatch.syspath_prepend(str(tmp_path))
        return compute_code_version(__import__(name).kernel)

    assert version("label(name='a')") == version("label(name='b')")
    assert version("njit(fastmath=True)") != version("njit(fastmath=False)")


def test_the_host_salt_does_not_depend_on_the_import_order():
    assert not _run(
        "from pyutilz.performance.kernel_tuning import host_routing as hr\n"
        "before = hr.signature_salt()\n"
        "import scipy.linalg\n"
        "assert hr.signature_salt() == before\n"
    )
