"""Reading and writing simple INI-style config files, with optional base64 obfuscation and Python-literal value coercion."""

# ----------------------------------------------------------------------------------------------------------------------------
# LOGGING
# ----------------------------------------------------------------------------------------------------------------------------

from ._logproxy import logger

import contextlib
import io
import os
from typing import Any, List, Optional, Set

from pyutilz.core.atomic_write import replace_content
from pyutilz.core.pythonlib import is_float

# X-13: the mode is base64 encoding, not encryption. "xor" is the old name, still accepted with a warning.
_BASE64_MODES = ("base64", "xor")


def _normalise_encryption(encryption: Optional[str]) -> Optional[str]:
    """Return the mode, logging once per call when the deprecated ``"xor"`` name is used."""
    if encryption == "xor":
        logger.warning('encryption="xor" is a misnomer for base64 encoding (not encryption); use encryption="base64"')
    return encryption


def _new_parser() -> Any:
    """A parser that takes names and values as they stand: a name keeps its case, and ``%`` is a character like any other."""
    import configparser

    config: Any = configparser.ConfigParser(interpolation=None)
    config.optionxform = str
    return config


def _split_names(variables: str) -> List[str]:
    """The names in a text with commas between them."""
    return [name.strip() for name in variables.split(",") if name.strip()]


def _sections_to_read(config: Any, section: Optional[str]) -> List[str]:
    """The section that was asked for, or all of them for None."""
    if section is None:
        return list(config.sections())
    if isinstance(section, str):
        return [section]
    raise TypeError(f"section must be str or None, got {type(section).__name__}")


def _find_option(config: Any, section_name: str, name: str) -> Optional[str]:
    """How the section spells ``name``, or None when it has no such entry. Case does not matter, as in every INI file."""
    options, defaults = config[section_name], config.defaults()
    if name in options and name not in defaults:
        return name
    # An entry of the section itself goes before one that it has from [DEFAULT], and after that the same spelling before another one.
    same = sorted((option for option in options if option.lower() == name.lower()), key=lambda option: (option in defaults, option != name))
    return same[0] if same else None


def read_config_file(file: str, object: dict, section: Optional[str] = None, variables: Any = None, encryption: Optional[str] = "base64") -> Optional[bool]:  # noqa: A002 -- public API (pyutilz.__init__ alias), signature tracked by tests/test_meta/test_api_stability.py
    """Read values from an INI-style config file into ``object`` (mutated in place).

    For each requested variable, attempts base64 decoding (if ``encryption="base64"`` and the
    value isn't numeric) followed by ``ast.literal_eval`` to coerce it back to its native
    Python type, falling back to the raw string on either failure. If ``section`` is None,
    every section in the file is read, and keys are prefixed with their lowercased section name
    (``"<section>_<var>"``) to avoid a same-named variable in two different sections silently
    overwriting each other.

    ``variables`` is a list of names or one text with commas between them; without it everything is read, under the names that are in the file. The case of
    a name does not matter when it is looked up, and the value is stored under the name that was asked for. A variable that is not there is stored as None,
    and a warning names it.

    Returns True on success, None if there was nothing to read (no such file, no such section) or an exception occurred. The log says which.
    """
    encryption = _normalise_encryption(encryption)

    try:
        if isinstance(variables, str):
            variables = _split_names(variables)
        elif variables is not None:
            variables = list(variables)

        config = _new_parser()
        readable = config.read(file, encoding="utf-8-sig")  # -sig: PowerShell 5.1 and Notepad start a UTF-8 file with a byte order mark

        sections = _sections_to_read(config, section)
        # Reading ALL sections: prefix keys by section name so a same-named variable in two
        # different sections (a common [dev]/[prod]-style INI pattern) doesn't silently
        # overwrite each other via last-write-wins in `object`.
        prepend_section_names = section is None
        if not readable or not all(name in config for name in sections):
            logger.warning("Nothing was read from the config file %s: %s", file, f"it has no section [{section}]" if readable else "it does not exist or cannot be opened")
            if section is not None:
                object.update(dict.fromkeys(variables or ()))
            return None
        found: Set[str] = set()
        for next_section in sections:
            cur_variables = list(config[next_section]) if variables is None else variables
            found |= _read_section_values(config, next_section, cur_variables, prepend_section_names, object, encryption)
        missing = [name for name in variables or () if name not in found]
        if missing:
            logger.warning("The config file %s has no %s%s", file, ", ".join(missing), "" if section is None else f" in section [{section}]")
    except Exception as e:
        logger.exception(e)
        return None
    else:
        return True


def _read_section_values(config: Any, section_name: str, variables: Any, prepend_section_name: bool, object: dict, encryption: Optional[str]) -> Set[str]:  # noqa: A002 -- same parameter name as read_config_file
    """Store every ``variables`` entry of one section into ``object``, decoded and literal-coerced, or None when the section has none; returns those it has."""
    found = set()
    for var in variables:
        # Same key shape in both cases: the failure branch used to write the
        # BARE `var`, so a missing variable landed under an unprefixed key and two sections
        # missing the same variable collided on it.
        target_key = section_name.lower() + "_" + var if prepend_section_name else var
        option = _find_option(config, section_name, var)
        if option is None:
            object[target_key] = None
        else:
            object[target_key] = _literal_or_raw(_maybe_b64_decode(config[section_name][option], var, encryption), var)
            found.add(var)
    return found


def _maybe_b64_decode(val: Any, var: str, encryption: Optional[str]) -> Any:
    """base64-decode a non-numeric string value when ``encryption in _BASE64_MODES``; otherwise return it unchanged."""
    from base64 import b64decode

    if isinstance(val, str) and not is_float(val) and encryption in _BASE64_MODES:
        try:
            return b64decode(val).decode("utf-8")
        except Exception as e:  # nosec B110 - best-effort decode of a config value that may or may not be base64/xor-encoded; falling through to the raw string is the intended behavior, not an error to hide
            logger.debug("Value for %s is not base64-encoded, using raw string: %s", var, e)
    return val


def _literal_or_raw(val: Any, var: str) -> Any:
    """``ast.literal_eval(val)`` when it is a Python literal, else ``val`` unchanged."""
    import ast

    try:
        return ast.literal_eval(val)
    except Exception as e:  # nosec B110 - best-effort literal-type coercion (int/float/bool/etc.) of a config string; falling back to the plain string is the intended behavior when it isn't a Python literal
        logger.debug("Value for %s is not a Python literal, keeping as string: %s", var, e)
        return val


def _normalize_variables(variables: Any, values: dict) -> list:
    """The variable names to write: a comma string split, or every key of *values* when none are given."""
    if isinstance(variables, str):
        variables = _split_names(variables)
    elif variables is None or variables == []:
        variables = list(values.keys())
    if not isinstance(variables, list):  # locally-derived variable, already normalized above; not a security/permission gate
        raise AssertionError(f"expected list of variables, got {type(variables).__name__}")
    return variables


def _fill_config_section(config: Any, section: str, values: dict, variables: list, encryption: Optional[str]) -> None:
    """Write each named variable of *values* into ``config[section]``, base64-encoding it under ``encryption="base64"``."""
    from base64 import b64encode

    for var in variables:
        if var in values:
            # No "%%" escaping: read_config_file builds its parser with interpolation=None and
            # therefore never un-escapes, so escaping here doubled every "%" on each write/read
            # cycle ("50% off" -> "50%% off" -> "50%%%% off"). The writer's parser below also
            # disables interpolation, keeping the round trip symmetric.
            val = str(values[var])

            if encryption in _BASE64_MODES:
                val = b64encode(val.encode("utf-8")).decode("utf-8")

            # One entry per name, whatever its case: next to an older spelling of it, the old value could be found later.
            for older in [option for option in config[section] if option.lower() == var.lower() and option != var]:
                config.remove_option(section, older)
            config[section][var] = val
        else:
            logger.warning("No variable %s" % var)  # audit-exempt: unthrottled_hot_loop_log -- one per missing variable in one config file, bounded by the file size


def write_config_file(
    file: str, object: dict, section: Optional[str] = "MAIN", variables: Any = None, encryption: Optional[str] = "base64", mode: str = "append"  # noqa: A002 -- public API (pyutilz.__init__ alias), signature tracked by tests/test_meta/test_api_stability.py
) -> Optional[bool]:
    """Write values from ``object`` into an INI-style config file under ``section``.

    Values are stringified (verbatim -- interpolation is disabled on both the writer and the
    reader, so ``%`` is NOT escaped and survives a write/read round trip unchanged) and, when
    ``encryption="base64"``, base64-encoded before being written. Names keep their case. When ``mode="append"`` and
    the file already exists, its existing contents are read first and merged with the new
    section/variables before the file is overwritten. Returns True on success, None on failure, which leaves the file as it was.

    WARNING (X-13): ``encryption="base64"`` (the default) is base64 ENCODING, not encryption. Anyone who can read
    the file recovers every value, including passwords. Do not store secrets here unless the file itself is
    protected by filesystem permissions. Changing the default is a behaviour change pending owner sign-off.
    """
    encryption = _normalise_encryption(encryption)

    try:
        if section is None:
            section = "MAIN"

        variables = _normalize_variables(variables, object)

        config = _new_parser()

        if mode == "append":
            # Same fix as read_config_file's config.read() above -- this file was written
            # with encoding="utf-8" (see the end of this function), so
            # reading it back without pinning the encoding falls back to the platform locale
            # encoding on non-UTF-8-locale hosts, corrupting non-ASCII values on every
            # "append" round-trip.
            # Not config.read(), which passes over a file that it cannot open: the other sections would be gone after the write.
            with contextlib.suppress(FileNotFoundError), open(file, encoding="utf-8-sig") as existing:
                config.read_file(existing)

        if section not in config:
            config[section] = {}

        _fill_config_section(config, section, object, variables, encryption)

        # The whole text first: with the file open for writing, a value that cannot be encoded left a file without the sections after it.
        text = io.StringIO()
        config.write(text)
        replace_content(file, text.getvalue().replace("\n", os.linesep).encode("utf-8"))

    except Exception as e:
        logger.error("The config file %s was not written: %s", file, e)
        return None
    else:
        return True
