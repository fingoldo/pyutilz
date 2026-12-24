"""Basic string manipulation helpers: substring extraction, hashing, padding, slugifying, case conversion."""

# ----------------------------------------------------------------------------------------------------------------------------
# LOGGING
# ----------------------------------------------------------------------------------------------------------------------------

from ._logproxy import logger

from typing import Any, Optional, Sequence
import unicodedata
import re
# pandas is imported INSIDE the one function that needs it. `pyutilz/system/__init__.py` eagerly imports
# its lightweight psutil helpers, and that chain reaches this module through `system/probing.py`, so a
# module-level pandas here made EVERY `pyutilz.system.*` import depend on pandas - and therefore on
# dateutil, which no optional-dep group declares.

def find_between(s: str, start: str, end: str, idx1: Optional[int] = 0, idx2: Optional[int] = None) -> Optional[str]:
    """Finds a substring located in a text between the start and end strings, optionally from indices idx1 till idx2."""

    if not s:
        return None

    # `is None`, not truthiness: an explicit idx2=0 requests an empty window, which used to be
    # conflated with "unset" and searched the whole string instead.
    if idx2 is None:
        idx2 = len(s)
    if len(start) == 0:
        # Honour idx1 here too: returning content from before the caller's requested start was
        # exactly what the window argument was meant to exclude.
        # A negative idx1 gets Python slice semantics (resolved against len(s)) instead of
        # falling through to the `p1 >= 0` test below and silently returning None.
        # `is None`, not `or 0`: the two agree for every value idx1 can take, but the `or` form
        # reads as "0 means unset" next to the idx2 branch above, where treating 0 as unset was a
        # real bug that searched the whole string instead of an empty window.
        p1 = idx1 if idx1 is not None else 0
        if p1 < 0:
            p1 = max(0, len(s) + p1)
    else:
        p1 = s.find(start, idx1, idx2)
    if p1 >= 0:
        p1 = p1 + len(start)
        if len(end) == 0:
            # idx2, not len(s): an empty `end` means "to the end of the caller's window", and
            # ignoring idx2 here returned content from past the declared upper bound.
            p2 = idx2
        else:
            p2 = s.find(end, p1, idx2)
        if p2 >= 0:
            return s[p1:p2]
    return None


def parse_tokens(notation: str, start_token: Optional[str] = "[%clk ", end_token: Optional[str] = "]") -> list:  # nosec B107 - "[%clk " is a PGN chess-notation clock-annotation marker string (see docstring example), not a credential
    """

    >>> parse_tokens('1. Nf3 { [%clk 0:03:00] } g6 { [%clk 0:03:00] } 2. c4 { [%clk 0:03:00] } Bg7 { [%clk 0:03:01] } 3. Nc3 { [%clk 0:03:01] } Nf6 { [%clk 0:03:02] } ',start_token='[%clk ',end_token=']')
    ['0:03:00', '0:03:00', '0:03:00', '0:03:01', '0:03:01', '0:03:02']

    """
    start_token = start_token if start_token is not None else "[%clk "
    end_token = end_token if end_token is not None else "]"
    p1, p2 = 0, 0
    tokens = []
    while True:
        p1 = notation.find(start_token, p2)
        if p1 < 0:
            break
        p1 = p1 + len(start_token)
        p2 = notation.find(end_token, p1)
        if p2 < 0:
            logger.warning(f"No end token ({end_token}) found in {notation[:p1]}")
            break
        tokens.append(notation[p1:p2])
    return tokens


def make_text_from_inner_html_elements(elem: Any) -> str:
    """Useful for creating texts from beautiful Soup html with many elements. Renders stream of text from several elements properly, as opposed to dumb .text property"""
    tags = [tag.replace(r"\n", "").strip() for tag in elem.strings]
    return "\n".join([tag for tag in tags if len(tag) > 0])


def underscorize_variable(var: Sequence) -> str:
    """Converts a camelCase/PascalCase identifier to snake_case (e.g. 'ProdLangName' -> 'prod_lang_name')."""
    new = ""
    p = None
    for char in var:
        if char.isupper():
            if len(new) > 0:
                if p:
                    if p.islower():
                        new += "_"
                        new += char.lower()
                    else:
                        new += char.lower()
                else:
                    new += char.lower()
            else:
                new += char.lower()
        else:
            new += char
        p = char
    return new


# underscorize_variable('ProdLangName')=='prod_lang_name'


def get_hash(data: Any, algo: Optional[str] = "md5", base: Optional[int] = 64, return_binary: Optional[bool] = False) -> Any:
    """Hashes str/bytes-like `data` with `algo` and returns it base-N encoded (or as a hex/raw digest when base is falsy).

    NOT for security (X-17): the default ``algo="md5"`` is collision-broken. Do not use this function for tokens,
    signatures, integrity checks or password-like values; pass ``algo="sha256"`` or use hashlib/hmac directly.
    Changing the default to sha256 would change every stored digest, so it stays md5 pending owner sign-off.

    Args:
        data: str/bytes-like value to hash (or an object exposing ``getquoted()``, e.g. a psycopg2 adapted value).
        algo: hashlib algorithm name (e.g. "md5", "sha256").
        base: base to encode the digest in via base64 module ("b64encode"/"b32encode"/...); if falsy, returns hex digest (or raw digest bytes when return_binary).
        return_binary: if True, returns raw encoded bytes instead of a decoded str.

    Returns:
        The digest as a str, or as bytes when return_binary is True.
    """
    import hashlib, base64

    digest_obj = hashlib.new(algo if algo is not None else "md5")
    if isinstance(data, str):
        digest_obj.update(data.encode("utf-8"))
    elif hasattr(data, "getquoted"):
        digest_obj.update(data.getquoted())
    else:
        digest_obj.update(data)

    if base:
        encoder_method = f"b{base}encode"
        encoder = getattr(base64, encoder_method)
        if return_binary:
            return encoder(digest_obj.digest())
        else:
            return encoder(digest_obj.digest()).decode("utf-8")
    else:
        if return_binary:
            return digest_obj.digest()
        else:
            return digest_obj.hexdigest()  # same as base16


def strip_characters(text: str, char_list: Sequence) -> str:
    """Removes every occurrence of each character/substring in `char_list` from `text`."""
    for char in char_list:
        text = text.replace(char, "")
    return text


def strip_doubled_characters(text: str, char_list: Sequence) -> str:
    """Collapses consecutive repeats of each character in `char_list` down to a single occurrence (e.g. "aa" -> "a")."""
    for char in char_list:
        # "" * 2 is in every text and replacing it changes nothing, so an empty entry would loop forever.
        while char and char * 2 in text:
            text = text.replace(char * 2, char)
    return text


def rpad(txt: str, n: int = 0, symbol: str = ".") -> str:
    """
    >>> rpad("abc",5,".")
    'abc..'
    """
    return txt.ljust(n, symbol)


def shorten_path(path: str, prefix: str = "", prefix_replacement: str = "", default: str = "", default_replacement: Optional[str] = None) -> Optional[str]:
    """
    Shortens out default values/parts prefixing string: the prefix is replaced once, and only where the path begins with it.

    >>> shorten_path('https://i.ebayimg.com/thumbs/images/g/AgQAAOSwIZ5fC-Dp/s-l225.jpg',prefix='https://i.ebayimg.com/thumbs/images/g/',default='https://ir.ebaystatic.com/pictures/aw/pics/stockimage1.jpg')
    'AgQAAOSwIZ5fC-Dp/s-l225.jpg'

    """
    import pandas as pd

    if pd.notnull(path):
        if path == default:
            return default_replacement
        if prefix and path.startswith(prefix):
            return prefix_replacement + path[len(prefix) :]
        return path
    return None


def slugify(value: str, allow_unicode: bool = True, lowercase: bool = False) -> str:
    """
    Taken from https://github.com/django/django/blob/master/django/utils/text.py
    Convert to ASCII if 'allow_unicode' is False. Convert spaces or repeated
    dashes to single dashes. Remove characters that aren't alphanumerics,
    underscores, or hyphens. Convert to lowercase. Also strip leading and
    trailing whitespace, dashes, and underscores.

    DOES NOT PRESERVE A DOT BEFORE FILE EXTENSION!
    """
    value = str(value)
    if allow_unicode:
        value = unicodedata.normalize("NFKC", value)
    else:
        value = unicodedata.normalize("NFKD", value).encode("ascii", "ignore").decode("ascii")
    if lowercase:
        value = value.lower()
    value = re.sub(r"[^\w\s-]", "", value)
    value = re.sub(r"[-\s]+", "-", value).strip("-_")

    return value  # type: ignore[no-any-return]  # value enters as an unannotated parameter, so re.sub keeps it Any


def camel_case_split(str: str) -> list:  # noqa: A002 -- public API (pyutilz.__init__ alias), signature tracked by tests/test_meta/test_api_stability.py
    """Splits camelcased sentence into individual words.

    >>> camel_case_split("ThisIsInCamelCase")
    ['This', 'Is', 'In', 'Camel', 'Case']

    >>> camel_case_split("")
    []
    """
    if not str:
        return []

    words = [[str[0]]]

    for c in str[1:]:
        if words[-1][-1].islower() and c.isupper():
            words.append(list(c))
        else:
            words[-1].append(c)

    return ["".join(word) for word in words]
