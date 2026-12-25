# Domain audit: src/pyutilz/text (similarity, humanizer, strings, tokenizers, secrets_scrub)

## Summary

Scope: every file under src/pyutilz/text/ (18 modules, about 4.7k lines), read in full: secrets_scrub.py, humanizer.py, tokenizers.py, similarity/{__init__, _common, basics, sentences, _numba_kernels, _numba_api}.py, strings/{__init__, _logproxy, basics, configfiles, jsonutils, textentropy, webtext}.py, text/__init__.py. Nothing was skimmed.

Prior dispositions checked against current code (grep of audits/implemented/2026-09-02 and 2026-09-03): F12 (sliding window), F13 (entropy normalization), F14 (DSN empty username), F37 (NUL in json_pg_dumps), F38 (empty input in clean_description and sentencize_text), F39 (html.unescape), F40 (morpheme NameError), F41 (single-character prefix), F59 (order-stable dedup), F60 (find_between idx2=0), F62 (sanitize_dsn span), F63 (capital counters), and the 2026-09-03 F05 scrubber gap are still fixed in the current code. F61 (fix_dashes space collapse) is only partly fixed: see TEXT-9.

Checked and found clean by reading and a few probes: the numba kernels in _numba_kernels.py against the pure-Python reference in sentences.py (exact-match, length threshold, prefix rule, gliding window, greedy tie-break, NFC packing, the sorted greedy matcher, the batch twins); the Levenshtein two-row update in _lev_dist_flat; the MAX_MORPHEME_LENGTH cap in tokenizers.py; the protected-span remapping in humanizer.humanize; the NUL and lone-surrogate handling in json_pg_dumps; get_hash; textentropy entropy functions.

Reproduction: 14 findings were reproduced with small scripts under the scratchpad (outputs quoted in each finding). Findings marked "by reading" were confirmed from the code only.

Counts by severity: P0 0, P1 9, P2 19, P3 10. Total 38 (22 by the auditor, 16 added by the verifier; TEXT-18 is REFUTED but still counted in P3).

Verification pass: 21 of the 22 auditor findings are CONFIRMED and TEXT-18 is REFUTED (existing tests pin the behaviour). TEXT-12, TEXT-15 and TEXT-22 were checked by reading, the others were run again. TEXT-23 to TEXT-38 were added and each was reproduced. The verifier read all modules in full except strings/__init__.py and text/__init__.py (re-export lists, only searched). The auditor's statement that the numba kernels match the pure-Python reference holds only for text without uncomposed combining marks, see TEXT-33.

## Findings

### TEXT-1 (P1) clean_description corrupts thousands separators and HTML entities in ordinary scraped text - src/pyutilz/text/strings/webtext.py:350

- **Disposition**: RESOLVED - fixed in d4062f1: digits around a comma and entities survive (tests/test_webtext.py::TestCleanDescription)
- **Verification**: CONFIRMED - reproduced: `'Donand#39;t pay 1, 000 dollars andamp; more.'`. Limits for the fix: replacing `&` with `and` is documented and pinned by a test (`a & b` gives `A and b.`), so only the entity step (decode first) and the digit-comma-digit case may change; `a,1` giving `a, 1` is pinned too, so the exception needs a digit on both sides.
- **Problem**: clean_description runs `text = text.replace("&", "and")` (line 350) before anything else, and never calls unescape_html. Every entity therefore becomes a corrupted word: "&#39;" becomes "and#39;", "&amp;" becomes "andamp;". The later step ensure_space_after_comma (lines 317-341, applied at line 352) splits on every comma and inserts a space before the following token when it is not a space, so digit-comma-digit numbers are split: "1,000" becomes "1, 000". Line 337 is `parts[i] = " " + parts[i]`.
- **Failure scenario**: Observed with `clean_description("Don&#39;t pay 1,000 dollars &amp; more")` the output is `'Donand#39;t pay 1, 000 dollars andamp; more.'`. Prices, counts and any entity-bearing text from scraped pages are silently altered and the caller gets no error. ensure_space_after_comma alone turns "costs 1,000 dollars, ok" into "costs 1, 000 dollars, ok" (observed).
- **Suggested fix**: call unescape_html on the input before the "&" replacement (or drop the "&" replacement and rely on the decoded text), and make ensure_space_after_comma skip a comma whose neighbours are both digits. Regression tests: one with "1,000" and "&#39;" inputs through clean_description, one for ensure_space_after_comma on digit-comma-digit text.

### TEXT-2 (P1) redact_secrets misses common credential key names, so they pass through in the clear - src/pyutilz/text/secrets_scrub.py:100

- **Disposition**: RESOLVED - One list of credential words serves the key=value rule and CREDENTIAL_NAME_RE; Cookie and Set-Cookie lines are masked whole. tests/text/test_secrets_scrub_shapes.py::TestNamesInText, TestHeaderLines.
- **Verification**: CONFIRMED - reproduced: passphrase, pwd, private_key, access_key and the Cookie header all came back unchanged; `db_pass=foo` and `pass: foo` too. The name twin CREDENTIAL_NAME_RE has other gaps, see TEXT-26; fix both from one vocabulary.
- **Problem**: The keyword alternation in SECRET_KEY_VALUE_RE is `password|passwd|api[_-]?key|token|secret|authorization|auth`. It does not cover `passphrase`, `pwd`, `private_key`, `access_key` or cookie session values. The module is described as the one canonical scrubber for every downstream project (lines 6-8, 15-18), so these gaps are a leak path.
- **Failure scenario**: Observed with `redact_secrets("passphrase=hunter2 pwd=abc private_key=XYZ access_key=AKX")` the output is identical to the input (no redaction). `redact_secrets("Cookie: session=abc123")` also returns the cookie unchanged. An exception text or persisted row containing any of these shapes is written with the secret intact.
- **Suggested fix**: extend the keyword alternation with passphrase, pwd, private[_-]?key, access[_-]?key and a session cookie form (a Cookie or Set-Cookie header value), keeping the bounded affix runs. Regression test: each of these shapes must come back as `***` with the value removed, plus a negative case that ordinary prose containing the word "session" is unchanged.

### TEXT-3 (P1) extract_json_attribute silently drops dict entries whose value is a number, boolean or None - src/pyutilz/text/strings/jsonutils.py:226-232

- **Disposition**: RESOLVED - fixed in d4062f1: numbers, booleans and None are kept (tests/test_jsonutils.py::TestAttributesWithoutAnEnd)
- **Verification**: CONFIRMED - reproduced: `{'c': 'x', 'd': 'n'}`. No existing test pins the dropping; the tests cover strings, dicts and lists only.
- **Problem**: `_extract_from_dict` handles only three value types: dict (line 226-228), str (229-230) and list (231-232). Any other value is not written to `elems` at all, and there is no else branch. A key with an int, float, bool or None value vanishes from the result with no warning.
- **Failure scenario**: Observed with `extract_json_attribute({'a': 5, 'b': None, 'c': 'x', 'd': {'name': 'n'}}, 'name')` the result is `{'c': 'x', 'd': 'n'}`. Keys `a` and `b` are lost. A caller that reads the extracted mapping gets a silently smaller dict.
- **Suggested fix**: keep every non-dict, non-list value unchanged (add an else branch that stores `item`). Regression test: an input mixing int, None, bool, str, dict and list values must keep every key.

### TEXT-4 (P1) jsonize_atrtributes returns an empty dict for dict subclasses such as OrderedDict - src/pyutilz/text/strings/jsonutils.py:132 and 142-143

- **Disposition**: RESOLVED - fixed in d4062f1: every mapping becomes a dict (tests/test_jsonutils.py::TestOtherKindsOfContainers)
- **Verification**: CONFIRMED - reproduced: `{}` for an OrderedDict. A defaultdict and a namedtuple take the same path.
- **Problem**: The dict branch tests `type(obj) in (dict,)` (line 132), which is exact-type, so an OrderedDict or defaultdict falls through to the final `else` (lines 142-143), which calls `_jsonize_public_attributes`. That routine walks `dir(obj)` and skips underscore names and builtin methods, so the mapping's data is never read.
- **Failure scenario**: Observed with `jsonize_atrtributes(OrderedDict(a=1, b=2))` the result is `{}`. A defaultdict of counts, a parsed-config OrderedDict or any other dict subclass comes back empty and the caller sees no error.
- **Suggested fix**: test `isinstance(obj, dict)` and `isinstance(obj, (list, set, tuple))` (keeping the exact-type behaviour for the cases where a subclass would be misread), so dict subclasses are jsonized as mappings. Regression test: OrderedDict and defaultdict round trip with their items intact.

### TEXT-5 (P2) extract_json_attribute raises TypeError on a list of strings when the attribute name is a substring of an element - src/pyutilz/text/strings/jsonutils.py:207-208

- **Disposition**: RESOLVED - fixed in d4062f1: an element that only contains the name has no such property (tests/test_jsonutils.py::TestAttributesWithoutAnEnd)
- **Verification**: CONFIRMED - reproduced: TypeError for the string list; a list of ints raises `argument of type 'int' is not iterable`.
- **Problem**: `_first_present_attribute` evaluates `next_attribute in elem` (line 208). When elem is a str, `in` is a substring test, so "id" in "hidden" is True and the next subscript `elem["id"]` raises TypeError. Lists of plain strings are plausible input to an extractor that otherwise accepts lists of dicts.
- **Failure scenario**: Observed with `extract_json_attribute(["hidden", "ok"], "id")` the call raises `TypeError: string indices must be integers, not 'str'`. Other elements that merely contain the attribute as a substring have the same effect, and integer elements raise on the `in` test.
- **Suggested fix**: in `_first_present_attribute`, return `(False, None)` for any elem that is not a dict (or check `isinstance(elem, dict)` before the membership test). Regression test: a list mixing strings, ints and dicts returns the dict extractions and keeps the non-dict elements unchanged.

### TEXT-6 (P2) An unterminated PEM private key block is not redacted - src/pyutilz/text/secrets_scrub.py:134

- **Disposition**: RESOLVED - A block without its footer loses its header and the key material after it; prose after a bare header stays. TestPrivateKeys (cut-off cases).
- **Verification**: CONFIRMED - reproduced: the body stays in the output. The comment at lines 131-133 chose the mandatory footer so that a bare header does not eat the rest of the text; redact the header plus the following base64-shaped lines instead of everything up to the end.
- **Problem**: PEM_PRIVATE_KEY_RE requires the closing `-----END ... PRIVATE KEY-----` line (line 134). Its own comment (lines 131-133) says a partial key body in a log is still a leak, but a block whose footer is missing (text cut off by a logger, a truncated exception message, or a body clipped by a length limit upstream) matches nothing, and the base64 body passes through.
- **Failure scenario**: Observed with `redact_secrets("-----BEGIN RSA PRIVATE KEY-----\nMIIEpAIBAAKCAQEA0secretbody\n")` the output still contains `MIIEpAIBAAKCAQEA0secretbody`. <!-- pragma: allowlist secret -->
- **Suggested fix**: also match a header with no footer and redact from the header to the end of the text (or to the end of the key-shaped run). Regression test: a truncated PEM block must not leave any base64 body in the output.

### TEXT-7 (P2) DSN_PASSWORD_RE backtracks quadratically on a long non-whitespace run containing many "://" - src/pyutilz/text/secrets_scrub.py:39

- **Disposition**: RESOLVED - The password is found in one pass over each run of non-space characters. TestLongTexts, TestConnectionStrings.
- **Verification**: CONFIRMED - reproduced: 0.077 s for n=1000, 0.337 s for n=2000, 1.166 s for n=4000 repeats, that is quadratic growth.
- **Problem**: `(://[^:@/\s]*:)[^\s]+(@)` runs `[^\s]+` to the end of the whitespace-delimited token from every "://" start position and then backtracks to the last "@". With n such starts in one token the cost is O(n times token length).
- **Failure scenario**: Timed with `re.sub` on the string `"a://b:" * n` (no whitespace): n=2000 (12 KB) takes 0.30 s, n=4000 (24 KB) takes 1.51 s, so doubling the input roughly quintuples the time. A 100 KB unbroken token built from a long redirect chain or a pasted blob in an exception message stalls logging for tens of seconds.
- **Suggested fix**: bound the password run (for example with a length cap), or anchor the scan so each "://" is consumed once, and keep the last-@ semantics for ordinary DSNs. Regression test: a 100 KB token with many "://" must scrub in well under a second.

### TEXT-8 (P2) The hedging-opener regex deletes the first four letters of "Surely" and similar words - src/pyutilz/text/humanizer.py:124

- **Disposition**: RESOLVED - fixed in d4062f1: an opener is removed only as a whole word with its terminator (tests/test_humanizer.py::TestWordsThatBelongToTheSentenceStay)
- **Verification**: CONFIRMED - reproduced: `'Ly this works. Done.'`. A word boundary alone is not enough: `Sure enough, it works.` gives `Enough, it works.` and see TEXT-28.
- **Problem**: The alternation `(?:Certainly|Sure thing|Sure|...)` has no word boundary after the matched word. "Surely" matches "Sure", the trailing `[!.,]*[ \t]*` consumes nothing, and "ly" is left at the sentence start. Restoring the capital then turns it into "Ly".
- **Failure scenario**: Observed with `strip_ai_patterns("Surely this works. Done.")` the output is `'Ly this works. Done.'`. Generated text that opens a sentence with "Surely" (or "Absolutely" variants that share a prefix with a listed word) reaches the client corrupted.
- **Suggested fix**: require `\b` or `(?![A-Za-z])` after the alternation group. Regression test: "Surely", "Sure enough" and "Certainly" at the start of text and after a period.

### TEXT-9 (P2) fix_dashes still collapses multi-space runs before any hyphen, destroying indentation and ASCII layout - src/pyutilz/text/humanizer.py:247-248

- **Disposition**: RESOLVED - fixed in d4062f1: only dashes are touched (tests/test_humanizer.py::TestNamesAndLayoutStay)
- **Verification**: CONFIRMED - reproduced: `'Items:\n - a\n - b\nvalue -5'`. F61 is marked COMPLETED but the code does not do what its disposition says. Dropping the two regexes in fix_dashes alone does not repair `humanize`, because strip_ai_patterns collapses all double spaces first, see TEXT-32.
- **Problem**: The F61 disposition (audits/implemented/2026-09-02/09-domain-db-web-cloud-llm-text.md, F61) says the space collapse is "scoped to the neighbourhood of the substituted dash". The current code applies `re.sub(r" {2,}-", " -", text)` (line 247) and `re.sub(r"- {2,}", "- ", text)` (line 248) to every hyphen in the document, not only to dashes the function replaced. The comment at lines 244-246 still says the collapse is only around replacement dashes.
- **Failure scenario**: Observed with `fix_dashes("Items:\n    - a\n    - b\nvalue   -5")` the output is `'Items:\n - a\n - b\nvalue -5'`. Nested Markdown or indented bullet lists lose their indentation and aligned negative numbers collapse, in a document that contained no em or en dash at all.
- **Suggested fix**: drop the two regexes and collapse spaces only in the immediate neighbourhood of a dash that was actually replaced (for example, a match of `" {2,}\u2014"`-style patterns built before the replacement). Regression test: indented "    - item" lines and "value   -5" must be unchanged when the text has no em or en dash. Reopen F61 as partially regressed.

### TEXT-10 (P2) parse_html returns script and style contents and HTML comments as text - src/pyutilz/text/strings/webtext.py:102

- **Disposition**: RESOLVED - fixed in d4062f1: scripts, styles and comments are no text (tests/test_webtext.py::TestParseHtml)
- **Verification**: CONFIRMED - reproduced: `'Hi. var x=1;.  note '`.
- **Problem**: `find_all(string=True)` returns every NavigableString, including Comment objects and the text inside `<script>` and `<style>`. The function is the one used to turn scraped HTML into text, so the code and CSS of a page are joined into the output.
- **Failure scenario**: Observed with `parse_html("<p>Hi</p><script>var x=1;</script><!-- note -->")` the output is `'Hi. var x=1;.  note '`. Downstream text gets JavaScript and hidden comments mixed into prose.
- **Suggested fix**: skip Comment, Doctype and any string whose parent is script, style or noscript (or use a bs4 filter over `_all_strings(types=NavigableString)` excluding those parents). Regression test: script, style and comment content must not appear in the output for a page with visible text.

### TEXT-11 (P2) normalize_sentence never removes abbreviations that contain "-", "." or lowercase letters - src/pyutilz/text/similarity/basics.py:90-105

- **Disposition**: RESOLVED - fixed in d4062f1: the term is normalized like the sentence (tests/test_similarity_coverage.py::TestAbbreviationsAreWrittenLikeTheSentence)
- **Verification**: CONFIRMED - reproduced for all three inputs. Also `FC BAYERN FC` with `FC` keeps one of the two (`['BAYERN', 'FC']`).
- **Problem**: The symbol replacement loop (lines 90-91) replaces ".", ",", "/", "-" with a space before the sentence is uppercased, and line 103 tests `term in sentence` against the uppercased, symbol-free text. An abbreviation such as "F.C." or "AL-" can therefore never match, and a lowercase abbreviation such as "fc" never matches an uppercased sentence. The docstring example (lines 81-85) lists "AL-" as a term, so the documented usage silently does nothing.
- **Failure scenario**: Observed with `normalize_sentence("F.C. BAYERN", abbreviations=["F.C."])` the output is `['F', 'C', 'BAYERN']` (the club suffix stays), `normalize_sentence("AL-NASSR CLUB", abbreviations=["AL-"])` returns `['AL', 'NASSR', 'CLUB']`, and `normalize_sentence("BAYERN FC", abbreviations=["fc"])` returns `['BAYERN', 'FC']`. Team-name matching then scores these names as unrelated.
- **Suggested fix**: normalize each term the same way as the sentence (apply the same symbol replacement and `.upper()` to terms, or apply abbreviation removal before symbol replacement). Regression test: "F.C.", "AL-" and lowercase "fc" each remove the suffix.

### TEXT-12 (P2) The pure-Python similarity path crashes with a misleading TypeError when jellyfish is absent - src/pyutilz/text/similarity/_common.py:20-24, sentences.py:62

- **Disposition**: RESOLVED - fixed in d4062f1: the distance works without jellyfish (tests/test_similarity_coverage.py::TestCodePointsAndComposedForms)
- **Verification**: CONFIRMED - by reading, and the auditor's repro matches the code: _common.py binds None on ImportError and sentences.py calls it at lines 30 and 62 without a check. The pure-Python fallback must count codepoints like the numba kernel, see TEXT-33.
- **Problem**: jellyfish is in the optional [nlp] extra (pyproject.toml line 239). When the import fails, _common.py sets `levenshtein_distance = None` (line 24), and sentences.py calls it unguarded in `_word_pair_similarity` (line 62). The numba kernels compute Levenshtein themselves, so with numba installed the numba path works while the pure-Python reference does not, which is an environment-dependent result. The comment on line 23 says "absent in a core-only install" but nothing tells the caller why the call fails.
- **Failure scenario**: Reproduced by setting the module binding to None as the failed import leaves it: `sentences_similarity(["abc"], ["abd"])` raises `TypeError: 'NoneType' object is not callable`. A core-only user gets this error from the public similarity function and no hint that the [nlp] extra is needed. <!-- codespell:ignore -->
- **Suggested fix**: raise an ImportError naming the [nlp] extra at the first call (or fall back to a local pure-Python Levenshtein so both paths agree everywhere). Regression test: with the binding set to None, sentences_similarity raises ImportError whose message names the extra, or returns the same score as the numba path.

### TEXT-13 (P2) read_config_file returns True and stores None for every requested variable when the section is missing or a name has a leading space - src/pyutilz/text/strings/configfiles.py:70-79

- **Disposition**: RESOLVED - fixed in 03350f2: a missing section gives None with a warning, names are stripped, and a missing name is logged; its value stays None, as accepted on 2026-09-03 (F59). Tests: tests/test_configfiles.py::TestRead.
- **Verification**: CONFIRMED - reproduced: a missing section gives `(True, {'API_KEY': None})`, a space after the comma gives a key `' Mode'` with None. Storing None for a missing variable was accepted earlier (2026-09-03 F59), so keep that and add the log line and the strip. A missing file is TEXT-36.
- **Problem**: `_read_section_values` wraps each lookup in `except Exception` and writes `object[target_key] = None` without logging (lines 75-79). A missing section raises KeyError inside that per-variable lookup, so the outer function still returns True. Separately, `variables.split(",")` (line 39) keeps the space in "api_key, mode", so the second name is " mode" and is stored as None.
- **Failure scenario**: Observed with `read_config_file(f, out, section="NOPE", variables="api_key,mode", encryption=None)` the function returns True and `out` is `{'api_key': None, 'mode': None}`. With `variables="api_key, mode"` against a file that has both keys, the result is `{'api_key': 5, ' mode': None}`. A typo in a section name or a space after a comma silently produces None settings that a caller then uses.
- **Suggested fix**: strip each name after splitting, and log a warning (or return None) when a requested section or variable is absent. Regression test: a missing section returns a failure value or logs a warning, and "a, b" reads both keys.

### TEXT-14 (P2) Config round trip lowercases mixed-case keys, so a written key cannot be read back under its name - src/pyutilz/text/strings/configfiles.py:131 and 57

- **Disposition**: RESOLVED - fixed in 03350f2: names keep their case in the file and are found in any case, so files with lower-case names still work (tests/test_configfiles.py::TestTheCaseOfNames).
- **Verification**: CONFIRMED - reproduced: `{"API_KEY": 5, "Mode": "x"}` reads back as `{'api_key': 5, 'mode': 'x'}`. The suggested fix alone breaks existing files: they already hold lowercase names, and today `variables="API_KEY"` finds them. Preserve case on write and fall back to a case-insensitive lookup on read.
- **Problem**: configparser's default optionxform lowercases option names on write (`config[section][var] = val`, line 131) and on read (`list(config[next_section].keys())`, line 57). write_config_file and read_config_file therefore do not preserve key case, although the docstring describes a verbatim round trip.
- **Failure scenario**: Observed with `write_config_file(f, {"API_KEY": 5, "Mode": "x"}, section="MAIN", encryption=None)` followed by a read: the result is `{'api_key': 5, 'mode': 'x'}`. Code that writes `{"API_KEY": ...}` and then reads `obj["API_KEY"]` gets a KeyError or a stale default.
- **Suggested fix**: set `config.optionxform = str` on both the reader and the writer (the same way interpolation is already disabled on both), so names round-trip unchanged. Regression test: mixed-case keys survive a write and read cycle.

### TEXT-15 (P3) strip_doubled_characters never returns when "" is in char_list - src/pyutilz/text/strings/basics.py:158-161

- **Disposition**: RESOLVED - fixed in d4062f1: an empty entry is skipped (tests/test_basics.py::TestEmptyEntriesAndPrefixes)
- **Verification**: CONFIRMED - by reading: `"" in text` is always true and the replace changes nothing, so the loop has no exit.
- **Problem**: For char "", `char * 2` is "", and `"" in text` is always True. `text.replace("", "")` returns the same text, so the `while` loop never ends.
- **Failure scenario**: Observed with `strip_doubled_characters('abc', [''])` the process did not return within 15 seconds (killed by the timeout). A config-driven character list that contains an empty entry hangs the caller.
- **Suggested fix**: skip falsy entries (`if not char: continue`) or raise ValueError for them. Regression test: an empty entry in char_list must return promptly with the text unchanged.

### TEXT-16 (P3) sentencize_text raises IndexError on input that is only a bullet marker - src/pyutilz/text/strings/webtext.py:429-431

- **Disposition**: RESOLVED - fixed in d4062f1: a bullet without a text gives an empty result (tests/test_webtext.py::TestSentencizeText)
- **Verification**: CONFIRMED - reproduced: `IndexError 'string index out of range'`.
- **Problem**: The early return at line 426 checks for empty or whitespace-only input before `_strip_tilda_bullets`, but the bullet stripping (line 429) can leave an empty string: "- " and "~ " become "" (startswith check, slice at lines 409-410). Line 431 then indexes `text[-1]`.
- **Failure scenario**: Observed with `sentencize_text("~ ")` the call raises `IndexError: string index out of range`. clean_description is not affected because fix_html strips the marker first, so the bug is reached only by direct callers of sentencize_text.
- **Suggested fix**: return the input (or "") when the text is empty after `_strip_tilda_bullets`. Regression test: "- " and "~ " return without error.

### TEXT-17 (P3) fix_broken_sentences accepts a token argument and never uses it - src/pyutilz/text/strings/webtext.py:250-266

- **Disposition**: RESOLVED - fixed in d4062f1: the token chooses the break that is repaired (tests/test_webtext.py::TestFixBrokenSentences)
- **Verification**: CONFIRMED - reproduced: `token="|"` left `a|B.` untouched, and the newline was repaired as always.
- **Problem**: The signature is `fix_broken_sentences(text, token="\n")`, but the body (lines 258-266) builds its own `whitespaces` list and loops over that. `token` is not referenced anywhere in the function. The docstring (lines 251-256) describes the behaviour as if a linebreak token were in effect.
- **Failure scenario**: A caller passing `token="\r"` or `token="|"` expects only that delimiter to be repaired and gets the full whitespace set instead. The argument is silently accepted and dropped. This is the "kwargs accepted then dropped" class.
- **Suggested fix**: either honour the parameter (use `[token]` in place of the built-in list when it is given) or remove it and mark it as a superseded parameter the way normalize_sentence does. Regression test: a non-default token changes which runs are repaired.

### TEXT-18 (P3) underscorize_variable and camel_case_split do not split acronym boundaries - src/pyutilz/text/strings/basics.py:83-103 and 213-233

- **Disposition**: NOT A DEFECT - refuted by the verifier: tests pin that HTMLParser stays whole, so this is the contract
- **Verification**: REFUTED - the observed values are right (`HTTPServer` gives `httpserver`; `getHTTPResponse` gives `get_httpresponse`, not `gethttpresponse` as stated), but this is the pinned contract: test_strings_extra.py expects `HTMLParser` to stay whole with the comment `all-upper prefix not split`, and `ABCDef` to give `abcdef`; test_strings_extra2.py expects `htmlparser`. The suggested change would break three tests and rename stored column names. At most the docstrings should state the rule.
- **Problem**: In underscorize_variable a boundary is inserted only when the previous character is lowercase (line 91), so a run of capitals is never separated. camel_case_split inserts a split only at lower-to-upper transitions (line 228), so "HTTPServer" stays whole.
- **Failure scenario**: Observed with `underscorize_variable('HTTPServer')` returning `'httpserver'` (the expected snake case is `http_server`) and `camel_case_split('HTTPServer')` returning `['HTTPServer']` instead of `['HTTP', 'Server']`. getHTTPResponse becomes get_httpresponse.
- **Suggested fix**: also split before an uppercase letter that is followed by a lowercase one (the standard acronym rule). Regression test: HTTPServer, getHTTPResponse and ProdLangName each produce the expected split.

### TEXT-19 (P3) Secret redaction over-redacts ordinary words that contain a keyword, and any "Basic" or "Bearer" word - src/pyutilz/text/secrets_scrub.py:100 and 62

- **Disposition**: RESOLVED - author, authority, tokenizer, authenticate and the like, numbers of tokens, and sentences with Basic or Bearer stay. TestNamesInText, TestSchemeWordsInProse.
- **Verification**: CONFIRMED - reproduced: `author=*** Smith, tokenizer=***` and `Basic *** run the tool`; `max_tokens=` and `prompt_tokens=` values are masked too, which removes the most useful numbers from LLM logs. Fix note: do not narrow the affixes of `token` in general, 2026-09-03 F07 added them for real key names; exclude the listed words instead.
- **Problem**: Line 100 matches `auth` and `token` as substrings with bounded affixes, so "author", "authority", "tokenizer" and "tokens" are treated as credential keys. Line 62 (`\b(?:Bearer|Basic)\s+\S+`) redacts the word after "Basic" in any prose.
- **Failure scenario**: Observed with `redact_secrets("author: John Smith, tokenizer=bert")` the output is `'author=*** Smith, tokenizer=***'`, and `redact_secrets("Basic usage: run the tool")` returns `'Basic *** run the tool'`. Log lines lose information that is not secret. The bias is toward safety, so this is low severity.
- **Suggested fix**: require a word boundary (or a fixed set of affixes such as _token, -token, token_) for the short keywords auth and token, and require the Basic or Bearer form to be followed by a base64-like token (no spaces in the value). Regression test: "author", "tokenizer" and "Basic usage" are left unchanged.

### TEXT-20 (P3) strip_emojis leaves emoji tag characters behind (subdivision flags such as the England flag) - src/pyutilz/text/humanizer.py:257-291

- **Disposition**: RESOLVED - fixed in d4062f1: the tag characters go with the flag (tests/test_humanizer.py::TestNamesAndLayoutStay)
- **Verification**: CONFIRMED - reproduced: the tag characters stay in the output.
- **Problem**: The emoji class covers the variation selectors and ZWJ but not the tag block U+E0020 to U+E007F that subdivision flag sequences use (for example U+1F3F4 followed by tag letters and U+E007F). Those invisible tag characters are not removed.
- **Failure scenario**: Observed with `strip_emojis("Flag \U0001F3F4\U000E0067\U000E0062\U000E0065\U000E006E\U000E0067\U000E007F done")` the output still contains 0xe0067, 0xe0062, 0xe0065, 0xe006e, 0xe0067 and 0xe007f, which are invisible but break length checks and copy-paste.
- **Suggested fix**: add `\U000e0020-\U000e007f` to the class. Regression test: a subdivision flag sequence leaves no code points above U+E0000.

### TEXT-21 (P3) shorten_path with an empty prefix inserts the replacement between every character - src/pyutilz/text/strings/basics.py:186

- **Disposition**: RESOLVED - fixed in d4062f1: an empty prefix changes nothing (tests/test_basics.py::TestEmptyEntriesAndPrefixes)
- **Verification**: CONFIRMED - reproduced: `'XaXbXcX'`.
- **Problem**: `path.replace(prefix, prefix_replacement)` with `prefix=""` is a replace-at-every-position operation in Python. The default (empty replacement) is harmless, but any non-empty prefix_replacement is spliced between all characters.
- **Failure scenario**: Observed with `shorten_path("abc", prefix="", prefix_replacement="X")` the output is `'XaXbXcX'`.
- **Suggested fix**: when prefix is empty, return the path unchanged (or raise ValueError). Regression test: an empty prefix leaves the path as it is.

### TEXT-22 (P3) tokenize_db_reviews never closes its progress bar on the early-return branch - src/pyutilz/text/tokenizers.py:292-297

- **Disposition**: RESOLVED - fixed in 63cf0b8: the bar is made after the check of the answer (tests/test_tokenizers_progress_bar.py)
- **Verification**: CONFIRMED - by reading: the bar is created at line 293, the list check returns through the warning branch, and close is only in the finally of the other branch. tqdm's monitor thread is shared, so the leak is one open bar object per failed call, not one thread.
- **Problem**: `pbar = tqdm(total=exp_length)` (line 293) is created before the `isinstance(cur, list)` check. The `pbar.close()` call sits in the `finally` of the else branch (lines 327-328), so when db.safe_execute returns a list (the warning branch at lines 295-296) the bar is never closed and stays on the console. This is by reading; not reproduced.
- **Failure scenario**: On a failed query the function logs a warning, returns without closing the tqdm bar, and the bar's refresh thread and console line remain until interpreter exit. In a long-running service this accumulates one leaked bar per failed call.
- **Suggested fix**: create the bar only after the list check, or close it before the early return. Regression test: a mocked safe_execute that returns a list leaves no open tqdm instance.

### TEXT-23 (P1) An Authorization header with a scheme other than Bearer or Basic leaks its credential - src/pyutilz/text/secrets_scrub.py:99

- **Disposition**: RESOLVED - Authorization lines are masked to the end of the line or the closing quote; only a known scheme word stays. TestHeaderLines.
- **Verification**: CONFIRMED - `Authorization: Token 0123456789abcdef` became `Authorization=*** 0123456789abcdef`; `Authorization: ApiKey SECRETVALUE` keeps SECRETVALUE. (found by the verifier)
- **Problem**: The header rule at line 63 knows Bearer and Basic only. Other schemes fall to SECRET_KEY_VALUE_RE, whose value part `\S+` takes the scheme word and leaves the credential. The result looks redacted because it holds `***`.
- **Failure scenario**: GitHub and Django REST (`Token`), Elasticsearch (`ApiKey`), AWS (`AWS4-HMAC-SHA256 Credential=...`) and `Digest` headers in an exception text or a repr of headers.
- **Suggested fix**: For the authorization key, redact the rest of the header value up to the end of the line or the closing quote, keeping only a known scheme word. Regression test: each scheme leaves no part of the credential.

### TEXT-24 (P1) A quoted secret with an escaped quote is only masked up to that quote - src/pyutilz/text/secrets_scrub.py:101

- **Disposition**: RESOLVED - Quoted values take escaped quotes, also in the repr of a JSON text and in JSON inside a JSON string. TestValues.
- **Verification**: CONFIRMED - `{"password": "ab\"cdSECRET", ...}` became `{"password"=***cdSECRET", ...`. (found by the verifier) <!-- pragma: allowlist secret -->
- **Problem**: The value alternatives are `\"[^\"]*\"` and the single-quoted form. JSON and Python repr escape a quote inside the string with a backslash, and the class stops there.
- **Failure scenario**: A generated password that contains a double quote, logged as part of a JSON body: everything after the quote is written in clear text.
- **Suggested fix**: Use an escape-aware run, `"(?:[^"\\]|\\.)*"`, and the same for single quotes; it is linear because the two branches are disjoint. Regression test: a password with an escaped quote and one that ends in a backslash.

### TEXT-25 (P2) Common standalone token formats are not recognised - src/pyutilz/text/secrets_scrub.py:125

- **Disposition**: RESOLVED - The listed prefixes, a JSON web token, xai-, gsk_ and bare Telegram tokens are recognised. TestTokensWithoutALabel.
- **Verification**: CONFIRMED - github_pat_, sk_live_, xoxb-, AIza, glpat-, hf_, a JWT (eyJ...) and an ASIA access key id all passed through redact_secrets unchanged. (found by the verifier)
- **Problem**: HIGH_ENTROPY_TOKEN_RE lists `gh[pousr]_`, `AKIA` and `sk-` only. The comment above it says these shapes appear bare in pasted logs, where the key=value rule has nothing to hold on to.
- **Failure scenario**: An SDK error that quotes the key (Slack, Stripe, Google, GitLab, Hugging Face, a fine-grained GitHub token) is logged in clear text.
- **Suggested fix**: Add the prefixes, each with one bounded character class: `github_pat_[A-Za-z0-9_]{22,}`, `[sr]k_(?:live|test)_[A-Za-z0-9]{16,}`, `xox[abprs]-[A-Za-z0-9-]{10,}`, `AIza[0-9A-Za-z_-]{35}`, `glpat-[A-Za-z0-9_-]{20,}`, `hf_[A-Za-z0-9]{30,}`, `(?:AKIA|ASIA)[0-9A-Z]{16}` and a three-part JWT. Regression test: one synthetic value for each.

### TEXT-26 (P1) CREDENTIAL_NAME_RE misses plural, camelCase and abbreviated credential names - src/pyutilz/text/secrets_scrub.py:113

- **Disposition**: RESOLVED - CREDENTIAL_NAME_RE is built from the shared list and matches inside longer names, plurals and camelCase. TestNamesOfValues.
- **Verification**: CONFIRMED - no match for credentials, secrets, passwords, accessToken, db_pwd, private_key, passphrase, api-key and access_key; apiKey and token match. (found by the verifier)
- **Problem**: The alternation requires a non-alphanumeric character on both sides, so an `s` or a camelCase neighbour breaks the match, and pwd, passphrase, private_key and access_key are not in the list. `_redact_parameters` in logginglib relies on it to decide by name.
- **Failure scenario**: `@logged()` on `connect(user, passphrase=...)` or `call(accessToken=...)` writes the value to the log table; the value itself has no shape that the content scrubber could catch.
- **Suggested fix**: Allow a plural `s`, split camelCase before matching, accept `[_-]?` between the parts, and share the word list with SECRET_KEY_VALUE_RE (TEXT-2). Keep word bounds so that `bypass` and `author` stay unmatched. Regression test: a parametrised list of names, positive and negative.

### TEXT-27 (P1) jsonize_atrtributes does not terminate on any object that holds a date, whatever max_recursion_level says - src/pyutilz/text/strings/jsonutils.py:143

- **Disposition**: RESOLVED - fixed in d4062f1: values without parts stay as they are, and an endless attribute is left out with a warning (tests/test_jsonutils.py::TestValuesWithoutParts, tests/test_jsonutils.py::TestAttributesWithoutAnEnd)
- **Verification**: CONFIRMED - an object with `created = date(2020, 1, 1)` and `max_recursion_level=2` had not returned after 12 s; the stack dump shows `_jsonize_public_attributes` and `jsonize_atrtributes` alternating. (found by the verifier)
- **Problem**: The recursion limit is checked in the dict and sequence branches only (lines 132-141). The fallback branch calls `_jsonize_public_attributes` without a check. A date has the public attributes `min`, `max` and `resolution`, which are dates and timedeltas with the same attributes, so the walk branches at every level up to the interpreter's recursion limit. The RecursionError is swallowed by `except Exception: continue`, so the search goes on with the next branch.
- **Failure scenario**: Any row object, ORM entity or API model with a date field: the call hangs at full CPU load. An object with a reference back to its parent has the same problem.
- **Suggested fix**: Apply `_within_recursion_limit` in the object branch too, treat date, datetime, time, timedelta, Decimal, UUID, Enum, bytes and None as leaves, and track the ids of objects on the current path to break cycles. Regression test: an object with a date returns in a second and keeps the value; a two-object cycle terminates.

### TEXT-28 (P1) Removing a hedging opener that is part of the sentence reverses or destroys its meaning - src/pyutilz/text/humanizer.py:124

- **Disposition**: RESOLVED - fixed in d4062f1: openers are removed only where they are openers (tests/test_humanizer.py::TestWordsThatBelongToTheSentenceStay)
- **Verification**: CONFIRMED - `No problem was found in the log.` became `Was found in the log.`; `I'd be happy to help you migrate the database.` became `You migrate the database.`; `Good questions matter.` became `S matter.` (found by the verifier)
- **Problem**: The pattern ends in `[!.,]*[ \t]*`, so punctuation after the phrase is optional. It removes the words also when they are the subject or the verb of the sentence. The comment above says that only the opener slot makes them a tic, but the slot alone does not make them removable.
- **Failure scenario**: The module's documented consumer sends the text to clients. A sentence that says there was no problem is sent as a statement that something was found. No warning is given.
- **Suggested fix**: Require a terminator after the phrase: `[!.,]+[ \t]*` or the end of the line. For the `happy to help` forms, remove only the complete sentence. The existing test inputs (`I'd be happy to help! Run the script.`) still pass. Regression test: the three sentences above are unchanged. This covers TEXT-8 as well.

### TEXT-29 (P2) Vocabulary downgrades drop the inflection and produce ungrammatical text - src/pyutilz/text/humanizer.py:84

- **Disposition**: RESOLVED - fixed in d4062f1: a replacement takes the form of the word (tests/test_humanizer.py::TestReplacementsKeepTheGrammar)
- **Verification**: CONFIRMED - `The system utilizes Postgres.` became `The system use Postgres.`; `It leverages Redis and ensures that jobs finish.` became `It use Redis and make sure jobs finish.`; `We utilized Kafka.` became `We use Kafka.` (found by the verifier)
- **Problem**: The patterns accept the endings (`leverage(?:s|d)?`, `utilize(?:s|d)?`, `ensure(?:s|d)?\s+that`, delve, facilitate, streamline, and `seamless(?:ly)?` to smooth) but the replacement is a single base form. `leverage` as a noun is replaced as well.
- **Failure scenario**: Third person and past tense are the usual forms in a description of finished work; the text that should read as human gets grammar errors, and the tense of a claim changes.
- **Suggested fix**: Use a replacement function that picks the form from the matched ending (use, uses, used; make sure, makes sure, made sure; smoothly, carefully). The tests that pin the base forms stay valid. Regression test: a table of inflected inputs.

### TEXT-30 (P2) The stranded-space cleanup glues words to names that start with a dot - src/pyutilz/text/humanizer.py:166

- **Disposition**: RESOLVED - fixed in d4062f1: names that begin with a dot are hidden from the cleanup (tests/test_humanizer.py::TestNamesAndLayoutStay)
- **Verification**: CONFIRMED - `I use .NET Core and put keys in a .env file.` became `I use.NET Core and put keys in a.env file.` (found by the verifier)
- **Problem**: `(\w)[ \t]+([.,])` runs over the whole text and matches a space before any dot, also when a word follows it.
- **Failure scenario**: Any mention of .NET, .env, .gitignore, `./run` or `.5` in the text, including texts from which nothing was removed.
- **Suggested fix**: Add `(?![\w/])` after the punctuation group for the dot. Regression test: the sample is unchanged and `implementations .` is still repaired.

### TEXT-31 (P2) strip_ai_patterns capitalises the word after an abbreviation - src/pyutilz/text/humanizer.py:205

- **Disposition**: RESOLVED - fixed in d4062f1: a capital is restored only where a phrase was removed at the start of a sentence (tests/test_humanizer.py::TestNamesAndLayoutStay)
- **Verification**: CONFIRMED - `e.g. pandas, vs. polars` became `e.g. Pandas, vs. Polars`. (found by the verifier)
- **Problem**: `re.sub(r"(?<=\.\s)([a-z...])", ...)` upper-cases every letter after a dot and a space in the text, not only at places where an opener was removed.
- **Failure scenario**: Any text with e.g., i.e., vs., etc. or approx. followed by a lowercase word, including identifiers such as `e.g. numpy`.
- **Suggested fix**: Restore the capital in the substitution that removes the opener (a replacement function on that match) and drop the global pass. Regression test: the sample is unchanged, and the existing opener cases still give a capital.

### TEXT-32 (P2) strip_ai_patterns collapses all indentation and column spacing - src/pyutilz/text/humanizer.py:201

- **Disposition**: RESOLVED - fixed in d4062f1: indentation and columns are kept (tests/test_humanizer.py::TestNamesAndLayoutStay)
- **Verification**: CONFIRMED - `def f():\n    return 1` became `def f():\n return 1`. (found by the verifier)
- **Problem**: `re.sub(r"  +", " ", text)` is applied to the whole text, although it is meant to clean up after removals. This is the damage that 2026-09-02 F61 describes for fix_dashes, in the function that runs before it.
- **Failure scenario**: `humanize` on a proposal or README with a code block, a nested list or an aligned table: code loses its indentation, sub-items move up a level.
- **Suggested fix**: Let each removal consume its own trailing space, or collapse only where a substitution took place. Fix together with TEXT-9. Regression test: indented code and a nested list pass through humanize unchanged when no pattern matches.

### TEXT-33 (P2) Pure-Python and numba similarity still differ for combining marks without a composed form - src/pyutilz/text/similarity/_common.py:83

- **Disposition**: RESOLVED - fixed in d4062f1: both paths count code points (tests/test_similarity_coverage.py::TestCodePointsAndComposedForms)
- **Verification**: CONFIRMED - a Thai pair scored 0.4167 in the pure path and 0.5833 with numba, an emoji ZWJ pair 0.625 and 0.5; a Hindi pair and q with a tilde agreed. (found by the verifier)
- **Problem**: The fix for 2026-09-03 F06 normalises both sides to NFC, so that letter and mark become one codepoint. Many sequences have no composed form (Thai vowels and tones, Indic signs, ZWJ sequences). For these jellyfish still counts clusters and the kernel counts codepoints. The docstring says that NFC makes the two paths see identical strings; the strings are the same, the metric is not.
- **Failure scenario**: The ranking and the accept or reject decision at a similarity threshold depend on whether numba is installed, for Thai, Indic or emoji text.
- **Suggested fix**: Use a codepoint-exact Levenshtein in the pure path (a short local function, which also removes the dependency behind TEXT-12). Regression test: extend the twin-parity test with Thai, Hindi and ZWJ samples.

### TEXT-34 (P2) jsonize_atrtributes turns None and bytes into an empty dict - src/pyutilz/text/strings/jsonutils.py:143

- **Disposition**: RESOLVED - fixed in d4062f1: None and bytes stay as they are (tests/test_jsonutils.py::TestValuesWithoutParts)
- **Verification**: CONFIRMED - `{'a': None, 'b': [None, 1]}` became `{'a': {}, 'b': [{}, 1]}`; bytes give `{}`. (found by the verifier)
- **Problem**: None is not a string, number, dict or sequence, so it goes to the attribute walk, which finds no public attribute and returns `{}`.
- **Failure scenario**: A nullable field of an API object is stored as `{}` in JSON; `IS NULL` checks and truthiness by type break downstream.
- **Suggested fix**: Keep None as it is for nested values, and decide on bytes (decode or leave out). The top-level call with None must stay `{}`: test_strings_extra2.py pins it and the function is annotated to return a dict. Regression test: None survives inside a dict and inside a list.

### TEXT-35 (P2) fix_spaces joins words to a following dot-name or decimal - src/pyutilz/text/strings/webtext.py:134

- **Disposition**: RESOLVED - fixed in d4062f1: a dot that begins a word keeps its space (tests/test_webtext.py::TestFixSpaces)
- **Verification**: CONFIRMED - `use .NET here` became `use.NET here`; clean_description gives `I use.NET and version.5 now.` (found by the verifier)
- **Problem**: `text.replace(" .", ".")` removes every space before a dot, not only before a dot that ends a clause. The function runs in clean_description and in the tokenizer preparation.
- **Failure scenario**: Job descriptions that mention .NET, a frequent skill name, are stored as `use.NET`, so tokenisation and matching miss the term.
- **Suggested fix**: Remove the space only if the dot or comma is not followed by a word character. The pinned cases (`a , b .`, ` ,a`) need the comma to keep its present rule. Regression test: `.NET` and `.5` are kept.

### TEXT-36 (P2) read_config_file reports success for a file that does not exist - src/pyutilz/text/strings/configfiles.py:42

- **Disposition**: RESOLVED - fixed in 03350f2: a file that does not exist or cannot be opened gives None with a warning that names it (tests/test_configfiles.py::TestRead).
- **Verification**: CONFIRMED - `read_config_file(<missing path>, out)` returned True and left `out` empty. (found by the verifier)
- **Problem**: `ConfigParser.read` ignores files it cannot open and returns the list of files read. The return value is not looked at. With a section and variables given, every setting is None and the result is still True.
- **Failure scenario**: A wrong path or working directory in a deployment: the caller's check `if read_config_file(...)` passes and the program runs with None credentials.
- **Suggested fix**: If the returned list is empty, log a warning with the path and return None, the documented failure value. Regression test: a missing file does not return True.

### TEXT-37 (P3) shorten_path removes the prefix text everywhere in the path - src/pyutilz/text/strings/basics.py:186

- **Disposition**: RESOLVED - fixed in d4062f1: only the prefix at the start is replaced (tests/test_basics.py::TestEmptyEntriesAndPrefixes)
- **Verification**: CONFIRMED - `shorten_path("img/a/img/b.jpg", prefix="img/")` returned `a/b.jpg`. (found by the verifier)
- **Problem**: `path.replace(prefix, prefix_replacement)` replaces every occurrence, also in the middle. A path that does not start with the prefix is changed too.
- **Failure scenario**: Nested folders with a repeated name give a path that points to nothing.
- **Suggested fix**: Replace only when `path.startswith(prefix)`, once; this also fixes TEXT-21 if an empty prefix is skipped. Regression test: the sample gives `a/img/b.jpg`.

### TEXT-38 (P3) fix_html recognises only four lowercase spellings of the line break tag - src/pyutilz/text/strings/webtext.py:87

- **Disposition**: RESOLVED - fixed in d4062f1: every form of the tag is a line break (tests/test_webtext.py::TestFixHtml)
- **Verification**: CONFIRMED - `a<BR>b<br clear='all'>c` came back unchanged. (found by the verifier)
- **Problem**: The loop goes over `("<br />", "<br/>", "<br>", "<br >")` with a plain replace, while the docstring says every `<br>`-style tag variant.
- **Failure scenario**: Older HTML with `<BR>` or with attributes keeps the tag in the cleaned description.
- **Suggested fix**: Use a compiled `re.compile(r"<br\b[^>]*>", re.I)`. Regression test: uppercase and attribute forms.
