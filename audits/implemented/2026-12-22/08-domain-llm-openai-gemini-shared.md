# LLMB domain audit: OpenAI-compatible and shared LLM layer (pyutilz 10d19e9)

## Summary

Scope: src/pyutilz/llm/ files openai_compat.py, _openai_compat_http.py, _openai_compat_body.py, openai_provider.py, openai_tokens.py, gemini_provider.py, xai_provider.py, deepseek_provider.py, _retry.py, _pricing.py, token_counter.py, degeneracy.py, generation_metadata.py, _unset.py, _sdk_placeholders.py, __init__.py.

Read in full: all 16 files listed above (openai_compat.py in four slices, gemini_provider.py in two).

Cross-checked against audits/implemented (2026-09-02, 2026-09-03, 2026-09-26, 2026-10-15): PROV-8, PROV-19, PROV-33, CORE-4, OR-1 and the 2026-09-03 stream-tool-call and length items were read. PROV-8 and PROV-19 are reopened below (the first for Gemini only, the second because its stated behaviour is not what the code does).

Reproduced with scratch scripts under D:/Temp/AppData/Local/Temp/claude/s/422006088583/scratchpad/LLMB/ (repro1.py, repro2.py, repro3.py; PYUTILZ_KERNEL_CACHE_DIR set to a scratch folder; no network, no GPU, one process at a time): LLMB-1, LLMB-2, LLMB-3, LLMB-5, LLMB-6 (by reading only, see its entry), LLMB-7, LLMB-8, LLMB-9, LLMB-10 (by reading), LLMB-11, LLMB-12, LLMB-13 (signature inspected, not called), LLMB-14 (by reading), LLMB-15 (by reading).

Checked and found clean (no finding): SSE line splitting and [DONE] handling in _stream_attempt; missing [DONE] (loop ends normally); tool-call fragment reassembly by index in _accumulate_stream_tool_calls; cumulative usage recording once per stream; cost arithmetic in _pricing.py (surcharge and short-context totals are consistent with per-call price_call); Retry-After parsing; Retry-After floor in the stream backoff; PerCallAttr usage for concurrent calls; _close across per-loop clients; degeneracy.py (regex and counters); generation_metadata.py (best-effort, key filtering, client close); _unset.py; _sdk_placeholders.py; __init__.py lazy re-exports.

Counts by severity: P0 0, P1 1, P2 14, P3 10. Total 25 findings (including refuted).

Verification: every finding was re-checked against the code, its callers and its tests, most with offline repro scripts (24 CONFIRMED, 0 PLAUSIBLE, 1 REFUTED). Findings LLMB-16 to LLMB-25 were added by the verifier. Severities in the headings and the counts above are the verified ones.

## Findings

### LLMB-1 (P2) json_schema is silently dropped when the model lacks strict schema support and json_mode is False - src/pyutilz/llm/_openai_compat_body.py:77-84

- **Disposition**: RESOLVED - fixed in 5f682ce: a schema that the model cannot be held to becomes response_format json_object, with the warning that said so before (tests/llm/test_openai_compat_answers.py::test_a_schema_that_a_model_cannot_hold_to_becomes_plain_json)
- **Verification**: CONFIRMED - reproduced: `_response_format(False, schema)` with `supports_json_schema()` False returned `None`, `last_json_schema_applied` False. The tests that call `_response_format` with a schema use a provider that supports it, so none pins the None.
- **Problem**: `_response_format` logs that the call "falls back to json_object", but the fallback to `{"type": "json_object"}` only happens under `if json_mode:`. With `json_mode=False` (the default on `generate()`) and `supports_json_schema()` returning False, the function returns `None`, so no response_format is sent at all. The docstring of `generate()` in openai_compat.py says the call "degrades to plain JSON mode with a warning", which is not what happens.
- **Failure scenario**: A subclass or model where `supports_json_schema()` is False is called as `generate(prompt, json_schema=schema)`. Reproduced: `_response_format(False, {"name": "x", "schema": {"type": "object"}})` returns `None` and `last_json_schema_applied` is False, while the logged warning says "falling back to json_object". The caller receives free text, and any code that parses it as JSON gets a decode error or a prose-wrapped answer. The flag does report False, so the failure is visible only to a caller who checks it.
- **Suggested fix**: In the unsupported branch, return `{"type": "json_object"}` when a json_schema was requested (that is what the warning and the docstring promise), not only under `if json_mode`. Regression test: a provider subclass with `supports_json_schema` returning False, calling `_response_format(False, schema)`, must return `{"type": "json_object"}`.

### LLMB-2 (P2) A Responses API body with status "failed" and partial text is returned as a successful answer - src/pyutilz/llm/xai_provider.py:374-381

- **Disposition**: RESOLVED - fixed in 5f682ce: every status but completed is an error that carries the text; a failed or cancelled response is an LLMStreamInterruptedError with the reason of xAI (tests/llm/test_xai_provider.py::TestLiveSearch::test_a_fragment_is_no_answer, tests/llm/test_xai_provider.py::TestLiveSearch::test_a_response_that_fails_for_good_is_asked_for_once)
- **Verification**: CONFIRMED - reproduced: status "failed" with one output_text part returned `'partial'`.
- **Problem**: `_unwrap_responses_output` raises only for `status == "incomplete"`, then returns any non-empty text. Status "failed" (and "cancelled") fall through to `return text`. The chat-completions path treats `finish_reason == "error"` as "not an answer" (openai_compat.py:847-852, raising LLMStreamInterruptedError), so the two paths disagree.
- **Failure scenario**: Reproduced: `XAIProvider(api_key=...)._unwrap_responses_output({"status": "failed", "output": [{"type": "message", "content": [{"type": "output_text", "text": "partial answer"}]}]})` returns `'partial answer'`. A caller gets a truncated fragment as a complete answer with no exception and no finish reason recorded beyond `_last_finish_reason = "failed"`.
- **Suggested fix**: Treat any status other than "completed" as a failure: for "failed" or "cancelled" raise LLMStreamInterruptedError (retryable, like the chat path) carrying `partial_text=text`, and keep LLMTruncationError for "incomplete". Regression test: `_unwrap_responses_output` with status "failed" and non-empty text must raise.

### LLMB-3 (P2) A length-capped reply with a partial tool call returns "" instead of raising truncation - src/pyutilz/llm/openai_compat.py:857-865

- **Disposition**: RESOLVED - fixed in 5f682ce: the finish reason is judged before the shortcut for tool calls, so a cut call raises LLMTruncationError (tests/llm/test_openai_compat_answers.py::test_an_answer_means_the_same_everywhere)
- **Verification**: CONFIRMED - reproduced: returned `''` with `_last_finish_reason == 'length'` and a tool call whose arguments are cut.
- **Problem**: In `_unwrap_completion`, the tool-call-only shortcut `if content is None and self.last_tool_calls: return ""` runs before the `finish_reason == "length"` check (line 865). The comment at lines 862-864 says the length check must come first ("ORDER MATTERS"), so the shortcut defeats the documented ordering. The streaming path does not have this problem: `_raise_for_stream_finish` raises for length regardless of tool calls.
- **Failure scenario**: Reproduced with DeepSeekProvider: a response `{"choices": [{"finish_reason": "length", "message": {"content": None, "tool_calls": [{"id": "c1", "type": "function", "function": {"name": "f", "arguments": "{\"a\": \"par"}}]}}]}` returns `''`, `_last_finish_reason` is "length", and `last_tool_calls` holds a tool call whose arguments are cut mid-string. The caller sees a normal tool-call reply, executes the tool with malformed arguments, and never sees LLMTruncationError, which is the signal that should trigger a re-issue with a larger budget.
- **Suggested fix**: Check `finish_reason == "length"` before the tool-call shortcut (or raise when the reason is length and tool calls are present). Regression test: `_unwrap_completion` with finish_reason "length", content None, and one tool call must raise LLMTruncationError with the same finish_reason.

### LLMB-4 (P2) A string-valued "error" in a 200 body is ignored, and the call fails as non-retryable without the message - src/pyutilz/llm/_openai_compat_http.py:101-103

- **Disposition**: RESOLVED - fixed in 5f682ce: error_object reads a plain text as the message, in both guards; words such as rate limit or overloaded make it transient (tests/llm/test_openai_compat_answers.py::test_an_error_in_a_reply_with_status_200)
- **Verification**: CONFIRMED - reproduced: `LLMProviderError: DeepSeek returned no choices`, the server text lost. The suggested fix is incomplete: the wrapper `_raise_for_error_in_body` (src/pyutilz/llm/_openai_compat_body.py:215) has its own `isinstance(payload.get("error"), dict)` guard and returns before `raise_for_error_in_body` is reached, so both guards must change. In a stream the same body ended as an empty successful answer (LLMB-18).
- **Problem**: `raise_for_error_in_body` returns immediately when `error` is not a dict: `error = payload.get("error")` / `if not isinstance(error, dict): return`. Many gateways and proxies send `{"error": "message"}` as a plain string. The body then goes to `_unwrap_completion`, which raises `LLMProviderError("... returned no choices")` (openai_compat.py:843-844). That error is not retryable and drops the server's text. In a streamed chunk that has choices, the error is silently ignored.
- **Failure scenario**: Reproduced: `DeepSeekProvider(api_key=...)._unwrap_completion({"error": "rate limited upstream, retry later"}, resp)` raises `LLMProviderError: DeepSeek returned no choices`. The text "rate limited upstream" is lost, and the transient condition is not retried, although the same condition in the dict form (`{"error": {"code": 429, ...}}`) is retried by the shared policy (see the docstring at openai_compat.py:204-213).
- **Suggested fix**: Accept a string `error` (and a bare message in any non-dict form): normalise it to `{"message": text}` with status 0, so the no-choices branch names the message. Retryable-ness should follow the code if one is present, and a transient-looking string (for example "rate limit", "overloaded") should be mapped as the dict form is. Regression test: `_unwrap_completion({"error": "rate limited"}, resp)` must include "rate limited" in the raised message.

### LLMB-5 (P2) A string-valued "error" makes the 400 repair path crash with AttributeError - src/pyutilz/llm/openai_compat.py:801-815

- **Disposition**: RESOLVED - fixed in 5f682ce: the repair path reads the reason through the same helper as every other error (tests/llm/test_openai_compat_answers.py::test_a_refusal_with_a_plain_text_error_is_an_error_of_the_provider)
- **Verification**: CONFIRMED - reproduced end to end through `generate()` with a mock transport: HTTP 400 `{"error": "bad request text"}` raised `AttributeError: 'str' object has no attribute 'get'`.
- **Problem**: `_repaired_body_or_raise` extracts the detail with `err_body.get("error", {}).get("message", resp.text)` (line 805). When `error` is a string, `.get` raises AttributeError. The surrounding `except` (line 806) catches only ValueError and _JSONDecodeError, so the AttributeError escapes the retry machinery, bypassing the LLMProviderError that the function is meant to raise.
- **Failure scenario**: Reproduced: a 400 response whose JSON body is `{"error": "bad request text"}` makes `_repaired_body_or_raise` raise `AttributeError: 'str' object has no attribute 'get'` instead of LLMProviderError. Callers that catch LLMProviderError to report the upstream message miss the failure, and the error is an unexpected type for any caller's classification.
- **Suggested fix**: Read the detail defensively: `error = err_body.get("error") if isinstance(err_body, dict) else None`, then use `error.get("message")` only when it is a dict, otherwise `str(error)` or `resp.text`. Regression test: a 400 with `{"error": "bad request text"}` must raise LLMProviderError containing that text.

### LLMB-6 (P2) Streamed calls retry outside the shared policy: no per-call deadline, no read-timeout cap, no 402 grace window - src/pyutilz/llm/openai_compat.py:519-528

- **Disposition**: RESOLVED - fixed in 5f682ce: the loop of a stream asks the same stop policy as tenacity does for other calls (tests/llm/test_openai_compat_answers.py::test_a_failing_call_ends_before_its_deadline, tests/llm/test_openai_compat_answers.py::test_an_empty_account_has_a_grace_period, tests/llm/test_openai_compat_answers.py::test_three_read_timeouts_in_a_row_end_the_call)
- **Verification**: CONFIRMED - reproduced with a transport that always answers 503 and a patched sleep: 50 attempts and 12943 s of backoff against `MAX_CALL_SECONDS` 7200. The consecutive-timeout cap and the 402 grace are absent from the same loop by reading.
- **Problem**: `generate_stream` has its own retry loop. Its only stop test is `MAX_RETRY_ATTEMPTS`, at line 521-522, and it sleeps with `_stream_retry_backoff` (line 523). It never calls `_stop_policy` in pyutilz/llm/_retry.py, so `PYUTILZ_LLM_MAX_CALL_SECONDS` (default 7200 s), `PYUTILZ_LLM_MAX_CONSECUTIVE_TIMEOUTS` and the 402 grace (`BILLING_GRACE_SECONDS`, 300 s) do not apply to streams. The buffered `generate()` path is covered by `_stop_policy`, and the disposition CORE-4 (audits/implemented/2026-09-26/dispositions/30_core.md) describes the deadline as the per-call stop for the library, which is not true for streams.
- **Failure scenario**: A streamed call on a provider that answers 402 (or a silent route that times out) is retried up to MAX_RETRY_ATTEMPTS (50) times with waits up to 300 s each, roughly 3.8 hours, while the buffered call for the same condition stops after 300 s (402) or 3 timeouts. The module's own docstring (_retry.py:79-92) identifies this exact wait as the problem that the grace window was built to prevent. Reading only: the stream loop contains no reference to `_stop_policy`, `MAX_CALL_SECONDS` or `BILLING_GRACE_SECONDS`.
- **Suggested fix**: Route the stream-open retry decision through the same `_stop_policy` (or a shared helper that both paths call), with the elapsed time measured from the first attempt. Regression test: a streamed attempt raising a 402 HTTPStatusError with elapsed time past BILLING_GRACE_SECONDS must stop retrying.

### LLMB-7 (P2) DeepSeek wait_on_insufficient_balance=True gives up after 300 s, contrary to its docstring and to disposition PROV-19 - src/pyutilz/llm/deepseek_provider.py:138-150

- **Disposition**: RESOLVED - fixed in 5f682ce: the provider marks the 402 of a caller who wants to wait, and the stop policy lets that call wait (tests/llm/test_openai_compat_answers.py::test_deepseek_waits_for_a_top_up_as_long_as_it_takes_when_asked_to)
- **Verification**: CONFIRMED - reproduced: `_stop_policy` with a 402 at 301 s returned True, while `_handle_special_status` logs "retrying indefinitely until balance is restored".
- **Problem**: The DeepSeekProvider docstring (lines 87-89) and `_handle_special_status` say that with `wait_on_insufficient_balance=True` the call keeps retrying "until the account is topped up". The 402 response is still retryable through the shared predicate, and the shared `_stop_policy` (_retry.py:187-195) stops any call whose elapsed time reaches `BILLING_GRACE_SECONDS` (300 s) on a 402. PROV-19 is marked RESOLVED with the claim that the opt-in "restores the warn-and-wait behaviour"; after the grace change it restores only the first five minutes.
- **Failure scenario**: Reproduced by calling `_stop_policy` with a retry state whose outcome is an HTTP 402 at 301 s: it returns True ("Giving up after 301s of HTTP 402 (account out of credits)"). A DeepSeek batch built with `wait_on_insufficient_balance=True` therefore fails after five minutes of an empty balance, the opposite of the promise in its docstring.
- **Suggested fix**: Either exempt the opted-in provider from the billing grace (for example a per-call flag that `_stop_policy` reads, or the grace applied only when the flag is off), or correct the docstring and PROV-19 to state the five-minute limit. Regression test: a 402 retry state at 301 s with `wait_on_insufficient_balance=True` must not stop, and the same state without the flag must stop.

### LLMB-8 (P2) num_tokens_from_string returns a len//4 estimate for cl100k_base when tiktoken is missing, but raises for every other encoding - src/pyutilz/llm/openai_tokens.py:45-49

- **Disposition**: NOT A DEFECT - refuted by the verifier: the docstring of num_tokens_from_string documents exactly this, and token_counter logs a WARNING when tiktoken is missing
- **Verification**: REFUTED - the numbers reproduce (30 against 21), but the behaviour is the documented contract: the docstring (openai_tokens.py:36-41) says cl100k_base "degrades to a len//4 estimate when tiktoken is unavailable. Other encodings are counted directly (and require tiktoken)". The claim of "no error or warning" is false: token_counter.py logs a WARNING at import when tiktoken is missing.
- **Problem**: For `encoding_name == "cl100k_base"` the function delegates to `count_tokens`, which silently falls back to `len(text) // 4` when tiktoken is unavailable (token_counter.py:89-92). Any other encoding calls `_require_tiktoken()` and raises ImportError. The same missing dependency therefore produces an exception for one encoding and a silently wrong number for another.
- **Failure scenario**: Reproduced with tiktoken disabled: `num_tokens_from_string("hello world " * 10, "cl100k_base")` returns 30 (len//4), while the real cl100k count of the same string is 21; `num_tokens_from_string(..., "o200k_base")` raises `ImportError: tiktoken is required: pip install pyutilz[nlp]`. A budget computed from the first call is about 40% too high, with no error or warning.
- **Suggested fix**: Call `_require_tiktoken()` before delegating for cl100k_base as well, or have this wrapper check `token_counter._HAS_TIKTOKEN` and raise the same ImportError. Regression test: with tiktoken unavailable, `num_tokens_from_string(s, "cl100k_base")` must raise ImportError, the same as the other encodings.

### LLMB-9 (P3) One failed encoding lookup pins the cl100k fallback to the model name for the life of the process - src/pyutilz/llm/token_counter.py:68-73

- **Disposition**: RESOLVED - fixed in 913f2a2: only a name that tiktoken does not know is settled for good. Any other failure gives a warning and cl100k_base, or a quarter of the length, for five minutes; then the encoding is asked for again (tests/test_token_counter.py::TestAnEncodingThatCannotBeLoaded)
- **Verification**: CONFIRMED - reproduced: `encoding_for_model` raising OSError was called once for two `count_tokens` calls. Lowered to P3: the effect is a somewhat wrong estimate (cl100k instead of o200k) absorbed by the context reserve, not a wrong answer.
- **Problem**: `_encoding_for_model` catches every exception from `tiktoken.encoding_for_model(model)` (line 70, `except Exception:`) and falls back to `_DEFAULT_ENCODING`, then stores that fallback under the model's own key (line 73) in the LRU cache. Nothing logs the fallback, and the next call for the same model is a cache hit, so the correct encoding is never retried. The transient failures it swallows (the BPE file fetch, per the comment at lines 22-28) are exactly the ones that should be retried.
- **Failure scenario**: Reproduced by making the first `encoding_for_model("gpt-4o")` call raise OSError and the second succeed: `count_tokens(s, model="gpt-4o")` returns the cl100k count both times and the real lookup ran only once (`lookups 1`), with `"gpt-4o"` left in `_encoding_cache`. The count stays wrong for the rest of the process, and the token budget in base.py (fit_max_tokens_to_context) depends on it.
- **Suggested fix**: Do not cache the fallback. Catch only KeyError (unknown model, a legitimate cl100k fallback) and cache that, and let or log other exceptions (or cache the fallback with a short TTL). Regression test: after one simulated OSError, a second call for the same model must retry the lookup and use its result.

### LLMB-10 (P3) Gemini count_tokens swallows every API error at DEBUG level, the defect class of PROV-8 - src/pyutilz/llm/gemini_provider.py:622-625

- **Disposition**: RESOLVED - fixed in 913f2a2: both vendors share one rule: a refusal that waiting cannot change is raised as LLMProviderError, an outage gives the estimate with one warning for each vendor (tests/llm/test_token_counts_of_vendors.py::test_a_refusal_is_raised_as_an_error_of_the_package, tests/llm/test_token_counts_of_vendors.py::test_an_outage_is_bridged_by_an_estimate_with_one_warning). ClaudeCodeProvider.count_tokens is left for the commit about its file
- **Verification**: CONFIRMED - reproduced with a fake client raising the real `google.genai.errors.ClientError` 401: `count_tokens("hello world")` returned 2 with nothing above DEBUG.
- **Problem**: `except Exception as exc:` followed by `logger.debug("Gemini count_tokens API failed (%s); falling back to tiktoken.", exc)` and a fallback to the cl100k estimate. An auth failure, an unknown model id or a 4xx from the count endpoint produces only a DEBUG line and a silently different number. PROV-8 (audits/implemented/2026-09-26/20_providers_coverage.md:70-72) fixed this for the Anthropic provider (re-raise permanent 4xx, WARNING once for transient failures), but the same shape is still in Gemini and was not part of that disposition.
- **Failure scenario**: Reading only (not reproduced; it needs a live 401 or a bad model id). A Gemini key with a wrong or revoked credential makes every count_tokens call return the cl100k estimate, with the failure visible only at DEBUG.
- **Suggested fix**: Re-raise non-transient errors (4xx other than 408, 409, 429), and log transient fallbacks at WARNING once per process, as the Anthropic provider now does. Regression test: count_tokens with a simulated 401 must raise, not fall back.

### LLMB-11 (P3) Without httpx installed, constructing any OpenAI-compatible provider fails with a misleading AttributeError - src/pyutilz/llm/openai_compat.py:116

- **Disposition**: RESOLVED - fixed in 5f682ce: the constructor raises ImportError that names httpx and pyutilz[llm] (tests/llm/test_openai_compat_answers.py::test_without_httpx_the_error_names_the_extra)
- **Verification**: CONFIRMED - reproduced: `AttributeError: 'NoneType' object has no attribute 'AsyncClient'`.
- **Problem**: httpx is optional ("optional extra 'llm'", lines 17-20 set `httpx = None`), and `OpenAICompatibleProvider.__init__` calls `httpx.AsyncClient(...)` unguarded at line 116. Gemini has an explicit ImportError with an install hint (gemini_provider.py:181-182); the OpenAI-compatible providers do not.
- **Failure scenario**: Reproduced with `openai_compat.httpx = None`: `DeepSeekProvider(api_key="sk-test")` raises `AttributeError: 'NoneType' object has no attribute 'AsyncClient'`, which does not tell the user to install the extra. <!-- pragma: allowlist secret -->
- **Suggested fix**: In `OpenAICompatibleProvider.__init__`, raise ImportError with the install hint (as Gemini does) before using httpx. Regression test: with httpx set to None, constructing a provider raises ImportError mentioning the extra.

### LLMB-12 (P3) A NaN value in PYUTILZ_LLM_MAX_CALL_SECONDS or PYUTILZ_LLM_BILLING_GRACE_SECONDS silently disables the limit - src/pyutilz/llm/_retry.py:128-131

- **Disposition**: RESOLVED - fixed in 5f682ce: the numbers go through core.env_number, which refuses nan and inf with a warning (tests/test_env_number.py::test_a_typo_neither_breaks_the_import_nor_switches_a_limit_off)
- **Verification**: CONFIRMED - reproduced in subprocesses: both variables come out `nan` silently. Worse for the third one: `PYUTILZ_LLM_MAX_CONSECUTIVE_TIMEOUTS=nan` raises ValueError and `=inf` raises OverflowError at import, because line 138 wraps `_env_number` in `int()`.
- **Problem**: `_env_number` rejects only negative values (`if value < 0`). `float("nan")` passes both the ValueError check and the negativity check, so the deadline becomes NaN. Every comparison with NaN is False, so `elapsed >= MAX_CALL_SECONDS` never fires. The same holds for BILLING_GRACE_SECONDS at line 94, which has its own `< 0` guard at line 101 (also false for NaN).
- **Failure scenario**: Reproduced: with `PYUTILZ_LLM_MAX_CALL_SECONDS=nan`, `_env_number("PYUTILZ_LLM_MAX_CALL_SECONDS", 7200.0)` returns `nan` with no warning, so the per-call deadline is silently gone.
- **Suggested fix**: Treat non-finite values as junk: `if not math.isfinite(value) or value < 0:` with the fallback warning. Regression test: `_env_number` with "nan" and "inf" returns the default and logs a warning.

### LLMB-13 (P3) XAIProvider.generate() drops the tools, tool_choice and extra_body parameters from its signature - src/pyutilz/llm/xai_provider.py:282-292

- **Disposition**: RESOLVED - fixed in 5f682ce: generate and generate_stream take the three parameters; with live search they are named in a warning when they cannot be sent (tests/test_meta/test_provider_contract.py::test_no_override_drops_a_parameter_of_the_method_that_it_replaces, tests/llm/test_xai_provider.py::test_function_calling_works_as_with_every_other_provider)
- **Verification**: CONFIRMED - signature comparison gives exactly `['tools', 'tool_choice', 'extra_body']` missing.
- **Problem**: The base `generate()` (openai_compat.py:652-665) accepts `tools`, `tool_choice` and `extra_body`, and the OpenAI-compatible docstring promises them on every provider. The xAI override (lines 282-292) omits all three, so a caller passing `tools=` or `extra_body=` gets a TypeError, not a request (the failure is loud, not silent). Callers that rely on the uniform signature (for example generic dispatch through LLMProvider) break for xAI only.
- **Failure scenario**: Signature inspected, not called: `inspect.signature(XAIProvider.generate)` lists `prompt, system, temperature, max_tokens, json_mode, thinking, json_schema, images` only. A function-calling request through `XAIProvider` raises TypeError before any HTTP call.
- **Suggested fix**: Accept `tools`, `tool_choice` and `extra_body` in the override and forward them to `super().generate(...)` (or reject them explicitly on the live-search path, as it already does for json_mode). Regression test: `XAIProvider.generate` must accept the base keyword set.

### LLMB-14 (P3) xAI live-search path raises non-retryable LLMProviderError for every 4xx, including 402, unlike the chat path - src/pyutilz/llm/xai_provider.py:325-326

- **Disposition**: RESOLVED - fixed in 5f682ce: the search path repeats what the chat path repeats, 402 within the grace included, and refuses the rest at once (tests/llm/test_xai_provider.py::TestLiveSearch::test_both_paths_give_up_alike)
- **Verification**: CONFIRMED - reproduced with a mock transport: 402 on the live-search path raised LLMProviderError after 1 request.
- **Problem**: `_generate_with_search` raises `LLMProviderError` for `400 <= status < 500` except 429. On the chat-completions path a 402 is retryable under the billing grace (`_handle_special_status` is not overridden for xAI, and the shared predicate retries 402). The search path has no equivalent, so the same "account out of credits" condition fails at once on one path and is retried on the other.
- **Failure scenario**: Reading only (not reproduced; it needs a 402 from the Responses endpoint). With `live_search=True`, a 402 from `/responses` is raised immediately as LLMProviderError, while the same status from `/chat/completions` is retried for up to the grace window.
- **Suggested fix**: Let 402 pass to `raise_for_status()` (the shared predicate and grace then apply), or document the difference. Regression test: a 402 from the search path must be classed by `_is_retryable_http_error`, not raised as LLMProviderError.

### LLMB-15 (P3) A streamed call whose stream carries no usage block is never counted or billed in the session totals - src/pyutilz/llm/openai_compat.py:491-494

- **Disposition**: RESOLVED - fixed in 5f682ce: such a call is counted, buffered or streamed, in calls and in calls_without_usage, with one warning per provider and model; tokens are not guessed (tests/llm/test_openai_compat_answers.py::test_an_answer_without_token_counts_is_counted_as_a_call_and_reported_once)
- **Verification**: CONFIRMED - reproduced: a complete stream without a usage block left `calls` at 0. One claim is wrong: the buffered path has the same `if usage:` condition (openai_compat.py `_post_and_unwrap`), so it undercounts in the same way; the fix belongs in both.
- **Problem**: Usage is recorded only `if latest_usage is not None and not usage_recorded`. When the upstream sends no usage chunk (the request asks for it via `stream_options.include_usage`, but not every upstream honours it), `_record_usage` is never called, so `_call_count`, the token totals and the surcharge are all skipped for a call that generated tokens. The buffered path records usage whenever the field is present and does not depend on the upstream honouring a request option.
- **Failure scenario**: Reading only (not reproduced; needs an upstream that omits usage on streams). `get_session_cost()["calls"]` and the cost total under-report every such stream, with no log line.
- **Suggested fix**: Log a WARNING once per provider when a completed stream carries no usage, and record the call with estimated tokens (or count it in `_call_count`) so the session total is not silently low. Regression test: a stream ending with no usage block must increment `calls`.

### LLMB-16 (P1) A prompt containing a tokenizer special token such as `<|endoftext|>` makes the call fail with ValueError before any request - src/pyutilz/llm/token_counter.py:91

- **Disposition**: RESOLVED - fixed in 913f2a2: special tokens are encoded as the text they are, in count_tokens and in both functions of openai_tokens.py (tests/test_token_counter.py::TestAnyTextCanBeCounted::test_a_special_token_counts_as_the_text_it_is; tests/llm/test_token_budget.py::test_the_request_is_sent_with_the_prompt_as_it_is sends such a prompt through the four providers of the shared client, and test_the_budget_of_the_other_providers_takes_any_text_too covers Anthropic and Gemini)
- **Verification**: CONFIRMED - `count_tokens("explain <|endoftext|> please")` raised "Encountered text corresponding to disallowed special token '<|endoftext|>'". `DeepSeekProvider.generate(<that prompt>, max_tokens=100)` raised it with 0 POSTs sent; `AnthropicProvider.generate` raised it too. Added by the verifier.
- **Problem**: `return len(enc.encode(text))` uses tiktoken's default `disallowed_special="all"`, which raises when the text contains one of the encoding's special tokens (`<|endoftext|>`, `<|fim_prefix|>`, `<|fim_middle|>`, `<|fim_suffix|>`, `<|endofprompt|>` in cl100k_base). The function is reached from `fit_max_tokens_to_context` on every Anthropic call and on every OpenAI-compatible call with a known output budget. No disposition covers it.
- **Failure scenario**: Any prompt built from scraped pages, model output, code or documentation about language models. One such document makes its call fail on every retry, with an error that names tiktoken instead of the provider. On the Claude Code path without a usage block the count runs after the answer has arrived, so a finished answer is lost.
- **Suggested fix**: Pass `disallowed_special=()` so the text is counted as ordinary text, here and at openai_tokens.py `num_tokens_from_string` and `num_tokens_from_messages`. Regression test: `count_tokens("a <|endoftext|> b")` returns a positive number, and `generate` with that prompt sends its request.

### LLMB-17 (P2) A stream that closes early without a finish reason is returned as a complete answer - src/pyutilz/llm/openai_compat.py:495

- **Disposition**: RESOLVED - fixed in 5f682ce: a stream without [DONE] and without a finish reason raises LLMStreamInterruptedError with the text; one of the two is enough (tests/llm/test_openai_compat_stream.py::TestStreamsThatAreNoWholeAnswer::test_a_stream_that_closes_in_the_middle_is_an_error, ::test_one_of_the_two_marks_of_the_end_is_enough)
- **Verification**: CONFIRMED - a mock stream with one delta "half an ans", no `finish_reason` and no `[DONE]`: the generator ended normally with that text and `_last_finish_reason` None. Added by the verifier. <!-- codespell:ignore -->
- **Problem**: The read loop ends on `[DONE]` or on end of body and does not record which. `_raise_for_stream_finish` raises only for "error" and "length". An upstream or proxy that ends the chunked body cleanly mid-answer is therefore indistinguishable from success, although `LLMStreamInterruptedError` exists for this case.
- **Failure scenario**: A gateway restarts while the model is writing; the body ends properly at the HTTP level. The caller stores half an answer as the whole one.
- **Suggested fix**: Remember whether `[DONE]` or any `finish_reason` was seen, and raise `LLMStreamInterruptedError(partial_text=...)` when neither was. An upstream that sends a finish reason but no `[DONE]` stays accepted. Regression test: the stream above must raise, and one with `finish_reason: "stop"` and no `[DONE]` must not.

### LLMB-18 (P2) A stream with no content at all ends as a successful empty answer - src/pyutilz/llm/openai_compat.py:489

- **Disposition**: RESOLVED - fixed in 5f682ce: an ordinary completion in place of a stream is read as the answer; anything else, and a stream without text or tool call, is an error that shows how the body begins (tests/llm/test_openai_compat_stream.py::TestStreamsThatAreNoWholeAnswer::test_a_server_that_does_not_stream_is_understood, ::test_a_stream_without_any_text_is_an_error, ::test_a_page_of_html_ends_the_call_with_its_beginning)
- **Verification**: CONFIRMED - two mock responses each gave `''` and no exception: a 200 with an ordinary JSON completion body instead of SSE, and a chunk `{"error": "overloaded"}` followed by `[DONE]`. Added by the verifier.
- **Problem**: Lines that do not start with `data:` are skipped without a trace and a string-valued error is ignored (LLMB-4), so nothing distinguishes such a response from an answer. The buffered path raises "returned an empty completion" for the same outcome.
- **Failure scenario**: A proxy that ignores `stream: true` answers with a normal JSON completion: the paid answer is discarded and the caller gets an empty string.
- **Suggested fix**: After the loop, when there was no text, no tool call and no finish reason, raise `LLMProviderError` with the content type and the first characters of the body; parse a non-SSE JSON body as a buffered completion. Regression test: both bodies above must not end normally with no output.

### LLMB-19 (P2) A reply cut by the content filter is returned as a complete answer - src/pyutilz/llm/openai_compat.py:865

- **Disposition**: RESOLVED - fixed in 5f682ce: content_filter raises LLMSafetyBlockError with the text, buffered and streamed (tests/llm/test_openai_compat_answers.py::test_an_answer_means_the_same_everywhere)
- **Verification**: CONFIRMED - buffered: `{"message": {"content": "The recipe is"}, "finish_reason": "content_filter"}` returned `'The recipe is'`; the stream form did the same. No source line under src/pyutilz/llm handles the value. Added by the verifier.
- **Problem**: `_unwrap_completion` and `_raise_for_stream_finish` handle "error" and "length" only. `content_filter` is the documented value for text omitted by a filter. `LLMSafetyBlockError` exists, and Gemini and Anthropic raise for the equivalent outcome.
- **Failure scenario**: A mixed-provider run stores a truncated sentence from an OpenAI-compatible route as the answer, while the same prompt on Gemini or Anthropic raises.
- **Suggested fix**: Raise `LLMSafetyBlockError` carrying the partial text for `finish_reason == "content_filter"` in both paths. Regression test: both shapes above must raise.

### LLMB-20 (P2) `last_json_schema_applied` stays True after the call was re-issued without the schema - src/pyutilz/llm/openai_compat.py:743

- **Disposition**: RESOLVED - fixed in 5f682ce: both branches note the dropped format in one helper, which clears the flag (tests/llm/test_openai_compat_answers.py::test_the_strict_schema_does_not_count_as_applied_after_the_answer_was_asked_for_without_it)
- **Verification**: CONFIRMED - a mock that answers empty under `response_format` and `{"color":"ultraviolet"}` without it: bodies sent `[True, False]` for `response_format`, answer returned, `last_json_schema_applied` True, `last_json_mode_fallback` True. Added by the verifier.
- **Problem**: Both fallback branches (lines 727 and 743) re-issue the body without `response_format` and set only `last_json_mode_fallback`. The guide (docs/guides/llm_providers.md:26) tells callers to check `last_json_schema_applied` to learn whether the guarantee held.
- **Failure scenario**: A caller that skips enum validation when the flag is True accepts a value outside the closed enum. This is the outcome that F09 of 2026-09-02 fixed for concurrent calls.
- **Suggested fix**: Set `self._last_json_schema_applied = False` in both branches. Regression test: the scenario above must report False.

### LLMB-21 (P2) A server's Retry-After is obeyed without any limit, on buffered and streamed calls - src/pyutilz/llm/_openai_compat_http.py:164

- **Disposition**: RESOLVED - fixed in 5f682ce: a pause that would last beyond the deadline ends the call instead, and hints that are no finite number count as none (tests/llm/test_openai_compat_answers.py::test_the_pause_that_a_server_asks_for_is_kept_inside_the_deadline)
- **Verification**: CONFIRMED - with a patched sleep, a 429 with `Retry-After: 100000` slept 100000 s in `generate()` and in `generate_stream()`; `Retry-After: inf` slept `inf` in the stream. Added by the verifier.
- **Problem**: `if hint is not None and hint > delay: return hint`, and `_stream_retry_backoff` takes the same maximum. The deadline `MAX_CALL_SECONDS` is checked before the wait, never against it. The web client was clamped to 120 s for this reason (2026-09-02 02/F03), and the speech client has `MAX_RETRY_AFTER_S`.
- **Failure scenario**: A daily quota answers 429 with `Retry-After: 86400`: the call sleeps for a day while holding a semaphore slot, with one WARNING line, although the documented per-call limit is two hours.
- **Suggested fix**: When the hint would pass the call's remaining deadline, raise the 429 at once instead of sleeping; ignore non-finite hints in `parse_retry_after`. Regression test: a hint above `MAX_CALL_SECONDS` must raise without a sleep.

### LLMB-22 (P2) XAIProvider(live_search=True).generate_stream ignores live search without a warning - src/pyutilz/llm/xai_provider.py:294

- **Disposition**: RESOLVED - fixed in 5f682ce: generate_stream runs the search call and yields its answer in one piece (tests/llm/test_xai_provider.py::TestLiveSearch::test_a_stream_searches_too)
- **Verification**: CONFIRMED - with `live_search=True` the streamed request went to `/chat/completions` with the fields `messages, model, stream, stream_options, temperature`, no search tool and no log line. Added by the verifier.
- **Problem**: Only `generate()` is overridden to use the Responses API; `generate_stream` is inherited. The class docstring describes `live_search` as a property of the provider and does not exclude streaming.
- **Failure scenario**: A user streams a question about today's news with search on: the model answers from training data, `last_citations` is empty, and nothing says why.
- **Suggested fix**: Override `generate_stream` for the search case: raise NotImplementedError, or run the buffered search call and yield its text once. Regression test: `generate_stream` with `live_search=True` must not post to `/chat/completions` silently.

### LLMB-23 (P3) A stream chunk that does not parse as JSON is dropped without a log line, so its text is missing from the answer - src/pyutilz/llm/openai_compat.py:373

- **Disposition**: RESOLVED - fixed in 5f682ce: the stream is read to its end, usage included, and then raises LLMStreamInterruptedError that shows the broken chunk (tests/llm/test_openai_compat_stream.py::TestStreamsThatAreNoWholeAnswer::test_a_chunk_that_is_no_json_is_an_error_at_the_end)
- **Verification**: CONFIRMED - chunks "a ", a cut chunk holding "NOT ", then "safe": the stream returned `'a safe'` with finish reason "stop". Added by the verifier.
- **Problem**: `except _JSONDecodeError: continue` hides the loss. The final text is altered and still looks complete.
- **Failure scenario**: A proxy that splits or truncates one SSE line removes a word or a digit from the answer.
- **Suggested fix**: Log a WARNING with an excerpt, and raise `LLMStreamInterruptedError` once the stream ends with such a chunk in it. Regression test: the stream above must not return normally.

### LLMB-24 (P3) Usage that arrives with an error, or before one, is not recorded for a failed stream - src/pyutilz/llm/openai_compat.py:381

- **Disposition**: RESOLVED - fixed in 5f682ce: usage is read before the error check and recorded however the attempt ended, once (tests/llm/test_openai_compat_stream.py::TestWhatAFailedStreamHasCost::test_its_tokens_are_in_the_totals, ::test_a_growing_count_is_taken_once)
- **Verification**: CONFIRMED - a stream whose error chunk carried 1000 prompt tokens raised, and `total_prompt_tokens` stayed 0. Added by the verifier.
- **Problem**: `_raise_for_error_in_body` runs before `chunk.get("usage")` is read, and `box["latest_usage"]` is recorded only after a normal end of the loop (lines 491-494), so a usage block seen earlier in a failing stream is lost too. The buffered path records usage before it judges the finish reason.
- **Failure scenario**: Session totals under-report the calls most likely to be repeated, which are the failed ones.
- **Suggested fix**: Read usage before the error check, and record `latest_usage` in the exception branch when it is set and not yet recorded. Regression test: the stream above must leave 1000 prompt tokens in the totals.

### LLMB-25 (P3) A non-numeric PYUTILZ_TOKEN_ENCODING_CACHE_MAX_SIZE breaks the import of the token counter - src/pyutilz/llm/token_counter.py:42

- **Disposition**: RESOLVED - fixed in 5f682ce: the variable goes through core.env_number (tests/test_env_number.py::test_a_typo_neither_breaks_the_import_nor_switches_a_limit_off)
- **Verification**: CONFIRMED - with the variable set to `big`, `import pyutilz.llm.token_counter` raised `ValueError: invalid literal for int() with base 10: 'big'`. Added by the verifier.
- **Problem**: `int(os.environ.get(...))` runs at import without a guard. F40 of 2026-09-03 fixed this class in config, factory and _retry; this site was missed (LLMC-11 is another).
- **Failure scenario**: A typo in a deployment file takes down every call that counts tokens, instead of a warning and the default.
- **Suggested fix**: Parse it with the guarded helper used for the other variables and fall back to 256. Regression test: the import in a subprocess with the variable set to `big` must succeed.

## Notes for the parent

- LLMB-7 reopens PROV-19 and LLMB-10 reopens the defect class of PROV-8 for Gemini; both dispositions should be re-read before the tracker is updated.
- LLMB-6 contradicts the CORE-4 disposition's implication that `_stop_policy` governs every retry.
- Model names, prices and context windows in the provider tables were not checked against live pricing (out of scope per the task).

## Found while the findings were being fixed

### LLMB-26 (P2) A long run of one character blocks every LLM call for seconds, and a very long one ends it with an exception that nothing catches - src/pyutilz/llm/token_counter.py:91

- **Disposition**: RESOLVED - fixed in 913f2a2: runs of more than 2,000 characters are counted in parts of 2,000 (tests/test_token_counter.py::TestAnyTextCanBeCounted::test_a_million_equal_characters, tests/llm/test_token_budget.py::test_the_request_is_sent_with_the_prompt_as_it_is[*-a million spaces])
- **Verification**: CONFIRMED - measured with tiktoken 0.7.0: 100,000 equal letters, spaces, line feeds or signs take 5.6 to 6.5 seconds, a million raise pyo3_runtime.PanicException; ordinary text of a million characters takes 0.2 seconds. (added by the main session while fixing)
- **Problem**: tiktoken merges a piece in quadratic time, and an unbroken run of one kind of character is one piece. Every generate counts its prompt first, in the event loop. The panic is a BaseException, so except Exception lets it through.
- **Failure scenario**: A prompt with a page of padding, a base64 blob or a scraped line of dashes stops all concurrent calls of the process for seconds; with a million characters the call and the task die.
- **Fix**: Runs of more than 2,000 characters are counted in parts.

### LLMB-27 (P3) With tenacity before 8.3 an LLM call goes on for one whole pause after its deadline - src/pyutilz/llm/_retry.py:177

- **Disposition**: RESOLVED - fixed in 913f2a2: without upcoming_sleep the pause comes from the wait policy (tests/llm/test_llm_core_audit_20260926_retry.py: test_a_tenacity_that_plans_the_pause_later_is_asked_for_it, test_tenacity_starts_no_attempt_after_the_deadline). The new weekly job for the lowest versions runs them with tenacity 8.2.3
- **Verification**: CONFIRMED - two tests of the deadline failed with tenacity 8.2.3, which the llm extra allows (tenacity>=8.0). (added by the main session while fixing)
- **Problem**: Since 5f682ce the stop condition adds the coming pause to the time that has passed. It reads it from retry_state.upcoming_sleep, which exists since tenacity 8.3; with an older one the pause counted as 0, as it had before that commit.
- **Failure scenario**: PYUTILZ_LLM_MAX_CALL_SECONDS=60 and a pause of 60 seconds: the call sleeps past the limit and starts one more attempt.
- **Fix**: Without the attribute the pause is asked for from the wait policy itself.

### LLMB-28 (P1) With an aiohttp older than 3.10 every error of the Gemini API is an AttributeError and never repeated - src/pyutilz/llm/gemini_provider.py:190

- **Disposition**: RESOLVED - fixed in b7c3563: the SDK gets an httpx client of the provider, and one rule knows the errors of httpx and httpx2 (tests/llm/test_gemini_connection.py::test_the_call_is_repeated, tests/llm/test_gemini_connection.py::test_a_failure_that_stays_is_an_error_of_the_provider, tests/llm/test_client_errors.py::test_a_connection_that_failed_is_known_whichever_client_had_it)
- **Verification**: CONFIRMED - reproduced on this machine with google-genai 2.25.0 and aiohttp 3.9.3 against a loopback server: 400, 403, 404, 429, 503, a closed and a broken connection all gave AttributeError: module aiohttp has no attribute ClientConnectorDNSError. (added by the main session while fixing)
- **Problem**: google-genai takes aiohttp for every asynchronous call where it is installed, whatever its version, and its except clause names a class that exists since 3.10. With a newer aiohttp the SDK repeats a call by itself after a pause of up to ten seconds, and a connection that the server drops was not repeated by the provider, whose rule knew httpx only. google-genai 3 talks through httpx2 where that is installed; its errors were neither repeated nor an LLMProviderError.
- **Failure scenario**: Another package has brought an old aiohttp: a rate limit of Gemini ends the call at once, with an error that says nothing about it.
- **Fix**: The provider gives the SDK an httpx client of its own. Every release since 1.52 takes it, and then uses neither aiohttp nor httpx2.

### LLMB-29 (P3) max_concurrent above 100 has no effect on the providers of the shared client - src/pyutilz/llm/openai_compat.py:116

- **Disposition**: RESOLVED - fixed in b7c3563: the clients have no limit of their own (tests/llm/test_per_loop_client.py::test_every_call_that_the_provider_admits_has_a_connection makes 120 calls at once through the shared client, Anthropic and Gemini, against a server that answers when all have arrived)
- **Verification**: CONFIRMED - 120 calls at once against a loopback server that answers when all have arrived: 100 connections were opened. (added by the main session while fixing)
- **Problem**: httpx opens 100 connections at most unless it is told otherwise. A call that finds none free waits for one as long as for a reply and then ends with PoolTimeout, which counts as a timeout of the server.
- **Failure scenario**: max_concurrent=300 for a big job: 100 calls run, the others wait, and three of these timeouts in a row end a call that was never sent.
- **Fix**: The client has no limit of its own, because the semaphore is the limit.

### LLMB-30 (P2) With a new anthropic the details of an error are None instead of a dict - src/pyutilz/llm/_client_errors.py:41

- **Disposition**: RESOLVED - fixed in b7c3563: details is always a dict and survives pickling with what was added to it (tests/llm/test_client_errors.py::test_a_client_error_is_both, tests/llm/test_client_errors.py::test_the_error_gets_through_a_process_pool, tests/llm/test_anthropic_batches.py::TestMakingABatch::test_a_refusal_is_the_error_of_the_api)
- **Verification**: CONFIRMED - eight tests failed with anthropic 2.25.0: as_provider_error gave details=None, and exc.details['batch_ids'] = ... a TypeError in the place of the error of the API. (added by the main session while fixing)
- **Problem**: The error classes of the SDK have got an attribute details of their own, an object or None, and as_provider_error kept whatever the client had under that name. LLMProviderError.details is documented as a dict. A defect of this audit's own commit 5f682ce, in no release.
- **Failure scenario**: The API refuses a batch: generate_message_batch ends with TypeError: 'NoneType' object does not support item assignment, and a caller that reads exc.details.get('status_code') gets an AttributeError.
- **Fix**: details is always a dict: what the client has there if it is one, and the status code. The object of the SDK stays in original.details.

### LLMB-31 (P2) With google-genai 3 the provider asks another version of the Gemini API, which has no cached contents - src/pyutilz/llm/gemini_provider.py:190

- **Disposition**: RESOLVED - fixed in b7c3563: the version is named (tests/llm/test_per_loop_client.py::test_the_client_of_every_event_loop_goes_through_the_proxy, which fails for Gemini with google-genai 3.12.0 on the code before)
- **Verification**: CONFIRMED - with google-genai 3.12.0 the requests go to /v1/models/..., with 1.52.0 and 2.25.0 to /v1beta/models/.... What v1 lacks is from the page of the vendor about the versions of the API, read on 2026-12-23. The API itself was not called. (added by the main session while fixing)
- **Problem**: The provider names no version, so the SDK chooses: v1beta up to 2.x, v1 from 3.0 on. Explicit context caching exists in v1beta only, and so do the names gemini-flash-latest, gemini-flash-lite-latest and gemini-pro-latest.
- **Failure scenario**: pip installs google-genai 3.12 today: GeminiProvider(cached_content=...) and GeminiProvider(model='gemini-flash-latest') are refused, with the same code that works next to an older SDK.
- **Fix**: The client is made with api_version='v1beta', whatever the release of the SDK.

### LLMB-32 (P1) The default models of GeminiProvider and OpenAIProvider are switched off - src/pyutilz/llm/gemini_provider.py:176 and openai_provider.py:284

- **Disposition**: RESOLVED - fixed in 757a72c: new defaults, and the rows hold the day on which a model is switched off. The providers warn about it once, and a test wants default models that live for two months at least (tests/llm/test_model_tables.py::TestTheDefaultModels, tests/llm/test_model_tables.py::TestAShutdownIsAnnounced)
- **Verification**: CONFIRMED - from the deprecation pages of the two vendors, read on 2026-12-23. The APIs themselves were not called. (added by the main session while fixing)
- **Problem**: GeminiProvider() asks for gemini-3.1-flash-lite-preview, which Google switched off on 2026-05-25, and OpenAIProvider() for gpt-5-mini, which OpenAI switched off on 2026-12-11. The tests check the names only.
- **Failure scenario**: get_llm_provider('gemini') or OpenAIProvider(): every call ends with a 404, and nothing in the log says that the default is out of date.
- **Fix**: The defaults are gemini-3.5-flash-lite and gpt-6-luna. The rows of the tables carry the day on which a model is switched off, the providers warn about it once, and a test wants a default model that lives for another two months.

### LLMB-33 (P2) The table of OpenAI models lacks 15 served models and has too small a window for nine - src/pyutilz/llm/openai_provider.py:26 and :174

- **Disposition**: RESOLVED - fixed in 757a72c: one row per model for prices, limits, efforts and the last day (tests/llm/test_model_tables.py::TestTheRowsArePinned::test_openai, tests/llm/test_model_tables.py::TestWhichRowAnswersForAName)
- **Verification**: CONFIRMED - compared row by row with the pages of OpenAI, read on 2026-12-23. (added by the main session while fixing)
- **Problem**: GPT-6.2, 6.3 and 6.1 Terra have no row and count as gpt-5-mini or as their prefix. GPT-5.4, 5.5 and 5.6 have a window of 400,000 tokens instead of 1,050,000, gpt-5-pro half of its output, and gpt-5.6-sol a price that is a fifth too low.
- **Failure scenario**: A prompt of 500,000 tokens for gpt-5.5 is refused by the library although the model takes it, and a session with gpt-6.2-sol is estimated at a fraction of its bill.
- **Fix**: One row per model holds price, limits, efforts and the last day; a model that is not listed counts as the nearest one of its size, with a warning.

### LLMB-34 (P2) thinking=False lets GPT-6.2 and 6.3 think at medium effort - src/pyutilz/llm/openai_provider.py:222

- **Disposition**: RESOLVED - fixed in 757a72c: the row names the efforts, and a refusal that lists the levels is answered with the nearest of them (tests/test_openai_provider.py::TestThinkingField::test_thinking_off_asks_for_the_lowest_effort_that_the_model_takes, tests/llm/test_openai_efforts.py::TestARefusedEffort)
- **Verification**: CONFIRMED - by the page of each model, which lists the efforts that it takes, and by a server on this machine that refuses as the API does. (added by the main session while fixing)
- **Problem**: The lowest effort is looked up by the beginning of the name, and gpt-6 gives none. These models take low as the lowest: the API refuses none, and the request is repeated without the field, which means the default effort.
- **Failure scenario**: A job with thinking=False on gpt-6.2-sol pays for one refused request and then for the thinking of medium effort in every call.
- **Fix**: The efforts stand in the row of each model, the nearest one is sent, and a refusal that names the levels is answered with the nearest of those.

### LLMB-35 (P2) Gemini 4 and the routed Gemini names have wrong prices - src/pyutilz/llm/gemini_provider.py:104

- **Disposition**: RESOLVED - fixed in 757a72c: the table has the current generation, and a routed name has the row of the model that answers (tests/llm/test_model_tables.py::TestTheRowsArePinned::test_gemini, tests/llm/test_model_tables.py::TestWhichRowAnswersForAName::test_known_gemini_models)
- **Verification**: CONFIRMED - compared row by row with Google's pages about prices, models and deprecations, read on 2026-12-23. (added by the main session while fixing)
- **Problem**: The five models of the current generation have no row and are estimated at 0.25 and 1.50 dollars. gemini-2.5-pro and gemini-3.5-flash are answered by gemini-3.8-flash and gemini-3.6-flash today and keep their old rates of 1.25/10 and 1.50/9 in the table, where 0.75/3.75 is billed.
- **Failure scenario**: A session with gemini-4-hydrogen shows a fraction of its costs, and one with gemini-2.5-pro more than twice as much as is billed.
- **Fix**: The table has the five models, and a name that is answered by another model has the prices and limits of that one.

### LLMB-36 (P2) The Gemini prices that Google has announced for January 2027 are in no table - src/pyutilz/llm/gemini_provider.py:104

- **Disposition**: RESOLVED - fixed in 757a72c: a call is priced by its day (tests/llm/test_gemini_models.py::TestThePricesOfTheDay, tests/llm/test_gemini_models.py::TestASession). That Gemini 4 writes a prompt to its cache is an assumption, because the API does not report it
- **Verification**: CONFIRMED - from Google's price page, read on 2026-12-23. A comment beside the table names the day, and no code depends on it. (added by the main session while fixing)
- **Problem**: The Flash models cost twice as much from 2027-01-01 on, and tokens written to the cache of Gemini 4 cost 1.25 times the input from 2027-01-12 on.
- **Failure scenario**: Nine days after the audit every estimate for a Flash model is half of the bill.
- **Fix**: A row holds the announced price with its day, and each call is priced by the day on which it is made. The API does not report the tokens that it writes to the cache, so these are assumed from the prompt.

### LLMB-37 (P2) A request that lets the model think is cut after four minutes, paid for, and sent again - src/pyutilz/llm/_timeouts.py:59

- **Disposition**: RESOLVED - fixed in 757a72c: such a request waits for 20 minutes at least (tests/llm/test_llm_core_audit_20260926_timeouts.py::TestARequestThatLetsTheModelThink, tests/llm/test_llm_core_audit_20260926_timeouts.py::TestTheTimeoutsOnTheWire)
- **Verification**: CONFIRMED - by the timeout that reaches the client: 240 seconds for reasoning_effort=high on a model whose name does not say that it is slow. (added by the main session while fixing)
- **Problem**: The time is chosen by the name of the model and by max_tokens. Neither tells how long the model thinks before its first word, and the API is silent meanwhile.
- **Failure scenario**: thinking='high' on gpt-6-sol with a hard question: the answer takes six minutes, the client hangs up after four, and the call is billed three times before it fails.
- **Fix**: A request with an effort of medium or more, or to a model that thinks unasked, waits for at least 20 minutes, on xAI for the hour that its documentation asks for.

### LLMB-38 (P2) Gemma 4 gets a thinking budget that belongs to Gemini 2.5, a price although it is free, and four times its window - src/pyutilz/llm/_thinking.py:116

- **Disposition**: RESOLVED - fixed in 757a72c: Gemma has rows of its own (tests/llm/test_gemini_models.py::TestThePricesOfTheDay::test_gemma_costs_nothing, tests/llm/test_gemini_models.py::TestTheThinkingThatGoesOut::test_the_nearest_that_the_model_takes)
- **Verification**: CONFIRMED - by Google's pages about Gemma in the Gemini API, read on 2026-12-23, and by the request that goes out. (added by the main session while fixing)
- **Problem**: Whether a model takes a level is read from a name that begins with gemini-<number>, and a model without a row has the default price and a window of 1,048,576 tokens instead of 262,144.
- **Failure scenario**: GeminiProvider(model='gemma-4-31b-it').generate(..., thinking=False) sends thinking_budget=0, which the model does not know, and the session cost names dollars that nobody bills.
- **Fix**: Gemma has rows of its own with its two levels, no price and its window.

### LLMB-39 (P2) An unknown or retired Grok is estimated at a fraction of its price, with a window of two million tokens - src/pyutilz/llm/xai_provider.py:48 and :175

- **Disposition**: RESOLVED - fixed in 757a72c: aliases and retired names have the row of the model that answers, and an unknown Grok that of the flagship (tests/llm/test_model_tables.py::TestWhichRowAnswersForAName::test_known_xai_models, tests/llm/test_model_tables.py::TestWhichRowAnswersForAName::test_the_row_for_an_unknown_grok)
- **Verification**: CONFIRMED - by xAI's pages about its models and the retired names, read on 2026-12-23. (added by the main session while fixing)
- **Problem**: The default price and window are those of the fast models, which have been answered by grok-4.3 since 2026-05-15. They count for grok-4.7-latest, for grok-code-fast-1 and for every model that comes later.
- **Failure scenario**: A prompt of 900,000 tokens for grok-4.7-latest passes the check of the library and is refused by the API, whose window has 500,000. A session with a fast name shows 0.20/0.50 dollars where 1.25/2.50 is billed.
- **Fix**: The table has one row for each served model, an alias and a retired name have the row of the model that answers them, and an unknown one counts as the current flagship.

### LLMB-40 (P3) max_output_tokens of XAIProvider says 30,000, and xAI has no such limit - src/pyutilz/llm/xai_provider.py:24

- **Disposition**: RESOLVED - fixed in 757a72c: the property is None (tests/test_llm_providers.py::TestMaxOutputTokens::test_xai_max_tokens)
- **Verification**: CONFIRMED - by xAI's page about its models, which says that there is no limit of the text output. (added by the main session while fixing)
- **Problem**: The number stands beside each of the 21 names, without a source.
- **Failure scenario**: A caller that sizes its request by the property cuts long answers at a quarter of what the API gives by itself.
- **Fix**: The property is None, which means that no limit is known.

### LLMB-41 (P3) tools= with gpt-6-sol and gpt-6-luna is refused unless thinking is switched off as well - src/pyutilz/llm/openai_provider.py:328

- **Disposition**: RESOLVED - fixed in 757a72c: the effort none goes along with tools for these two models (tests/llm/test_openai_efforts.py::TestWhatGoesOut::test_tools_go_to_luna_without_reasoning, tests/test_openai_provider.py::TestRequestBody::test_tools_switch_off_the_reasoning_of_a_model_that_takes_them_only_without)
- **Verification**: CONFIRMED - by OpenAI's page about GPT-6, read on 2026-12-23: these two take tools on chat/completions only with reasoning_effort none. (added by the main session while fixing)
- **Problem**: The request goes out without the effort, so the model would think, and the API refuses the combination.
- **Failure scenario**: OpenAIProvider(model='gpt-6-luna').generate(q, tools=[...]) fails with a 400.
- **Fix**: The effort none is sent along with tools for these two models, unless the caller names an effort.

### LLMB-42 (P3) A temperature given together with thinking=False is dropped although the model takes it - src/pyutilz/llm/openai_provider.py:339

- **Disposition**: RESOLVED - fixed in 757a72c: a request without reasoning keeps its temperature (tests/llm/test_openai_efforts.py::TestWhatGoesOut::test_a_temperature_goes_out_only_without_reasoning)
- **Verification**: CONFIRMED - by OpenAI's page about reasoning models, read on 2026-12-23, and by the request that goes out. (added by the main session while fixing)
- **Problem**: The temperature is left out for every reasoning model, whatever the effort. With the effort none it is a parameter like any other.
- **Failure scenario**: generate(q, thinking=False, temperature=0.0) on gpt-5.6 answers at temperature 1, without a word about it.
- **Fix**: The temperature stays in a request whose effort is none.

### LLMB-43 (P3) The limit of ten seconds for a connection never applies - src/pyutilz/llm/openai_compat.py:344 and :775

- **Disposition**: RESOLVED - fixed in 757a72c: every request names both limits (tests/llm/test_llm_core_audit_20260926_timeouts.py::TestTheTimeoutsOnTheWire::test_each_provider)
- **Verification**: CONFIRMED - by the timeouts that reach the transport of httpx: connect was as long as read. (added by the main session while fixing)
- **Problem**: The client is made with connect=10, and each request hands over a plain number, which replaces all four limits.
- **Failure scenario**: The address of the API cannot be reached: the attempt lasts 20 minutes or more instead of 10 seconds before the next one begins.
- **Fix**: Each request names the limit for the connection too.

### LLMB-44 (P3) A refused reasoning_effort is not repaired when OpenAI names the field beside the message - src/pyutilz/llm/openai_provider.py:352

- **Disposition**: RESOLVED - fixed in 757a72c: the text of an error names the field that it is about (tests/llm/test_openai_efforts.py::TestARefusedEffort, tests/llm/test_openai_efforts.py::test_the_field_that_an_error_is_about_is_in_its_text)
- **Verification**: CONFIRMED - with a server on this machine that answers with the param of the error object; the shape is from OpenAI's reference. (added by the main session while fixing)
- **Problem**: The repair of a buffered call sees the message of the error only, and looks for the name of the field in it.
- **Failure scenario**: The API answers "Unsupported value: 'xhigh' is not supported with this model" with param=reasoning_effort: the call fails, while the same one with stream=True is repaired.
- **Fix**: The text of the error carries the name of the field.

### LLMB-45 (P3) gemini-flash-latest is priced by its name, and not as the model that answered - src/pyutilz/llm/gemini_provider.py:254

- **Disposition**: RESOLVED - fixed in 757a72c: the model that answered has the word (tests/llm/test_gemini_models.py::TestTheModelThatAnswered)
- **Verification**: CONFIRMED - by reading; the answer of the API names the model in model_version, and nothing read it. (added by the main session while fixing)
- **Problem**: A name that points to the current model has no row, so it is estimated at the default of 0.25/1.50 dollars.
- **Failure scenario**: A session with gemini-flash-latest shows a third of what is billed, and nobody learns which model it was.
- **Fix**: The prices of the model that answered count, and the log names it once.

### LLMB-46 (P3) A Grok that reasons is cut after 20 minutes, and xAI asks for an hour - src/pyutilz/llm/xai_provider.py:202

- **Disposition**: RESOLVED - fixed in 757a72c: a request to a model that reasons waits for an hour (tests/llm/test_llm_core_audit_20260926_timeouts.py::TestTheTimeoutsOnTheWire::test_each_provider, tests/llm/test_llm_core_audit_20260926_timeouts.py::TestTheTimeoutsOnTheWire::test_a_live_search_of_xai)
- **Verification**: CONFIRMED - by xAI's page about reasoning, read on 2026-12-23, which sets a timeout of 3600 seconds in its examples. (added by the main session while fixing)
- **Problem**: The names of some models give 1200 seconds, and those of the newest give 240.
- **Failure scenario**: grok-4.7 with effort high on a long task: the client hangs up while the model works, and the answer is billed again.
- **Fix**: Every request to a model that reasons waits for an hour.

### LLMB-47 (P3) thinking= does not reach the retired fast names of Grok - src/pyutilz/llm/xai_provider.py:127

- **Disposition**: RESOLVED - fixed in 757a72c: the retired names have the efforts of the model that answers them (tests/llm/test_providers_coverage_20260926_xai_provider.py::TestProv21XaiEffortAndTier::test_effort)
- **Verification**: CONFIRMED - by xAI's page about the retired names, read on 2026-12-23: grok-4.3 answers them, with an effort that the request may name. (added by the main session while fixing)
- **Problem**: The names are missing in the table of efforts, so the option is left out without a word.
- **Failure scenario**: XAIProvider(model='grok-4-1-fast-reasoning').generate(q, thinking='high') thinks at low effort.
- **Fix**: The row of these names has the efforts of the model that answers.

### LLMB-48 (P2) GeminiProvider asks Vertex AI for version v1beta, which does not exist there - src/pyutilz/llm/gemini_provider.py:229

- **Disposition**: RESOLVED - fixed in f74def9: with Vertex AI the version is left to the SDK (tests/llm/test_gemini_connection.py::test_the_version_of_the_api)
- **Verification**: CONFIRMED - a second agent tried to refute it and could not. Ran with google-genai 3.12.0 and 1.52.0 (answer/gem_vertex.py), printing the address the SDK builds. New: `https://aiplatform.googleapis.com/v1beta/publishers/google/models/gemini-3.8-flash:generateContent`; old code: `.../v1beta1/publishers/...`. SDK source: for Vertex it sets 'v1beta1' (1.52 _api_client.py about line 680), and in 3.12 it maps even GOOGLE_GENAI_API_VERSION=beta to 'v1beta1' for Vertex (about lines 1308-1313). Not tried against the real endpoint, since no network was allowed; that v1beta is refused there follows from the SDK source, not from a live 404. (from the review of commit b7c3563, the rewritten Claude provider)
- **Failure scenario**: GOOGLE_GENAI_USE_VERTEXAI=true is set (with google-genai 3.x also GOOGLE_GENAI_USE_ENTERPRISE=true) and the key is one for Vertex express mode. The SDK then talks to aiplatform.googleapis.com, and the pinned api_version replaces its v1beta1. Every generate and count_tokens goes to an address that Vertex does not serve. Before the change these calls went to v1beta1.
- **Fix**: Pin v1beta only for the Gemini Developer API. For example, make the client without api_version when Vertex is switched on (client.vertexai), or pass v1beta1 there. Otherwise pass vertexai=False explicitly and say so in the changelog.

### LLMB-49 (P3) provider._close() fails for a Gemini client that the caller assigned - src/pyutilz/llm/gemini_provider.py:89

- **Disposition**: RESOLVED - fixed in f74def9: a client without that attribute is closed like any other (tests/llm/test_gemini_connection.py::test_a_client_that_the_caller_has_assigned_can_be_closed)
- **Verification**: CONFIRMED - a second agent tried to refute it and could not. Ran with google-genai 3.12.0 and 1.52.0 (answer/gem2.py, gem3.py): `_close fails: AttributeError 'Client' object has no attribute 'given_http_client'`. The old code with both SDKs: `_close: fine`. The two closing calls before that line have already run, so no connection leaks. (from the review of commit b7c3563, the rewritten Claude provider)
- **Failure scenario**: A caller sets provider.client = genai.Client(...), which the docstring of PerLoopHTTPClient describes as the caller's choice (for example to use Vertex with a project). _close_sdk_client then reads client.given_http_client, which only clients made by _new_client have. `await provider._close()` raises AttributeError, and the factory logs at exit "Provider close error during shutdown: 'Client' object has no attribute 'given_http_client'". New with this change.
- **Fix**: `http_client = getattr(client, "given_http_client", None)` and close it only when it is there.

### LLMB-50 (P3) The pause that Gemini asks for in the body (RetryInfo.retryDelay) is ignored - src/pyutilz/llm/gemini_provider.py:62

- **Disposition**: RESOLVED - fixed in f74def9: the pause in the body counts where the headers name none (tests/llm/test_gemini_connection.py::test_the_pause_that_google_asks_for_in_the_body_is_kept, tests/llm/test_gemini_connection.py::test_a_pause_that_is_longer_than_a_call_may_take_ends_the_call, tests/llm/test_llm_core_audit_20260926_retry.py::TestRequestedPause)
- **Verification**: CONFIRMED - a second agent tried to refute it and could not. Ran with google-genai 3.12.0 and 1.52.0, new and old code alike (answer/gem4.py): `429 with retryDelay 13s ... pauses [5.0]`; `429 for the day, retryDelay 18000s, for good ... requests: 31 ... waited 7114 s`; `429 with retry-after: 18000 ... requests: 1`. The body of the reply is available as exc.details of the SDK error. (from the review of commit b7c3563, the rewritten Claude provider)
- **Failure scenario**: A 429 RESOURCE_EXHAUSTED carries "retryDelay": "13s" in error.details and no retry-after header. The provider asks again after 5 s and runs into the limit again. With a used-up daily quota and a retryDelay of five hours (a value that the docstring of _is_retryable_genai_error reports from the live API) it sends 31 requests over two hours before it fails, whereas the same pause in a header ends the call at once. Older than this change; the docstring of parse_retry_after counts Gemini among those that send the header.
- **Fix**: Let requested_pause also read a google.rpc.RetryInfo entry (retryDelay as "<seconds>s") out of the details of a Google APIError. The existing deadline rule then ends hopeless calls at once.

### LLMB-51 (P3) A 200 from Gemini whose body is not JSON leaves as a bare JSONDecodeError and is not repeated - src/pyutilz/llm/gemini_provider.py:82

- **Disposition**: RESOLVED - fixed in f74def9: it counts as an outage, is asked for again, and the last error shows how the body begins (tests/llm/test_gemini_connection.py::test_the_call_is_repeated, tests/llm/test_gemini_connection.py::test_a_failure_that_stays_is_an_error_of_the_provider)
- **Verification**: CONFIRMED - a second agent tried to refute it and could not. Ran with google-genai 3.12.0 and 1.52.0, new and old code (answer/gem4.py): `200 with an HTML page: JSONDecodeError('Expecting value: line 1 column 1 (char 0)') provider_error=False, requests: 1`; the same for a cut JSON, each time with a good second reply waiting. (from the review of commit b7c3563, the rewritten Claude provider)
- **Failure scenario**: A proxy answers with an HTML page and status 200, or the JSON arrives cut although the transfer ended regularly. generate() raises json.JSONDecodeError. It is no LLMProviderError, so `except LLMProviderError` misses it, and there is no second attempt. The OpenAI-compatible providers raise LLMUnparseableResponseError for this and repeat it, and that class documents the case as a transient fault. Older than this change.
- **Fix**: Catch json.JSONDecodeError around the SDK call in generate, raise LLMUnparseableResponseError from it, and accept that class in _may_pass.

### LLMB-52 (P3) Gemini does not follow the shared rule for statuses: 408, 409 and 425 are not repeated, 501 and 505 are repeated for two hours - src/pyutilz/llm/gemini_provider.py:59

- **Disposition**: RESOLVED - fixed in f74def9: the rule is the shared one, but for a quota of zero, which no pause fills (tests/llm/test_gemini_connection.py::test_a_status_means_what_it_means_for_every_other_provider)
- **Verification**: CONFIRMED - a second agent tried to refute it and could not. Ran with google-genai 3.12.0 and 1.52.0 (answer/gem5.py), comparing with status_is_transient: `408 Gemini repeats: False | the rule of the other providers: True <-- differs`, the same for 409 and 425; `501 Gemini repeats: True | the rule of the other providers: False <-- differs`, the same for 505. Google's own SDK has 408 in _RETRY_HTTP_STATUS_CODES (3.12 _api_client.py, about line 787) and neither 501 nor 505. (from the review of commit b7c3563, the rewritten Claude provider)
- **Failure scenario**: A 408 (request timeout) from Google's front end fails the call at once, while the other providers repeat it. A 501 UNIMPLEMENTED, which stays what it is, is repeated under the normal policy until its limits end the call. Older than this change, but the new may_pass for Anthropic calls the rule "the one of all providers".
- **Fix**: In _is_retryable_genai_error use status_is_transient(exc.code) for ClientError and ServerError and keep the exception for `limit: 0`. Decide on 402 separately, since the shared rule repeats it with a grace.

### LLMB-53 (P3) A server that says x-should-retry: false is asked again - src/pyutilz/llm/_anthropic_answer.py:152

- **Disposition**: RESOLVED - fixed in f74def9: no provider asks again when the server says so (tests/llm/test_openai_compat_answers.py::test_a_server_that_asks_not_to_be_asked_again_is_not, tests/llm/test_anthropic_answer.py::test_a_server_that_asks_not_to_be_asked_again_is_not)
- **Verification**: CONFIRMED - a second agent tried to refute it and could not. Ran with anthropic 2.25.0 and 0.41.0 (answer/cases2.py): 529 with x-should-retry: false, then a good answer: result 'second', requests 2, pauses [5.0]. SDK source, _should_retry in _base_client.py (2.25.0 line 1043, 0.41.0 line 714): "If the server explicitly says whether or not to retry, obey." The bundled vendor documentation does not mention the header, so when the API sends it is not known to me. (from the review of commit b7c3563, the rewritten Claude provider)
- **Failure scenario**: The API or a gateway answers 429 or 529 with the header x-should-retry: false. The SDK would stop there. The provider has switched the SDK's repeats off (max_retries=0) and repeats by the status alone, up to 50 attempts or two hours. Older than this change.
- **Fix**: In may_pass return False when `exc.response.headers.get("x-should-retry") == "false"`.

### LLMB-54 (P3) An empty reply of Gemini is reported as a block by the safety filter and not repeated - src/pyutilz/llm/gemini_provider.py:558

- **Disposition**: RESOLVED - fixed in f74def9: a reply with nothing in it counts as an outage, and a prompt that is blocked still as blocked (tests/llm/test_gemini_connection.py::test_the_call_is_repeated, tests/llm/test_gemini_connection.py::test_a_prompt_that_is_blocked_is_not_an_empty_reply)
- **Verification**: CONFIRMED - run with both generations of the SDK: a 200 with an empty body raises LLMSafetyBlockError, although the next reply is a good one. (from the review of commit b7c3563, the rewritten Claude provider)
- **Problem**: The code takes every response without a text for a blocked one, also when it has no candidates, no feedback on the prompt and no token counts.
- **Failure scenario**: A proxy drops the body of a reply: the caller files the prompt under "refused" and never sends it again.
- **Fix**: Such a reply counts as an outage and is asked for again.

### LLMB-55 (P3) A key with a letter outside ASCII ends in a bare UnicodeEncodeError - src/pyutilz/llm/config.py:143

- **Disposition**: RESOLVED - fixed in f74def9: the key is checked where it is resolved (tests/test_llm_config.py::TestResolveApiKey::test_a_key_that_no_header_can_hold_is_refused_and_not_shown, tests/test_llm_config.py::TestResolveApiKey::test_every_client_looks_at_its_key)
- **Verification**: CONFIRMED - run: raised by the constructor of the OpenAI-compatible providers and by generate() of Gemini and Anthropic. (from the review of commit b7c3563, the rewritten Claude provider)
- **Problem**: Nothing looks at the key before an HTTP header is made of it.
- **Failure scenario**: A key copied out of a document carries a typographic apostrophe: the error is no LLMProviderError and does not say that the key is the reason.
- **Fix**: The key is checked where it is resolved, and the error says what is wrong without showing it.

### LLMB-56 (P3) The error that OpenRouter puts into a choice is not read - src/pyutilz/llm/_openai_compat_http.py:150

- **Disposition**: RESOLVED - fixed in d4062f1: the error of the first choice is read like that of the body (tests/llm/test_openai_compat_answers.py::test_an_error_inside_the_choice_says_why_the_answer_broke_off)
- **Verification**: CONFIRMED - by OpenRouter's description of the API: a choice can have an error with code and message beside its message. (added by the main session while fixing)
- **Problem**: Only the error at the top of the body is read. With an error in the choice the call ended with finish_reason='error' and without the reason, or as an empty answer.
- **Failure scenario**: The upstream runs out of memory in the middle of an answer. The log says that the response ended with 'error' and nothing else.
- **Fix**: The error of the first choice is read like the one of the body. Regression test: the message of the upstream is in the exception.
