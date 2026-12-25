# Domain audit: OpenRouter side of src/pyutilz/llm (LLMC)

## Summary

Scope: `src/pyutilz/llm/openrouter_provider/` (all 9 modules), `openrouter_speech.py`, `openrouter_decisions.py`, `openrouter_batch.py`. Commit 10d19e9, git master, read-only.

- **Read in full:** every file in scope: `openrouter_provider/__init__.py`, `_accounting.py`, `_catalogue.py`, `_endpoint_prices.py`, `_endpoints.py`, `_health.py`, `_provider.py`, `_request.py`, `_route.py`, plus `openrouter_speech.py` (842 lines), `openrouter_decisions.py` (507 lines) and `openrouter_batch.py` (470 lines).
- **Read for context:** `CLAUDE.md`; `audits/implemented/2026-09-26/dispositions/10_openrouter.md` (OR-1 to OR-20, all RESOLVED); grep of `audits/implemented` for speech, decisions, batch and catalogue items. No open OR-series item was found to be unfixed in the current code, so no regression-of-fix finding is raised.
- **Reproduced with a scratch script** (`D:/Temp/AppData/Local/Temp/claude/s/422006088583/scratchpad/LLMC/repro.py`, one python process, PYUTILZ_KERNEL_CACHE_DIR set): LLMC-1, LLMC-2, LLMC-3, LLMC-5, LLMC-6, LLMC-8 (exclude case). Other findings are "not reproduced, by reading".
- **Checked and found clean:** route fingerprint coverage (`_route.py`, every `__init__` kwarg is in the fingerprint or the excluded list); per-served-model cost estimate and cache-write carve-out (`_accounting.py`); usage accumulation that never erases per-call fields (`_provider.py` `_track_provider_specific_usage`); reasoning-mandatory repair path; speech cancellation, retry budget, Retry-After parsing and single-flight catalogue fetch; batch submit idempotence marker and resume hash check (`run()`, `submit()`); decisions answer shapes against the documented live shapes.
- **Counts by severity:** P0 0, P1 0, P2 10, P3 18. Total 28 findings (including refuted).
- **Verification:** every finding was re-checked against the code, its callers and its tests, most with offline repro scripts (26 CONFIRMED, 2 PLAUSIBLE, 0 REFUTED). Findings LLMC-15 to LLMC-28 were added by the verifier. Severities in the headings and the counts above are the verified ones.

## Findings

### LLMC-1 (P2) Catalogue refresh failure after TTL discards the stale catalogue, so pricing and limits vanish for a whole outage - src/pyutilz/llm/openrouter_provider/_catalogue.py:98
- **Disposition**: RESOLVED - fixed in d4062f1: the catalogue stays in use until there is a new one, and after a failed request there is a pause of 5 seconds that doubles with every further failure, up to an hour (tests/llm/test_openrouter_catalogue_outages.py::TestAnOutage::test_later_leaves_the_catalogue_that_is_there, tests/llm/test_openrouter_catalogue_outages.py::TestAnOutage::test_at_the_start_costs_one_request_per_pause)
- **Verification**: CONFIRMED - reproduced: `{}` returned and pricing None while the old snapshot was still held. No test pins the empty answer for the stale case (the pinned failures start from an empty cache). The warning text ("will return 0 for this call") must change with the fix.
- **Problem**: When the TTL has expired and the `/models` refetch fails, `_fetch_models_catalogue` returns an empty dict. The previous good snapshot is still held in `_MODELS_CATALOGUE`, but the failure branch does not return it:
  ```
  except Exception as exc:
      logger.warning(...)
      return {}  # do NOT cache failure — retry on next call
  ```
  The event-loop branch (lines 78-83) does serve the stale snapshot, so the two call paths disagree. Each off-loop call also re-issues a blocking `httpx.get(timeout=10)` while holding `_MODELS_LOCK`, so during an outage every pricing call from a worker thread waits up to 10 s, one after another.
- **Failure scenario**: A long-running process has a good catalogue. After 300 s the TTL expires and `/models` is down. `_fetch_models_catalogue()` returns `{}`, `_per_token_cost_pair_or_none` returns None, `get_session_cost()` reports `total_cost_usd` None, and `_resolve_model_limits` returns `(None, None)`. Reproduced: with `_MODELS_CATALOGUE` set to one priced model, `_MODELS_CATALOGUE_FETCHED_AT` set 10000 s in the past and `httpx.get` raising, the call returned `{}` (`catalogue after TTL + outage: {}`) while `bool(_MODELS_CATALOGUE)` stayed True (`cached still: True`), and `_per_token_cost_pair_or_none("m/x")` returned `None`.
- **Suggested fix**: On failure, return the stale snapshot when one exists (matching the event-loop branch), keep the failure uncached, and back off after a failed refetch (as the speech catalogue does with `_CATALOGUE_FAILURE_BACKOFF_S`) so one outage costs one fetch per minute, not one 10 s block per call. Regression test: set a stale catalogue, make `httpx.get` raise, assert the stale data is returned and the fetch is not repeated within the backoff window.

### LLMC-2 (P3) Uptime payload reported as 0-100 percent is read as fractions when every value is at most 1.0 - src/pyutilz/llm/openrouter_provider/_health.py:220 and :189-191
- **Disposition**: RESOLVED - fixed in d4062f1: uptimes are always read as percentages, as OpenRouter's API reference says (tests/llm/test_openrouter_model_list.py::TestTheUptime::test_is_a_percentage_however_small). The older tests that read them as fractions are changed
- **Verification**: PLAUSIBLE - reproduced for the function (0.8 stays 0.8), but the premise is narrow: every window of every endpoint of the model must be at or below 1 percent. The fraction reading of such payloads is a deliberate, tested choice (tests/llm/test_openrouter_provider.py:701-710). Whether live payloads of that shape occur was not checked.
- **Problem**: `_uptime_payload_is_percentage` (lines 137-154) decides the shape only from values above 1.0. A payload where every uptime field is 0.0 to 1.0 is therefore treated as fractions. A value of 0.8 that really means 0.8 percent is then read as 80 percent. The per-payload decision fixed the 1-percent-read-as-100 case, but not this one.
  ```
  is_percentage = _uptime_payload_is_percentage(endpoints)
  ...
  "uptime_30m": _normalize_uptime(e.get("uptime_last_30m"), is_percentage),
  ...
  return v / 100.0   # line 191, only when is_percentage
  ```
- **Failure scenario**: Reproduced: `_summarize_endpoints([{"uptime_last_30m": 0.8}])["best_uptime_30m"]` returns `0.8`. The correct fraction is 0.008. A nearly dead route therefore passes any `min_uptime` at or below 0.8, for example `list_openrouter_models(min_uptime=0.5)` or `is_model_healthy(min_uptime=0.79)`, and sorts above real 0.1 to 0.8 percent routes under `sort_by="uptime"`.
- **Suggested fix**: Decide the shape from the catalogue or endpoint schema rather than the values, or decide from the field name and the documented range. At minimum, document that a payload with no value above 1.0 is assumed to be fractions and cannot be distinguished. Regression test: a payload of `{"uptime_last_30m": 0.8}` must not report 0.8 as a fraction when the API is known to return percentages.

### LLMC-3 (P3) An endpoint or model with no price is read as free by the price filters, although the docstring promises infinity - src/pyutilz/llm/openrouter_provider/_health.py:413
- **Disposition**: RESOLVED - fixed in d4062f1: an unknown price is under no limit and comes last (tests/llm/test_openrouter_model_list.py::TestALimitForThePrice::test_lets_no_model_through_whose_price_is_unknown, tests/llm/test_openrouter_model_list.py::TestTheOrder::test_puts_what_is_not_known_last)
- **Verification**: CONFIRMED - reproduced: 0.0 against a docstring that says infinity. Lowered to P3: catalogue rows normally carry a price. The fix breaks two tests that pin the opposite, `test_a_missing_price_reads_as_zero` and `test_an_empty_price_string_reads_as_zero` (tests/llm/test_openrouter_health_survivors_more.py:187-191); they must be rewritten with it. `_metric_raw` has the same default.
- **Problem**: `_price_per_1m` defaults a missing pricing key to `"0"`, so an unpriced model becomes 0.0 and passes `max_input_per_1m` / `max_output_per_1m` in `list_openrouter_models` (lines 618-622). The docstring at lines 404-407 says the function returns "infinity if the pricing field is missing/unparsable".
  ```
  return float((r.get("pricing") or {}).get(pricing_key, "0") or "0") * 1_000_000
  ```
- **Failure scenario**: Reproduced: `_price_per_1m({"id": "x"}, "prompt")` returns `0.0`, while the docstring promises `inf`. A catalogue row with no pricing block passes `max_input_per_1m=1.0`, so a cost-capped selection returns a model whose price is unknown. This is the "or default eats the absent value" class that the 2026-09-03 F37 fix addressed for the cost paths but not for this filter.
- **Suggested fix**: Read the key with `get(pricing_key)` and return `float("inf")` when it is None or empty, as the docstring says, so an unpriced row is excluded by a price cap. Regression test: `_price_per_1m({"id": "x"}, "prompt") == float("inf")`, and `list_openrouter_models(max_input_per_1m=1.0)` drops a row with no pricing.

### LLMC-4 (P3) Decisions client retries a POST that may already have been billed, and the billed attempt is never accounted - src/pyutilz/llm/openrouter_decisions.py:485-489 (retry set at :54, :360-364)
- **Disposition**: RESOLVED - fixed in d4062f1: possibly_billed_attempts counts every attempt whose answer was lost, and the docstring of total_cost_usd says that they are not in it (tests/llm/test_openrouter_decisions_answers.py::TestAnAttemptWhoseAnswerIsLost)
- **Verification**: CONFIRMED - reproduced: ReadTimeout, then 504, then 200 gave 3 POSTs, `calls` 1, `total_cost_usd` 0.01, `unreported_cost_calls` 0. Lowered to P3: the class docstring limits the total to REPORTED cost and to successful calls, so the gap is a missing counter, not a wrong one.
- **Problem**: `decide()` and `adecide()` retry the whole `POST /decisions` on transport errors (`httpx.TransportError`, which includes ReadTimeout) and on 408, 429, 500, 502, 503, 504, 524 and 529 (lines 54, 360-364, 485-489). A read timeout or a 5xx gateway error can arrive after the upstream has generated and billed the answer. `total_cost_usd` (`_account`, lines 462-471) adds only the cost of the final successful attempt, and no counter records the billed-but-failed attempts. The speech client handles the same situation with `possibly_billed_attempts` (`openrouter_speech.py:375-381`, `_send` at :800-802). The decisions client has no equivalent.
  ```
  for attempt in Retrying(**self._retry_kwargs):
      with attempt:
          t0 = time.perf_counter()
          result = _result_of(self._client.post("/decisions", json=payload), questions, t0)
  return self._account(result)
  ```
- **Failure scenario** (not reproduced, by reading): a 504 after a billed generation is retried up to `DEFAULT_MAX_ATTEMPTS` = 5 times. Each retry that succeeds reports only its own `usage.cost`. The client's `total_cost_usd` and `unreported_cost_calls` therefore undercount the real bill, which is the reconciliation gap the class docstring says the client is meant to prevent ("so a missing bill never reads as a free one").
- **Suggested fix**: Count each failed attempt that reached the server (a response with status or a read or write timeout after the send) in a `possibly_billed_attempts` counter, mirroring the speech accounting, and document that `total_cost_usd` excludes them. Regression test: a mock transport that times out once and then succeeds must increment the possibly-billed counter and still return the successful answer.

### LLMC-5 (P2) An empty-string completion is reported as ok, so a silent empty answer passes the batch success check - src/pyutilz/llm/openrouter_batch.py:243-244 (ok property at :107-110)
- **Disposition**: RESOLVED - fixed in d4062f1: a blank text is an error with the finish reason in it (tests/llm/test_openrouter_batch_jobs.py::TestAResult::test_without_a_text_is_not_ok)
- **Verification**: CONFIRMED - reproduced: `ok True, text '', error None`. A sibling (finish_reason "error") is LLMC-16.
- **Problem**: `parse_result_item` only treats `None` as an empty completion. An empty string with `finish_reason` of `stop` (or anything not `length`) produces `text == ""`, no error, and `ok == True`.
  ```
  res.text = _text_of(msg.get("content"))
  ...
  if res.text is None:
      res.error = f"empty content (finish_reason={res.finish_reason})"
  ```
  and `ok` is `self.error is None and self.text is not None and not self.truncated`.
- **Failure scenario**: Reproduced: a `results` item with `"content": ""` and `finish_reason: "stop"` gives `ok True`, `text ''`, `error None`. A caller that checks `ok` and then parses JSON from `text` gets a parse failure on an answer the batch reported as successful. Reasoning-model responses that spend all output on reasoning are a plausible source of empty content.
- **Suggested fix**: Treat an empty or whitespace-only `text` as an error, `empty content (finish_reason=...)`, in the same way as `None`, and make `ok` require a non-empty text. Regression test: parametrise content over `None`, `""` and `"   "` with finish reasons `stop` and `length`, and assert `ok is False` for all of them.

### LLMC-6 (P3) A NaN or infinite catalogue price becomes the call's cost and poisons the running speech total - src/pyutilz/llm/openrouter_speech.py:598 (used at :812, recorded at :351)
- **Disposition**: RESOLVED - fixed in d4062f1: one helper reads every listed price, and what is no finite number from zero up is unknown (tests/llm/test_openrouter_speech_prices.py::test_what_is_no_price_leaves_the_cost_of_the_session_alone, tests/llm/test_openrouter_prices.py::TestAListedPrice::test_that_is_unknown_and_not_zero)
- **Verification**: CONFIRMED - reproduced: one call against a catalogue price of "nan" left `accounting.cost_usd` nan. Lowered to P3: no such price has been seen from OpenRouter. The realistic bad value is the negative placeholder, LLMC-15; one finiteness-and-sign check fixes both.
- **Problem**: `price_per_char` returns `float(raw)` for any numeric string. Python's `float()` accepts `"nan"`, `"inf"` and `"-inf"`, and the speech catalogue is an external JSON source. The returned rate is multiplied by the character count in `_finish` and added to `cost_usd` with no finiteness check. `SpeechAccounting.cost_usd` is then NaN for the rest of the run, and any cap written as `cost_usd > cap` never trips.
  ```
  try:
      return float(raw)
  except (TypeError, ValueError):
  ```
- **Failure scenario**: Reproduced: with a catalogue entry `{"pricing": {"prompt": "nan"}}`, `price_per_char("m/x")` returns `nan`, and recording a result with that cost gives `acc.cost_usd == nan`. The same path turns `"inf"` into an infinite spend.
- **Suggested fix**: Return None unless `math.isfinite(rate)` and `rate >= 0`, so a malformed price is reported as unknown (as the docstring already promises), and apply the same check to `_per_1m` in `_endpoint_prices.py` (which uses `float(raw) * 1_000_000` without it). Regression test: prompt `"nan"` and `"inf"` both give `price_per_char(...) is None`, and the accounting total stays finite.

### LLMC-7 (P3) `params_hash` documents that it covers everything except the text, but it drops `previous_text` and `next_text`, which change the audio - src/pyutilz/llm/openrouter_speech.py:266-273
- **Disposition**: RESOLVED - fixed in d4062f1: the exclusion is wanted, because one digest stands for the settings of a voice. The docstring now names all three texts that a cache needs in its key (tests/llm/test_openrouter_speech.py::test_params_hash_ignores_text_and_neighbours_but_tracks_voice_and_settings)
- **Verification**: CONFIRMED - reproduced: two requests that differ only in `previous_text` have equal digests. Lowered to P3: the exclusion is deliberate and pinned by `test_params_hash_ignores_text_and_neighbours_but_tracks_voice_and_settings`, and nothing in the repo uses the digest as a cache key, so the defect is the docstring. Preferred fix: correct the docstring and tell callers to add the neighbours to their key.
- **Problem**: The docstring says the digest covers "everything that changes the audio EXCEPT the text", and then the code clears the neighbour fields:
  ```
  body = replace(self, text="", previous_text=None, next_text=None).body()
  ```
  `previous_text` and `next_text` are the ElevenLabs context fields. They are sent in `provider.options.elevenlabs` (line 249) and they condition the prosody of the synthesised audio. The test `test_params_hash_ignores_text_and_neighbours_but_tracks_voice_and_settings` (tests/llm/test_openrouter_speech.py:120-125) pins the exclusion, so it is deliberate in the code, but the docstring and the stated purpose (a cache key for the audio) contradict it. No audit disposition in `audits/implemented` covers this.
- **Failure scenario** (by reading): a caller that caches audio under `(text, params_hash())` would serve the same clip for two lines that differ only in `previous_text`, so the cached audio no longer matches the context the request asked for.
- **Suggested fix**: Either include `previous_text` and `next_text` in the digest (they are part of the request, so a cache keyed on them is correct), or, if the exclusion is wanted for a reason, state that reason in the docstring and make clear that the caller must add the neighbours to its key. Regression test: two requests that differ only in `previous_text` must have different digests if the first option is chosen.

### LLMC-8 (P3) `reasoning.exclude` alone is treated as "not asking for reasoning", so the automatic `require_parameters` is not sent for an explicit high effort - src/pyutilz/llm/openrouter_provider/_request.py:163
- **Disposition**: RESOLVED - fixed in d4062f1: exclude says nothing about whether the model is to reason (tests/llm/test_openrouter_request_shape.py::TestReasoningThatIsNotShown)
- **Verification**: CONFIRMED - reproduced: False with `exclude`, True without it.
- **Problem**: `_asks_for_reasoning` returns False whenever `reasoning.exclude` is truthy, even when `effort` or `max_tokens` is set. The reasoning doc (quoted in `_provider.py` lines 498-510) says `exclude` only hides the reasoning text from the response; the model still reasons and is billed. The `_thinking_request_field` mapping only ever emits `exclude` with `minimal`, but `extra_body` can carry `{"effort": "high", "exclude": True}`.
  ```
  if not isinstance(reasoning, Mapping) or reasoning.get("enabled") is False or reasoning.get("exclude"):
      return False
  ```
- **Failure scenario**: Reproduced: `auto_require_parameters({"reasoning": {"effort": "high", "exclude": True}, "temperature": 0.2}, {"supported_parameters": ["reasoning", "temperature"]})` returns `False`, and the same body without `exclude` returns `True`. Without `require_parameters` the router may pick an endpoint that silently drops the reasoning request.
- **Suggested fix**: Drop the `exclude` clause from `_asks_for_reasoning`, so only `enabled is False` and the minimal or none efforts count as not reasoning. Regression test: `{"reasoning": {"effort": "high", "exclude": True}}` with a supporting catalogue entry must return True.

### LLMC-9 (P3) The `list_openrouter_models` docstring promises a name-order fallback for health metrics without health data, but the code keeps catalogue order - src/pyutilz/llm/openrouter_provider/_health.py:540-542 (code at :445-447, :468-482)
- **Disposition**: RESOLVED - fixed in d4062f1: models for which the metric is not known come last by name, which is the order by name when no health was asked for (tests/llm/test_openrouter_model_list.py::TestTheOrder::test_puts_what_is_not_known_last)
- **Verification**: CONFIRMED - reproduced: `['b/zz', 'a/aa']`.
- **Problem**: The docstring says `"uptime"`, `"latency"` and `"throughput"` "requires return_only_healthy=True — silently falls back to "name" ordering otherwise". With no health, `_metric_raw` returns 0.0 for uptime and throughput and infinity for latency, which are constant across rows, so the stable sort returns the rows in catalogue order and never reaches the name key.
- **Failure scenario**: Reproduced: rows `[{"id": "b/zz"}, {"id": "a/aa"}]` sorted with `sort_by="uptime"` (no health) come out as `['b/zz', 'a/aa']`, which is catalogue order and not name order. A caller relying on the documented name order gets a different list.
- **Suggested fix**: Either fall back to `"name"` explicitly when `sort_by` is a Stage-2 metric and no health is attached (as documented), or correct the docstring to say the order is then the catalogue order. Regression test: `_sort_rows` with health-less rows and `sort_by="uptime"` must match the documented choice.

### LLMC-10 (P3) `_endpoint_prices` imports httpx unconditionally, unlike every sibling module, so the package import fails without the llm extra - src/pyutilz/llm/openrouter_provider/_endpoint_prices.py:17
- **Disposition**: RESOLVED - fixed in d4062f1: the import is guarded like in the other modules (tests/llm/test_openrouter_endpoint_price_cache.py::test_the_package_can_be_imported_without_httpx)
- **Verification**: CONFIRMED - reproduced with httpx blocked in `sys.modules`: importing `pyutilz.llm.openrouter_provider` raised ModuleNotFoundError, while `openrouter_decisions` and `openrouter_batch` import. The `optional-import-ok` comment on the line is contradicted by the guard in the package's own facade.
- **Problem**: The module imports httpx at top level with no guard:
  ```
  import httpx  # optional-import-ok: only the llm package imports this module, and that package is the 'llm' extra that installs httpx
  ```
  `_health.py` (lines 18-22), `_provider.py` (lines 39-43), and the speech, decisions and batch modules all wrap the import in `try: import httpx except ImportError: httpx = None`. `openrouter_provider/__init__.py` line 77 imports `_endpoint_prices` unconditionally, so `import pyutilz.llm.openrouter_provider` raises ImportError in a core-only install even though the rest of the package was written to degrade.
- **Failure scenario** (not reproduced, by reading): `pip install pyutilz` without the `llm` extra, then `from pyutilz.llm.openrouter_provider import list_openrouter_models` raises `ModuleNotFoundError: httpx` instead of the documented degraded behaviour.
- **Suggested fix**: Use the same guarded import as `_health.py`, and make `endpoint_prices` return `[]` with a warning when httpx is None, so the failure mode matches the rest of the package. Regression test: with httpx hidden, importing the package and calling `endpoint_prices` must not raise.

### LLMC-11 (P3) The catalogue TTL environment variable is parsed at import time with no error handling, so one bad value breaks the whole OpenRouter package - src/pyutilz/llm/openrouter_provider/__init__.py:64
- **Disposition**: RESOLVED - fixed in 5f682ce: the variable goes through core.env_number (tests/test_env_number.py::test_a_typo_neither_breaks_the_import_nor_switches_a_limit_off)
- **Verification**: CONFIRMED - reproduced in a subprocess: `ValueError: could not convert string to float: '5m'`. Same class as F40 of 2026-09-03, which was fixed in the other llm modules.
- **Problem**: `_MODELS_CATALOGUE_TTL_SECONDS = float(os.environ.get("PYUTILZ_OR_CATALOGUE_TTL_SECONDS", "300"))` raises ValueError at import for any non-numeric value (for example `"5m"` or an empty string set by a shell wrapper). The failure happens inside the facade that every OpenRouter entry point imports, so it is an import-time crash rather than a warning followed by the default.
- **Failure scenario** (not reproduced, by reading): `PYUTILZ_OR_CATALOGUE_TTL_SECONDS=5m` makes `import pyutilz.llm.openrouter_provider` fail with `ValueError: could not convert string to float: '5m'`.
- **Suggested fix**: Wrap the parse in try/except ValueError, log a warning naming the variable, and fall back to 300.0. Regression test: set the variable to `"5m"`, reload nothing (import in a subprocess), and assert the import succeeds with the default TTL.

### LLMC-12 (P3) Interrupted-submit recovery looks only at the 100 most recent batches and never pages, so it can miss the batch it should adopt and resubmit a paid batch - src/pyutilz/llm/openrouter_batch.py:341-345 and :356, :369-370
- **Disposition**: RESOLVED - fixed in d4062f1: every page of the time around the submit is read (tests/llm/test_openrouter_batch_jobs.py::TestTheBatchOfASubmitThatGotNoAnswer::test_is_found_behind_many_newer_ones)
- **Verification**: CONFIRMED - reproduced with a full page of 100 newer batches and `has_more: true`: `recover_submit` made one request and returned None, after which `run()` submits again.
- **Problem**: `list_batches(limit: int = 100)` makes one `GET /batches?limit=100` call with no cursor. `recover_submit` matches only inside that page. If other batches for the same key are created after the interrupted submit, the target batch can fall outside the first 100 entries. `recover_submit` then returns None, and `run()` submits again (lines 462-466), paying twice for the same requests.
- **Failure scenario** (not reproduced, by reading): a busy key creates more than 100 batches between the marker and the recovery run. The interrupted batch is not in the listing, `recover_submit` logs "created no batch; submitting it now", and the requests are paid for twice.
- **Suggested fix**: Page the listing until `created_at` falls below `submitting_at - SUBMIT_MATCH_BEFORE_S`, or fail closed (refuse, as the listing-error branch does) when the page is full and the oldest entry is still inside the window. Regression test: a mock listing whose target sits on page two must be adopted, not resubmitted.

### LLMC-13 (P3) Adoption of a listed batch cannot check its contents, so another job's batch of the same model and size inside the window can be adopted - src/pyutilz/llm/openrouter_batch.py:347-378
- **Disposition**: RESOLVED - fixed in d4062f1: the API gives no way to read the requests of a batch before it has ended. So an adopted batch is checked when its results are there: if they answer other requests, it is given back and the job goes on by itself (tests/llm/test_openrouter_batch_jobs.py::TestABatchOfAnotherJob)
- **Verification**: CONFIRMED - reproduced: a listed batch with id OTHER, same model and count, was adopted. When the custom ids differ the caller gets "missing from batch results" errors rather than wrong answers; wrong answers need equal ids, which index-style ids give. The missing hash is documented in the docstring. Practical fix: after the batch ends, refuse it when its result ids are not the requested ones.
- **Problem**: The docstring acknowledges that the submit carries no `metadata`, so no hash can identify the batch. Adoption therefore matches on model, creation time within the window and request count only. A single match is adopted without comparing any custom_id or body. A concurrent job for the same model and request count, submitted in the window, is adopted, and `parse_results` then maps its results onto this caller's custom_ids.
- **Failure scenario** (not reproduced, by reading): two processes submit batches of the same model with the same number of requests within 15 minutes. One submit hits a 5xx after the server created the batch, so its marker remains. Its recovery adopts the other process's batch, and the caller gets that batch's answers as its own.
- **Suggested fix**: Compare the adopted batch's own `requests` or `request_counts` against the hash where the API exposes them, or refuse adoption when the listing shows more than one candidate in the window, including batches whose model matches but whose count is unknown. Regression test: a listing with one same-model, same-size batch from another job, whose contents differ, must not be adopted.

### LLMC-14 (P3) The score answer falls back to `round(expected)` although the docstring says the value is the most probable level index - src/pyutilz/llm/openrouter_decisions.py:266-267 (contract at :148-149)
- **Disposition**: RESOLVED - fixed in d4062f1: documented: without probabilities the value is the rounded mean (tests/llm/test_openrouter_decisions_answers.py::test_a_score_without_probabilities_is_its_mean_rounded)
- **Verification**: CONFIRMED - reproduced: `score: 1.4` without probabilities gave value 1. `round` also rounds halves to even (0.5 to 0, 2.5 to 2). Documenting the fallback is enough.
- **Problem**: `DecisionAnswer.value` is documented as "the most probable 0-based level index for score". When a score answer carries no `probabilities`, `parse_answer` uses `idx = round(expected)`, which is the rounded probability-weighted mean (a different quantity, and not the most probable level).
  ```
  elif expected is not None:
      idx = round(expected)
  ```
- **Failure scenario** (not reproduced, by reading): a response with `score: 1.4` and no probabilities gives `value == 1` with the most probable level unknown. With `levels` of three entries, a mean of 1.4 can sit between two levels whose probabilities are not known, so the reported level is not the one the docstring promises.
- **Suggested fix**: Either document that the fallback is the rounded mean, or leave `value` as None when there are no probabilities, so callers see the absence. Regression test: a score answer with no probabilities must match the documented contract.

### LLMC-15 (P2) OpenRouter's negative price placeholder is read as a real price, giving negative costs and ranking the router as the cheapest model - src/pyutilz/llm/openrouter_provider/_catalogue.py:149
- **Disposition**: RESOLVED - fixed in d4062f1: a negative price is unknown: no estimate, a warning, and no place under a price limit (tests/llm/test_openrouter_prices.py::TestAListedPrice, tests/llm/test_openrouter_model_list.py::TestALimitForThePrice::test_lets_no_model_through_whose_price_is_unknown). The listing of 2026-12-23 has nine such models
- **Verification**: CONFIRMED - with a catalogue row `openrouter/auto` priced `"-1"`: `_per_token_cost_pair_or_none` gave (-1000000.0, -1000000.0); `estimate_cost(1000, 100)` and `get_session_cost()["total_cost_usd"]` gave -1100.0 with `pricing_available` True; `list_openrouter_models(max_input_per_1m=0.5, ..., sort_by="input_price")` returned only that row and dropped the normally priced one. The row shape is known from OpenRouter's listing for variable-priced routers, not fetched here. Added by the verifier.
- **Problem**: The price parsers multiply whatever `float()` accepts. `-1` means "depends on the model chosen". `_price_per_1m` (_health.py), `_per_1m` (_endpoint_prices.py) and the cache-rate readers have the same gap, and also pass "nan" and "inf".
- **Failure scenario**: `OpenRouterProvider(model="openrouter/auto").estimate_cost(...)` reports minus 1100 dollars; a budget guard that sums estimates never trips, and a price-capped selection prefers the one model with no known price.
- **Suggested fix**: Parse every catalogue price through one helper that returns None unless the value is finite and not negative; None then takes the existing "catalogue cannot say" path, and `_price_per_1m` returns infinity for it. Use it in openrouter_speech.py as well (LLMC-6). Regression test: a `"-1"` row must give None, `pricing_available` False and no place in a price-capped list.

### LLMC-16 (P2) A batch answer that ended with finish_reason "error" or "content_filter" is reported as ok - src/pyutilz/llm/openrouter_batch.py:110
- **Disposition**: RESOLVED - fixed in d4062f1: the reasons error, insufficient_system_resource, aborted and content_filter, and an error in or beside the choice, make the result one that is not ok; the text is kept (tests/llm/test_openrouter_batch_jobs.py::TestAResult::test_that_broke_off_is_not_ok_and_keeps_its_text, tests/llm/test_openrouter_batch_jobs.py::TestAResult::test_with_an_error_beside_it_is_not_ok)
- **Verification**: CONFIRMED - `parse_result_item` with content "par" and either finish reason gave `ok == True`. Added by the verifier.
- **Problem**: `ok` excludes only `length`. The interactive path treats `finish_reason: "error"` as "billed and failed: a fragment is not an answer" and raises (openai_compat.py:847).
- **Failure scenario**: A route fails mid-generation inside a batch: the fragment is stored as a completed answer, against the property's own docstring ("True when the request produced a COMPLETE text").
- **Suggested fix**: Set `error` in `parse_result_item` when the finish reason is `error` or `content_filter`, keeping the text for the caller. Regression test: both reasons must give `ok is False`.

### LLMC-17 (P2) A 200 poll response that is not JSON aborts the wait for a paid batch - src/pyutilz/llm/openrouter_batch.py:406
- **Disposition**: RESOLVED - fixed in d4062f1: it counts as a poll that failed (tests/llm/test_openrouter_batch_jobs.py::TestTheWait::test_outlives_a_poll_that_fails)
- **Verification**: CONFIRMED - first poll answers 200 with an HTML page, second would answer completed: `wait()` raised JSONDecodeError after the first. Added by the verifier.
- **Problem**: `_json` calls `resp.json()` unguarded, and `wait` catches only `(httpx.HTTPError, OpenRouterBatchError)`. The docstring promises that "a lost poll must never abandon it".
- **Failure scenario**: A maintenance page or a proxy login page served with status 200 during a 24-hour batch ends the run with an unrelated exception type. The state file allows a resume, but an unattended job is dead.
- **Suggested fix**: In `_json`, turn a ValueError into `OpenRouterBatchError` with an excerpt; `wait` then retries it. Regression test: the two-poll scenario above must return the completed batch.

### LLMC-18 (P2) Polling retries permanent HTTP errors until the 26-hour deadline - src/pyutilz/llm/openrouter_batch.py:406
- **Disposition**: RESOLVED - fixed in d4062f1: an answer that no later poll can change ends the wait: a wrong key, an empty account, results that are deleted, and the second 404 in a row (tests/llm/test_openrouter_batch_jobs.py::TestTheWait::test_ends_at_once_with_what_no_poll_can_change, tests/llm/test_openrouter_batch_jobs.py::TestTheWait::test_gives_a_new_batch_a_second_chance). The error at the deadline names the last failure
- **Verification**: CONFIRMED - a transport that always answers 401 with a virtual clock: 321 polls over 26.0 hours, then "batch b not finished after 93600s". Added by the verifier.
- **Problem**: Every status of 400 or more becomes the same `OpenRouterBatchError`, and `wait` retries it. After the first WARNING the other failures are logged at DEBUG, and the final message names neither the status nor the last error.
- **Failure scenario**: A revoked key, or a state file from another account (404): the job waits more than a day and then reports a slow batch.
- **Suggested fix**: Carry the status on the exception and raise at once for 401, 403 and 404 (allowing one repeat of 404 right after a submit); put the last poll error in the deadline message. Regression test: a 401 must raise on the first poll.

### LLMC-19 (P2) One malformed item makes `parse_results` lose every result of the batch - src/pyutilz/llm/openrouter_batch.py:232
- **Disposition**: RESOLVED - fixed in d4062f1: an entry that cannot be read is an error of its own request (tests/llm/test_openrouter_batch_jobs.py::TestAResult::test_that_is_odd_does_not_take_the_others_with_it)
- **Verification**: CONFIRMED - a good item plus one with `usage.cost` "n/a" raised ValueError; a good item plus one with `choices: [null]` raised AttributeError. No result was returned in either case. Added by the verifier.
- **Problem**: The docstring says "any error lands in `.error`, never raises", but `float(cost)`, `int(res.status_code)`, `usage.get` and `choice.get` run on unchecked values, and `parse_results` has no guard per item.
- **Failure scenario**: Ten thousand paid answers cannot be collected because of one odd entry; `run()` raises the same error on every resume.
- **Suggested fix**: Wrap the body of `parse_result_item` so that any exception becomes `res.error` with `raw` kept, and coerce numbers defensively. Regression test: each malformed item above must yield one error result next to the good one.

### LLMC-20 (P2) The decisions client sleeps for whatever Retry-After the server sends - src/pyutilz/llm/openrouter_decisions.py:355
- **Disposition**: RESOLVED - fixed in d4062f1: a pause is two minutes at most (tests/llm/test_openrouter_decisions_answers.py::TestAnError::test_makes_no_pause_longer_than_two_minutes)
- **Verification**: CONFIRMED - a 429 with `Retry-After: 86400` followed by a 200: the recorded sleep was `[86400.0]`. Added by the verifier.
- **Problem**: `return max(delay, float(hint))` has no upper bound and the client has only an attempt cap, no deadline. The sync `decide()` blocks its thread. The speech client in the same package clamps to `MAX_RETRY_AFTER_S = 120.0` "because one worker must not stall for hours".
- **Failure scenario**: A client built for quick classification (15 s timeout) blocks a worker thread for a day on one header.
- **Suggested fix**: Clamp the hint, or raise the 429 at once when it exceeds the limit, and ignore non-finite values; share the rule with LLMB-21. Regression test: a hint of 86400 must not produce a sleep above the limit.

### LLMC-21 (P2) `list_openrouter_models(refresh=True)` destroys the good catalogue when the fetch fails or the call is made on the event loop - src/pyutilz/llm/openrouter_provider/_health.py:610
- **Disposition**: RESOLVED - fixed in d4062f1: the present catalogue is replaced and never dropped (tests/llm/test_openrouter_catalogue_outages.py::TestARenewalOnDemand::test_that_fails_loses_nothing, tests/llm/test_openrouter_catalogue_outages.py::TestARenewalOnDemand::test_is_not_made_on_an_event_loop)
- **Verification**: CONFIRMED - with a loaded catalogue, a failing fetch returned `[]` and left `_MODELS_CATALOGUE` None; a call inside a running loop returned `[]` and left None without attempting a fetch. Added by the verifier.
- **Problem**: The refresh sets the shared catalogue to None before the new one is available. On the event-loop thread `_fetch_models_catalogue` never fetches, so there a refresh can only delete.
- **Failure scenario**: An async service refreshes its model list: it gets no models, and every provider in the process loses prices and limits until some later off-loop warm-up succeeds.
- **Suggested fix**: Mark the snapshot as stale (reset the fetch time) instead of dropping it, and swap in the new one only on success; on the loop, return the current data with a warning. Together with LLMC-1 the stale data is then served. Regression test: a refresh with a failing fetch must keep the previous rows.

### LLMC-22 (P2) The async decisions client keeps one httpx client for all event loops, so a second `asyncio.run` fails - src/pyutilz/llm/openrouter_decisions.py:430
- **Disposition**: RESOLVED - fixed in 5122ce1: adecide uses the client of the running loop, and aclose closes all of them (tests/llm/test_per_loop_client.py::test_a_client_can_be_used_from_one_event_loop_after_the_other[decisions])
- **Verification**: CONFIRMED - against a loopback server with `max_attempts=1`: the first `asyncio.run(client.adecide(...))` returned 0.01, the second raised `RuntimeError: Event loop is closed`. Added by the verifier.
- **Problem**: `_async_client` caches one `httpx.AsyncClient`, whose keep-alive connections belong to the loop that opened them. RuntimeError is not an `httpx.TransportError`, so `_is_retryable` rejects it and the default five attempts do not help. The chat providers were fixed with `PerLoopHTTPClient` (CORE-1).
- **Failure scenario**: A synchronous script that wraps `adecide` in `asyncio.run` per item fails on the second item.
- **Suggested fix**: Keep one client per running loop, reusing `PerLoopHTTPClient`, and close all of them in `aclose`. Regression test: the two-run scenario above must succeed twice.

### LLMC-23 (P3) OpenRouterSpeech ignores `api_key` when a client is injected, so requests go out without authorization - src/pyutilz/llm/openrouter_speech.py:719
- **Disposition**: RESOLVED - fixed in d4062f1: the key goes with every request, whoever made the client (tests/llm/test_openrouter_speech_requests.py::test_the_key_goes_with_a_client_of_the_caller_too)
- **Verification**: CONFIRMED - with `OpenRouterSpeech("KEY", client=httpx.Client(...))` the POST to `/audio/speech` carried no Authorization header. Added by the verifier.
- **Problem**: The key is put only in the headers of the client the class creates itself. `api_key` is still required and checked, and `fetch_credits` and `fetch_generation_provider` in the same module send the header explicitly even with an injected client.
- **Failure scenario**: A caller passes a client with its own proxy or pool settings and gets 401 on every request, with nothing pointing at the unused key.
- **Suggested fix**: Keep the key and send the Authorization header per request in `_send`. Regression test: a mock transport must see `Bearer KEY` with an injected client.

### LLMC-24 (P3) Speech attempts that were billed but returned unusable audio are not counted anywhere as possible spend - src/pyutilz/llm/openrouter_speech.py:800
- **Disposition**: RESOLVED - fixed in d4062f1: every attempt that was sent and brought no usable audio is counted, with its characters and its price (tests/llm/test_openrouter_speech_requests.py::test_an_attempt_whose_answer_was_lost_may_be_on_the_bill, tests/llm/test_openrouter_speech_requests.py::test_every_lost_attempt_of_a_call_is_counted)
- **Verification**: CONFIRMED - a 200 with a bad body, then a RemoteProtocolError mid-body, then success: `cost_usd` covered one synthesis and `possibly_billed_attempts` was 0. Added by the verifier.
- **Problem**: `_billable_timeout` counts only read and write timeouts. A 200 whose body fails `audio_body_problem`, or a connection that drops while the body is read, happened after the upstream had generated the audio, so it is at least as likely to be billed.
- **Failure scenario**: With an unstable link and `max_retries=5`, up to five generations per text are paid for while the totals show one and no hint of the others.
- **Suggested fix**: Call `record_possibly_billed` for a 200 with a body problem and for a `ReadError` or `RemoteProtocolError` once a 200 status was read, and widen the field's docstring. Regression test: the three-attempt scenario above must report 2 possibly billed attempts.

### LLMC-25 (P3) `clear_openrouter_caches` leaves the endpoint price cache in place, and that cache is never bounded - src/pyutilz/llm/openrouter_provider/_health.py:43
- **Disposition**: RESOLVED - fixed in d4062f1: clearing the models clears the endpoint prices and the memory of failed requests, the prices of Claude models end with the catalogue they came from, and at most 1,024 models are kept (tests/llm/test_openrouter_catalogue_outages.py::test_forgetting_the_models_forgets_the_prices_of_their_endpoints, tests/llm/test_openrouter_endpoint_price_cache.py::TestTheCache::test_does_not_grow_without_end)
- **Verification**: CONFIRMED - after `clear_openrouter_caches()` an entry in `_endpoint_prices._CACHE` was still there. Added by the verifier.
- **Problem**: The function clears the catalogue and the health cache only. `_endpoint_prices._CACHE` (one-hour TTL, entries never evicted) and `_claude_models._openrouter_specs`, which derives from the same catalogue, were added later and not connected.
- **Failure scenario**: After a price or quantization change an operator clears the caches and still reads the old endpoint price for up to an hour, and the old Claude price until restart.
- **Suggested fix**: Clear both from `clear_openrouter_caches(models=True)`, and drop expired entries on insert. Regression test: both caches must be empty after the call.

### LLMC-26 (P3) `check_model_health` sends the routing suffix in the model path, so `:online`, `:nitro` and `:floor` models look unhealthy - src/pyutilz/llm/openrouter_provider/_endpoints.py:80
- **Disposition**: RESOLVED - fixed in d4062f1: both methods ask for the model without the suffix (tests/llm/test_openrouter_model_list.py::TestTheProviderAsksForTheModelItself). On 2026-12-23 the live API answered a request with the suffix too, so no model was seen as unhealthy for that reason
- **Verification**: PLAUSIBLE - for `openai/gpt-5:online` the requested path was `/models/openai/gpt-5:online/endpoints`, and a 404 there made `is_model_healthy()` False. Whether the live endpoint refuses the suffix was not checked. Added by the verifier.
- **Problem**: `target = model or self.model_name` is used as is, while every other lookup in the package strips the suffix with `catalogue_id`, whose comment says these suffixes are not catalogue ids of their own. `fetch_model_parameters` has the same gap.
- **Failure scenario**: A pre-flight guard blocks a batch on a healthy model only because web search was switched on through the suffix.
- **Suggested fix**: Use `catalogue_id(target)` in both methods. Regression test: the requested path must not contain `:online`.

### LLMC-27 (P3) Submit recovery ignores a listed batch of the same model whose creation time is missing or unreadable, then submits again - src/pyutilz/llm/openrouter_batch.py:366
- **Disposition**: RESOLVED - fixed in d4062f1: it is a case for a person now (tests/llm/test_openrouter_batch_jobs.py::TestTheBatchOfASubmitThatGotNoAnswer::test_without_a_readable_time_is_a_case_for_a_person)
- **Verification**: CONFIRMED - a listing with one batch of the same model and no `created_at`: `recover_submit` returned None, after which `run()` submits. Added by the verifier.
- **Problem**: `created is None` is treated as "not ours", and the log then says "created no batch". The docstring promises the opposite for uncertainty: "a listing that cannot be read" raises, because submitting again could pay twice.
- **Failure scenario**: The listing renames or reformats its timestamp: every recovery resubmits, silently disabling the protection against double payment.
- **Suggested fix**: Raise when a same-model batch has no readable creation time, as for several matches. Regression test: the listing above must raise `OpenRouterBatchError`.

### LLMC-28 (P3) A decision answer that does not fit its question is returned as usable instead of missing - src/pyutilz/llm/openrouter_decisions.py:253
- **Disposition**: RESOLVED - fixed in d4062f1: an answer of the wrong type, an unknown label, a level outside the scale and a declined question count as missing, with a warning (tests/llm/test_openrouter_decisions_answers.py::TestAnAnswerThatDoesNotFitItsQuestion)
- **Verification**: CONFIRMED - for a choice question with options a and b, the answer `"zzz"` was returned as `value='zzz'` with `missing == []`, and an answer of type noul was returned as `value=True`. Added by the verifier.
- **Problem**: `parse_answer` takes the type from the response (`item.get("type") or qtype`) and never compares it with the question, nor the label with `criteria`, nor a score index with the number of levels. `parse_response` has the question at hand.
- **Failure scenario**: Code that indexes its own option table with `answer.value` gets a KeyError, or stores a label that does not exist.
- **Suggested fix**: In `parse_response` treat a wrong type, an unknown label or an index outside the levels as missing, with a WARNING. Regression test: both answers above must land in `missing`.

## Notes for the parent

- No finding in this report reopens a settled CLAUDE.md decision (Python 3.8 floor, licence metadata, community-health files, type-ignore codes, formatter). The only `type: ignore` lines cited are not raised as findings.
- The OR-series dispositions (OR-1 to OR-20) were checked against the current code and remain in place: for example `_track_provider_specific_usage` accumulates (OR-5), `_body_after_rejected_request` handles the mandatory-reasoning refusal (OR-9), and `RETRYABLE_STATUSES` contains 408 and 504 (OR-19). None is a regression finding.
- LLMC-1, LLMC-2, LLMC-3, LLMC-5, LLMC-6 and LLMC-8 were reproduced; the rest are by reading, and the report says so per finding.

## Found while the findings were being fixed

### LLMC-30 (P3) The default model of OpenRouterProvider leaves the catalogue on 2027-01-14 - src/pyutilz/llm/openrouter_provider/_provider.py:164

- **Disposition**: RESOLVED - fixed in 757a72c: the default is openai/gpt-6-luna (tests/llm/test_model_tables.py::TestTheDefaultModels::test_openrouter_names_a_model_of_openai)
- **Verification**: CONFIRMED - the public listing of OpenRouter gives openai/gpt-4o-mini the expiration_date 2027-01-14 (fetched on 2026-12-23). (added by the main session while fixing)
- **Problem**: The default was chosen when the model was current, and nothing compares it with the listing.
- **Failure scenario**: From that day on OpenRouterProvider() without a model fails with a 404.
- **Fix**: The default is openai/gpt-6-luna, which costs less than the old one.

### LLMC-29 (P2) The cost estimate of OpenRouterProvider knows only the usual price of a model, not the one for long prompts or for certain hours - src/pyutilz/llm/openrouter_provider/_accounting.py:73

- **Disposition**: RESOLVED - fixed in d4062f1: every response is priced by the entries of pricing.overrides that hold for it, and get_session_cost names the difference long_context_surcharge_usd (tests/llm/test_openrouter_prices.py::TestTheLengthOfThePrompt, tests/llm/test_openrouter_prices.py::TestTheHour)
- **Verification**: CONFIRMED - by the public listing of 2026-12-23: 88 of 489 models have pricing.overrides, most of them twice the price above 272,000 or 200,000 tokens, and three have prices for certain hours; the package reads the word nowhere. (added by the main session while fixing)
- **Problem**: The catalogue names the other prices in pricing.overrides, each with its conditions. estimate_cost and get_session_cost multiply all tokens with the usual price.
- **Failure scenario**: A prompt of 300,000 tokens on openai/gpt-6-sol is reported at half of what it costs, and a guard that sums the estimates lets a run go to twice its budget.
- **Fix**: Each response is priced by the entries that hold for it, and the difference to the usual price is a part of the estimate with a name of its own.

### LLMC-31 (P2) The recovery of an interrupted batch submit never recognises its own batch, because OpenRouter lists it under the permanent name of the model - src/pyutilz/llm/openrouter_batch.py:356

- **Disposition**: RESOLVED - fixed in d4062f1: the listed names are compared with both names of the model (tests/llm/test_openrouter_batch_jobs.py::TestTheBatchOfASubmitThatGotNoAnswer::test_is_found_by_every_name_of_its_model)
- **Verification**: CONFIRMED - by OpenRouter's documentation of the batch listing, read on 2026-12-24: the example of a batch for anthropic/claude-haiku-5.5 has the model anthropic/claude-haiku-5.5-20261007, and GET /api/v1/model/{author}/{slug} gives both names. (added by the main session while fixing)
- **Problem**: recover_submit compares the model of every listed batch with the name in the request. The two differ for every model that has a dated name.
- **Failure scenario**: A submit gets no answer, the batch runs. The next run reads the listing, finds no batch of its model, submits the same requests again, and both batches are paid for.
- **Fix**: OpenRouter is asked for the permanent name of the model as soon as a listed name is not the one that was submitted. Regression test: a listing with the permanent name must be adopted.

### LLMC-32 (P3) A completed batch whose results are not written yet is taken for one without results - src/pyutilz/llm/openrouter_batch.py:421

- **Disposition**: RESOLVED - fixed in d4062f1: a completed batch without results is asked for again, for a quarter of an hour at most (tests/llm/test_openrouter_batch_jobs.py::TestACompletedBatchWithoutResults)
- **Verification**: CONFIRMED - by OpenRouter's documentation, read on 2026-12-24: a completed batch can have results: null for a moment. (added by the main session while fixing)
- **Problem**: wait returns as soon as the status is terminal, and parse_results makes an error out of every request that has no entry.
- **Failure scenario**: The poll that sees the status completed first comes a moment too early: every answer of a paid batch is reported as missing.
- **Fix**: A completed batch without results is asked for again, for a quarter of an hour at most. Regression test: null, then the results.

### LLMC-33 (P3) A submit that never left the machine leaves the marker of an interrupted one, and so does a body that cannot be written as JSON - src/pyutilz/llm/openrouter_batch.py:327

- **Disposition**: RESOLVED - fixed in d4062f1: the request is built before the marker, and what never left leaves none (tests/llm/test_openrouter_batch_jobs.py::TestASubmitThatCreatedNothing)
- **Verification**: CONFIRMED - by reading: the marker is written before the request is built, and only an answer from 400 to 499 removes it. (added by the main session while fixing)
- **Problem**: The marker says that a paid batch may exist. After a refused connection, or a request with an object that JSON has no form for, there can be none.
- **Failure scenario**: A machine without a network runs the job once. The next run searches the listing, and since the recovery waits for a batch that may not be listed yet, it does so for a quarter of an hour.
- **Fix**: The request is built before the marker is written, and an error from before the sending removes the marker. Regression test: ConnectError leaves no state file.

### LLMC-34 (P2) The recovery looks at the listing once, and a batch that was accepted a moment ago may not be in it yet - src/pyutilz/llm/openrouter_batch.py:366

- **Disposition**: RESOLVED - fixed in d4062f1: while the window of the submit is open, the listing is read again once a minute (tests/llm/test_openrouter_batch_jobs.py::TestTheBatchOfASubmitThatGotNoAnswer::test_is_waited_for_while_the_listing_may_lack_it)
- **Verification**: CONFIRMED - by OpenRouter's documentation, read on 2026-12-24: right after the acceptance GET /batches/{id} answers 503 with a Retry-After, so the batch is not everywhere at once. (added by the main session while fixing)
- **Problem**: A supervisor restarts a job that ended with an error within seconds. The listing is read at that moment, and no match means a new submit.
- **Failure scenario**: The connection breaks after the POST, the job is started again at once, the listing does not have the batch yet, and the requests are paid for twice.
- **Fix**: While the window of the interrupted submit is open, the listing is read again once a minute. Regression test: a batch that is listed three minutes later is adopted.

### LLMC-35 (P3) The decisions client uses an address that OpenRouter's documentation does not name any more - src/pyutilz/llm/openrouter_decisions.py:49

- **Disposition**: RESOLVED - fixed in d4062f1: the documented route is used (tests/llm/test_openrouter_decisions_answers.py::test_the_documented_address_is_asked)
- **Verification**: CONFIRMED - by the documentation and the OpenAPI description of 2026-12-24: the route is POST /api/v1/decisions; the code has /api/alpha/decisions. (added by the main session while fixing)
- **Problem**: The address is the one from the time when the feature was new.
- **Failure scenario**: When the vendor removes the old route, every decision fails with a 404.
- **Fix**: BASE_URL is that of the other clients. Regression test: the path of the request.

### LLMC-36 (P3) A connection that fails for good leaves the decisions client and two methods of the batch client as an httpx error that is no LLMProviderError - src/pyutilz/llm/openrouter_decisions.py:489

- **Disposition**: RESOLVED - fixed in d4062f1: both clients use the helper of the providers (tests/llm/test_openrouter_decisions_answers.py::TestAnError::test_of_the_connection_is_one_of_the_provider, tests/llm/test_openrouter_batch_jobs.py::test_a_connection_that_fails_is_an_error_of_the_provider)
- **Verification**: CONFIRMED - by reading: decide and adecide re-raise the last error, get and list_batches let it pass. (added by the main session while fixing)
- **Problem**: The providers turn such an error into an LLMProviderError that is still of the class of httpx. These clients document the same root class and do not.
- **Failure scenario**: A caller with except LLMProviderError, the documented catch-all, loses its job over an outage of the network.
- **Fix**: The same helper as in the providers. Regression test: a ConnectError is caught as LLMProviderError and as httpx.ConnectError.

### LLMC-37 (P3) The clients for decisions and speech have rules of their own for what is asked for again - src/pyutilz/llm/openrouter_speech.py:98

- **Disposition**: RESOLVED - fixed in d4062f1: both use the shared rule. What differs is declared with its reason (tests/llm/test_every_client.py::test_only_a_failure_that_passes_is_asked_for_again)
- **Verification**: CONFIRMED - by a table of all clients and 28 statuses. (added by the main session while fixing)
- **Problem**: The decisions client ends at a status such as 520 to 527, and at a reply with status 200 that is no JSON; it takes the JSON of a redirect for an answer. The speech client repeats a 501, a 505, and a request whose address or key cannot be sent.
- **Failure scenario**: A gateway in front of OpenRouter answers one request with 524: the decision is lost, although the next attempt would have brought it.
- **Fix**: Both use status_is_transient and is_unsendable, with declared exceptions. Regression test: one table of statuses for every client of the package.

### LLMC-38 (P3) The clients for decisions and speech stop at 100 connections, whatever the number of threads - src/pyutilz/llm/openrouter_decisions.py:455

- **Disposition**: RESOLVED - fixed in d4062f1: no limit any more (tests/llm/test_openrouter_clients.py::test_every_thread_that_shares_a_client_has_a_connection, tests/llm/test_per_loop_client.py::test_every_call_that_the_provider_admits_has_a_connection)
- **Verification**: CONFIRMED - by a test with 110 threads at a server that answers once all of them have arrived. (added by the main session while fixing)
- **Problem**: httpx.Client opens 100 connections unless it is told otherwise. The providers are told since commit 28, these clients are not.
- **Failure scenario**: With 200 threads half of the calls wait for a connection of the others; those that wait longer than the timeout end with a PoolTimeout.
- **Fix**: limits=httpx.Limits(). Regression test: as above.
