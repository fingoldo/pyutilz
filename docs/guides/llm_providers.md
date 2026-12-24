# Unified LLM provider interface

## Why this exists

Every LLM vendor (Anthropic, OpenAI, Google Gemini, DeepSeek, xAI Grok, OpenRouter, and Claude Code as a local proxy) ships a different SDK, a different streaming protocol, a different way to report token usage, and a different (often absent) way to report cost and remaining credits. Code that calls providers directly ends up with one bespoke integration per vendor, and switching providers — for cost, latency, or rate-limit reasons — means rewriting call sites.

`pyutilz.llm` collapses all seven into one `LLMProvider` interface (`src/pyutilz/llm/base.py`) with a single factory, `get_llm_provider()` (`src/pyutilz/llm/factory.py`), that resolves a provider name (plus common aliases: `"claude"` → `anthropic`, `"gpt"` → `openai`, `"or"`/`"router"` → `openrouter`, etc.) to a lazily-imported provider class. Switching providers is a one-string change at the call site, not a rewrite.

## Quick example

```python
from pyutilz.llm import get_llm_provider

p = get_llm_provider("openrouter", model="anthropic/claude-sonnet-4.6")
text = await p.generate("Summarise this", system="You are concise.")

print(p.last_call_summary())
# {'generation_id': 'gen-...', 'upstream_provider': 'Anthropic',
#  'cost_usd': 0.0042, 'input_tokens': 1200, 'cache_hit_tokens': 800,
#  'native_finish_reason': 'end_turn', 'is_byok': False, ...}
```

The summary and the `last_*` attributes belong to the task that awaited the call: calls that run side by side cannot mix one request's cost with another's tokens. Read them in the coroutine that awaits the call. `asyncio.run(p.generate(...))`, `gather`, `create_task` and, before Python 3.12, `wait_for` run the call in a task of its own; read from outside, every value of the summary is `None`, with a warning that says why, and each `last_*` attribute has its default. `generate_batch()` yields the values with each answer.

Every provider exposes the same core surface:

- `generate(prompt, system=None, **kwargs)` — a single completion.
- `generate_json(...)` — JSON output. Passing `json_schema=` to `generate()`, `generate_stream()` or `generate_json()` sends `response_format={"type": "json_schema", ..., "strict": true}`, which CONSTRAINS generation (a closed enum becomes impossible to violate) rather than merely asking the model for valid JSON. `supports_json_schema()` advertises the capability: `True` for `openai`, `deepseek`, `xai` and `gemini`; it depends on the model for `anthropic`; `False` for `claude-code`; a per-model catalogue check on OpenRouter, which requires `structured_outputs` in the model's `supported_parameters` and returns `False` on an unknown model or a catalogue failure rather than claim a guarantee it cannot verify. A model without support degrades to plain JSON mode with a warning so a mixed-model sweep stays runnable — check `last_json_schema_applied` after the call to learn whether the guarantee actually held, since the degraded path still returns JSON that just is not schema-enforced.
- `get_account_credits()` — native only for OpenRouter and DeepSeek (both expose a real balance endpoint); every other provider raises `NotImplementedError`.
- `check_account_limits()` — asks a dedicated endpoint only on OpenRouter. Anthropic, OpenAI, xAI and DeepSeek return the `anthropic-ratelimit-*` / `x-ratelimit-*` headers of the last answer, and raise `NotImplementedError` before the first `generate()` call. Gemini always raises it. Claude Code asks the CLI.

`generate_stream(...)` — token streaming with usage tracking preserved across the stream, not just on the final chunk — is available on the OpenAI-compatible providers (`openai`, `deepseek`, `xai`, `openrouter`). `anthropic`, `gemini`, and `claude-code` don't implement it yet.

## Instance caching

`get_llm_provider()` caches instances by `(canonical_name, kwargs_key)` (see `_provider_cache` in `factory.py`) so repeated calls with the same provider+model don't pay for client re-initialisation (SSL context setup, SDK client construction). Providers constructed with unhashable kwargs bypass the cache but are still tracked in a `WeakSet` so an `atexit` handler can close their HTTP clients — no leaked connections even for uncached instances.

A provider can be used from successive `asyncio.run` calls. Connections belong to the event loop that opened them, so each loop gets a client of its own (`PerLoopHTTPClient` in `_descriptors.py`), made with the same proxy, certificates and headers, and the end of the loop closes it. One `asyncio.run` around the whole job is still faster than one per item, because each loop opens its connections anew.

## Claude: thinking, temperature and message batches

`AnthropicProvider` works with every release of the `anthropic` package from 0.41 on. It streams each answer and returns it as a whole. A buffered request is silent until the last token is there, so a long answer runs into any timeout and is paid for all the same. An answer that breaks off is asked for again; Anthropic bills the lost one too, so `get_session_cost()` counts it under `interrupted_calls` and adds an estimate of its cost.

**Thinking.** `thinking=False`, the default, turns it off, also on Sonnet 5 and 5.5, Opus 5 and Haiku 5.5, which think unless a request tells them not to. Fable, Mythos, Opus 5.5 and 5.6 and Sonnet 5.6 always think. `None` leaves the choice to the model. `True`, an effort such as `"high"` or a number of tokens turns it on; a model that takes only efforts gets the nearest one. An unknown word turns it off, with a warning. Opus 5 without thinking sometimes writes `<thinking>` tags into its answer; `thinking="low"` avoids that.

**Temperature.** Claude 4.7 and later models take none, and no model takes one while it thinks. The provider leaves it out there and says so once in the log. Up to Claude 4.6 it is sent, together with the header `anthropic-version: 2023-06-01`, because version `2026-10-21` of the API, which newer releases of the package ask for, refuses it for every model.

**Message batches** cost half as much as single calls and end within a day:

```python
from pyutilz.llm import get_llm_provider

p = get_llm_provider("anthropic", model="claude-sonnet-5-6")
answers = await p.generate_message_batch([
    {"id": "a", "prompt": "Summarise this: ..."},
    {"id": "b", "prompt": "Translate this: ...", "thinking": "high"},
])
# [{'id': 'a', 'result': '...', 'usage': {...}, 'finish_reason': 'end_turn'}, {'id': 'b', ...}]
```

Each request takes the arguments of `generate`, and one that fails has an `error` in place of its `result`. A batch goes on when the program stops waiting for it or ends, and `collect_message_batch(batch_id)` gets its answers for 29 days. The id is in `details["batch_ids"]` of every error. The logger `pyutilz.llm.anthropic_provider` has it at the level INFO when the batch is made, and at WARNING when the wait for it is cancelled, by Ctrl+C for example. Where both are lost, `p.client.messages.batches.list()` asks the API for the batches of the workspace.

## OpenRouter health-aware model selection

OpenRouter aggregates many upstream models behind one API, and upstream health varies. `list_openrouter_models()` does a two-stage lookup — an offline catalogue pass, then a concurrent live `/endpoints` health check — to drop degraded upstreams. `sort_by` orders the rows by `input_price`, `output_price`, `context`, `name`, `uptime`, `latency` or `throughput`; without it they keep the order of the catalogue. A model for which the value is not known comes last, and one without a known price, such as the router `openrouter/auto`, passes no price limit. The cheapest healthy model:

```python
from pyutilz.llm import list_openrouter_models

rows = list_openrouter_models(
    name_contains="claude",
    max_input_per_1m=1.0,
    sort_by="input_price",
    min_uptime=0.99,
)
top = rows[0]
print(top["id"], top["health"]["best_uptime_30m"], top["health"]["best_latency_p50_ms"], "ms p50")
```

Stage 2 is auth-gated (needs an API key) but not billed — it queries endpoint metadata, not generation. The uptime is that of the best route over the last 30 minutes. OpenRouter measures it only while there is enough traffic, so for a model that few people use it is that of the last day, else of the last 5 minutes. A model without any is left out, with a line in the log at the level INFO; `min_uptime=0` keeps it.

The catalogue also has the limits and prices of every call through `OpenRouterProvider`, and those of a Claude model that is newer than the table of this package. It is read again after five minutes (`PYUTILZ_OR_CATALOGUE_TTL_SECONDS`). While that is not possible the last one stays in use, and the next attempt is made after 5 seconds, then 10, 20 and so on up to an hour. `estimate_cost()` and `get_session_cost()` know the higher prices for long prompts and for certain hours. What OpenRouter really billed is `actual_cost_usd`.

## OpenRouter: a model id is not a route, and a ceiling is not a target

Everything below was measured on 2026-09-07/08 against a live account while benchmarking a fleet of 19
models. Each item cost a wave of captures to learn, and each one fails in a way that points at the wrong
place, so they are recorded with the symptom that misled first.

**One model id is served by many providers, and they are not interchangeable.** `z-ai/glm-5.3-flash` had 20
endpoints one hour and 24 the next, with advertised `max_completion_tokens` from 128,000 to 1,179,648.
OpenRouter picks per request, so two consecutive calls to the same id run under different ceilings and an
unpinned benchmark measures the route lottery while reporting it as a model difference.

**The advertised cap is not the enforced one.** A call asking for 131,072 tokens was routed to Reka, which
advertises 235,929, and stopped at exactly 15,000 with `finish_reason="length"`. Confirmed against
OpenRouter's own record: `GET /api/v1/generation?id=<generation_id>` returned `native_tokens_completion:
15000`, `provider_name: "Reka"`. Neither the model's catalogue entry nor its endpoint list predicts the
ceiling a given call actually gets — only the generation record says what happened.

**Pin with `provider_order` + `provider_allow_fallbacks=False`, and pin to SLUGS.** The order entries are
routing slugs — the part before the `/` in an endpoint's `tag` (`deepinfra/fp8` → `deepinfra`) — never the
`provider_name` display string (`"DeepInfra"`). A display name is not rejected as malformed; it matches no
route, and with fallbacks off the call returns **`ModelNotFound`**, which reads as if the model itself were
gone.

**Once pinned, the ROUTE's cap binds, not the model's.** `z-ai/glm-5.3-flash` advertises 131,072 as a
model while its `nextbit` endpoint advertises 128,000. Asking a pinned route for more than it serves leaves
OpenRouter with nothing matching the request, and it answers `404 No endpoints found for <model>` — again
reading as "this model does not exist" rather than "your ceiling and your pin disagree". Take the cap from
the same endpoint you took the slug from.

**One pinned route cannot carry a concurrent run.** With fallbacks off, a `429` has nowhere to go, so it
retries into the same wall until the attempts are spent: three 429s on a preflight ping alone, then a
timeout, and a whole wave produced zero captures while the same call issued on its own succeeded in 221 s.
Pin to a short ORDERED LIST (three routes that all clear the output you need, budget held to the smallest
of their caps) rather than to one host — the requirement is that every call run under a KNOWN ceiling, not
that every call reach the same machine. Record `last_upstream_provider` on every row regardless, so a pin
that has quietly stopped applying is visible in the results rather than assumed from the request.

**Choosing the pin by ADVERTISED cap is a heuristic; verify it from the rows you already keep.** The point
above is that advertised is not enforced, so picking the smallest advertised cap that clears your need
inherits exactly that unreliability — a pin that had landed on Reka would look right everywhere except in
the output. The verification is cheap: a row with `finish_reason == "length"` whose output sits well below
the cap its pinned route advertises is that route enforcing less than it claims. Checking WHICH provider
served (route drift) is a different check and does not imply this one; keep both.

**Do not pin a model served from ONE endpoint in total.** The pin cannot improve reproducibility — there
is nothing to choose between — while `allow_fallbacks=False` still switches off OpenRouter's own retry.
Measured: `qwen/qwen3.8-flash` had a single endpoint and emitted 50,466 and 70,783 tokens cleanly while
unpinned, then failed on `429` as soon as it was pinned to that same endpoint. Still hold the budget to that
endpoint's cap, which is the one that binds. Decide from the endpoint list as it stands at run time, never
from a note like this one: two days later the same model listed two endpoints (alibaba, makora). The opposite case — one QUALIFYING endpoint among several —
must stay pinned: unpinned, the call can land on a route too small to hold the answer.

**Match a served row to its route by display name, not by lower-casing the slug.** `provider.order` takes
the slug (`sail-research`) while a served row records the display name (`Sail Research`), so comparing the
two by case-folding happens to work for `NextBit`/`nextbit` and reports drift for every provider whose name
carries a space or a hyphen. Record the slug → display-name pairs from the same `/endpoints` response the
pin came from.

**Never round a measured need to a comfortable number.** Keep the figure the captured rows show, per model.
Rounding 57,646 up to 64,000 feels harmless, and it is the same move as capping a timeout at 20 minutes
while the measured range in the very same comment reads 25,000-70,000 tokens — which killed every capture
from the model that needed 39. A round number is not evidence, and this is the failure that recurs most.

**Size the request timeout from what arrives, not from the ceiling.** `_timeout_for` derives a per-request
timeout from `max_tokens` at a pessimistic 30 tok/s, which is right in direction: a name-based heuristic
cannot see how much output was asked for, and a `z-ai/glm-5.3-flash` asked for 54,853 tokens once got the
240 s default and died in a ReadTimeout storm on every capture. But `max_tokens` is a ceiling, and deriving
a WAIT from it treats it as a prediction of how much the model will say. A 128,000-token request derives
71 minutes per stalled attempt, with the retry count behind it. Hence `_max_derived_timeout_s`, and hence
the way it is sized: the cap must clear the largest answer that actually ARRIVES. Set to 20 minutes on
first writing, it killed every capture from the one model that emits 70,783 tokens and needs 39. The
largest clean emission across the fleet is 85,694 (`finish_reason="stop"`), needing 2,856 s, so the cap is
3,000 s. Only the derived half is clamped — a slow-tier model keeps whatever `_get_timeout` grants it.

Neither the name nor `max_tokens` tells how long a model thinks before its first word, and nothing arrives
meanwhile. A request with an effort of `medium` or more, or to a model that thinks unasked, therefore waits
for at least 20 minutes, on xAI for the hour that its documentation asks for. DeepSeek sends signs of life
while it thinks and needs no such time. The connection itself has 10 seconds in every case.

**Stream a long generation: `generate_stream`, not `generate`.** A non-streamed call receives its answer only
at the end, so its read timeout has to cover the whole generation, and no sizing of that timeout rescues a
route that is merely slow. Measured: `qwen/qwen3.8-flash` pinned to alibaba spent three non-streamed attempts
of 50 to 60 minutes each and got nothing back (one ran past the 3,000 s cap, so something kept the
connection alive); streamed, the same model on the same route answered both articles cleanly, 61,686 and
89,240 output tokens. The timeout then bounds only the silence between deltas, and reasoning deltas keep
arriving while the model thinks. A stream also keeps what arrived when it dies — `deepseek/deepseek-v3.2` on
phala/streamlake/alibaba stalled mid-answer twice, after 1,316 and 44,598 characters. Those two measurements
were taken before `5969eff` passed the derived timeout to the streaming path, so they were confounded with the
240 s name-derived default; re-measured afterwards with 3,348 s of patience, Phala streamed 13,957 characters,
went silent, and left no generation record for `/api/v1/generation` to return — a real route-side stall, this
time with evidence that separates it from a model still thinking. Accumulate the chunks in
a plain loop (a comprehension, as ruff's PERF401 suggests, loses every chunk already received when the stream
raises) and store them apart from the complete response, so a cut-off answer is archived without being scored
as a whole one. `generate_stream` records usage and `generation_id` after the stream closes, and raises
`LLMTruncationError` carrying `partial_text` on `finish_reason="length"`.

**A per-model figure, never one number for the fleet.** The same mistake recurs at three levels — the
output ceiling, the route pin, and the expected emission — and it fails identically each time. A single
fleet-wide "largest output this task needs" is either too small for the biggest arm (34,000 was, by 2.5x,
cutting the model that emits 85,694) or too demanding for the rest (requiring 85,694 of every route drops a
model whose own largest clean answer is 36,561 and whose endpoints cap at 64,000). Keep a measured figure
per model, defaulting an unmeasured one to the fleet maximum: admitting a route that then truncates costs
the capture, while demanding too much room only narrows the fleet, and that is the cheaper error.

**Some routes return no `finish_reason` at all.** A completed generation via Phala reported
`finish_reason: None`, `native_finish_reason: None` and `total_cost: 0` in OpenRouter's own generation
record, with real token counts. On such a route the usual "was this answer complete or cut off" test is
simply unavailable, so a short answer cannot be distinguished from a truncated one — worth knowing before
scoring a model low on a route that will not say.

**Telemetry to keep on failures too.** A truncated or errored call has already burned its input and
reasoning tokens and has already been billed. Discarding its telemetry records it at zero, so a wave that
fails a lot reads as CHEAPER than one that works: measured, 142 of 253 captures were failures and every one
carried cost 0, while one error message itself reported 5,741 reasoning tokens spent on the call it was
reporting. Any spend cap comparing accumulated cost against a limit goes quiet in exactly that case.

## Adding a new provider

Each provider is a `(module_path, class_name)` entry in `_PROVIDER_MODULES` (`factory.py`), lazily imported so a project that only uses one provider doesn't pay import cost for the other six's SDKs. A new provider implements the `LLMProvider` interface in `base.py` and registers itself the same way — see `anthropic_provider.py` as the reference implementation.
