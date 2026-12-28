# pyutilz

<!-- --8<-- [start:badges] -->
[![CI](https://github.com/fingoldo/pyutilz/actions/workflows/ci.yml/badge.svg?branch=master&event=push)](https://github.com/fingoldo/pyutilz/actions/workflows/ci.yml?query=branch%3Amaster)
[![MyPy](https://github.com/fingoldo/pyutilz/actions/workflows/mypy-full.yml/badge.svg?branch=master&event=push)](https://github.com/fingoldo/pyutilz/actions/workflows/mypy-full.yml?query=branch%3Amaster)
[![Black](https://github.com/fingoldo/pyutilz/actions/workflows/black-filtered.yml/badge.svg?branch=master&event=push)](https://github.com/fingoldo/pyutilz/actions/workflows/black-filtered.yml?query=branch%3Amaster)
[![coverage](https://img.shields.io/codecov/c/github/fingoldo/pyutilz/master?label=coverage)](https://codecov.io/gh/fingoldo/pyutilz)
[![Ruff](https://img.shields.io/endpoint?url=https://raw.githubusercontent.com/astral-sh/ruff/main/assets/badge/v2.json)](https://github.com/astral-sh/ruff)
[![pre-commit](https://img.shields.io/badge/pre--commit-enabled-brightgreen?logo=pre-commit)](https://github.com/pre-commit/pre-commit)
[![Python 3.8-3.15](https://img.shields.io/badge/python-3.8%20%7C%203.9%20%7C%203.10%20%7C%203.11%20%7C%203.12%20%7C%203.13%20%7C%203.14%20%7C%203.15-blue.svg)](https://github.com/fingoldo/pyutilz)
[![types: py.typed](https://img.shields.io/badge/types-py.typed-blue.svg)](https://peps.python.org/pep-0561/)
[![License: MIT](https://img.shields.io/badge/License-MIT-blue.svg)](https://github.com/fingoldo/pyutilz/blob/master/LICENSE)
[![docs](https://github.com/fingoldo/pyutilz/actions/workflows/docs.yml/badge.svg?branch=master&event=push)](https://fingoldo.github.io/pyutilz/)
[![pandas](https://img.shields.io/endpoint?url=https://raw.githubusercontent.com/fingoldo/pyutilz/badges/pandas.json)](https://github.com/fingoldo/pyutilz/actions/workflows/pandas-matrix.yml)
[![polars](https://img.shields.io/endpoint?url=https://raw.githubusercontent.com/fingoldo/pyutilz/badges/polars.json)](https://github.com/fingoldo/pyutilz/actions/workflows/polars-matrix.yml)
[![CodeQL](https://github.com/fingoldo/pyutilz/actions/workflows/codeql.yml/badge.svg?branch=master&event=push)](https://github.com/fingoldo/pyutilz/actions/workflows/codeql.yml?query=branch%3Amaster)
<!-- --8<-- [end:badges] -->

<!-- --8<-- [start:introduction] -->
A Python utilities library covering data-frame ops, databases, web/cloud, system monitoring, parallelism, and a unified async LLM-provider interface. The core installs only what `pyutilz.core.pythonlib` and `pyutilz.system.system`, the modules nearly every other subpackage imports, need at import time (see the first row of the table below); `pyproject.toml` records the reason for each package. Everything heavier than that (scipy, Pillow, selenium, the cloud SDKs, the LLM SDKs, spaCy, ...) is opt-in through an extras group, so you install only the domains you actually use.
<!-- --8<-- [end:introduction] -->

## Installation

<!-- --8<-- [start:installation] -->
There is no release on PyPI yet, so install from the repository:

```bash
pip install "pyutilz[all] @ git+https://github.com/fingoldo/pyutilz"       # the core and the extras of [all]
pip install "pyutilz[web,llm] @ git+https://github.com/fingoldo/pyutilz"   # the core and the extras you name
pip install "pyutilz @ git+https://github.com/fingoldo/pyutilz"            # the core alone
```

| Extra | What it installs |
| --- | --- |
| none | the core: numba, numpy, pandas, joblib, portalocker, threadpoolctl, psutil, tqdm, pympler, orjson (below Python 3.13), msgspec (from Python 3.13 on), tomli (below Python 3.11) |
| `[dataframes]` | pandas, pyarrow, polars |
| `[polars-ds]` | polars, polars-ds (from Python 3.9 on); for the feature builders of `data.polarslib` |
| `[database]` | SQLAlchemy, psycopg2, pymysql, redis, filelock |
| `[web]` | selenium, undetected-chromedriver, requests, curl-cffi, setuptools (from Python 3.12 on) |
| `[cloud]` | boto3, google-cloud-storage |
| `[nlp]` | spacy (from Python 3.10 on), nltk, tiktoken, jellyfish, beautifulsoup4, inflect, emoji-data-python |
| `[llm]` | anthropic, google-genai (from Python 3.10 on), httpx, tenacity, pydantic, pydantic-settings, tiktoken, backports-zoneinfo (Python 3.8 only) |
| `[system]` | scipy, Pillow, py-cpuinfo, GPUtil, xmltodict, jellyfish, setuptools (from Python 3.12 on) |
| `[speedups]` | orjson on every Python version; the core has it below 3.13 only |
| `[stats]` | nothing: `pyutilz.stats` needs only the core |
| `[dash]` | flask, dash, dash-bootstrap-components; for `pyutilz.dev.dashlib` |
| `[prefect]` | prefect, requests; for `pyutilz.system.scheduling.prefect` |
| `[tensorflow]` | tensorflow; for `system.parallel.set_tf_gpu` alone |
| `[gpu]` | cupy; see the note below |
| `[docs]` | mkdocs-material; to build the documentation site |
| `[dev]` | pydantic, pytest, pytest-cov, pytest-benchmark, pytest-asyncio, pytest-instafail, pytest-progress, pytest-timeout, pytest-xdist, zstandard, pgvector, ipython, claude-code-sdk (from Python 3.10 on), pytest-randomly, hypothesis, jinja2, ruff, black (from Python 3.10 on), mypy (from Python 3.10 on), bandit, sqlglot (from Python 3.9 on) |

`[all]` = `pandas,polars,database,web,cloud,nlp,llm,system,stats,speedups`. It leaves out the groups below, so it does not bring what `pyutilz.dev.dashlib` or
`pyutilz.system.scheduling.prefect` need; name such an extra as well (`pyutilz[all,dash]`):

- `[dash]` -- a whole flask/dash web-server stack for one notebook-dashboard helper.
- `[prefect]` -- a full workflow-orchestration runtime with a large transitive tree.
- `[tensorflow]` -- a multi-hundred-MB ML framework used by exactly one function.
- `[polars-ds]` -- needed by two feature builders only, and without wheels for musl (Alpine) and free-threaded builds.
- `[gpu]` -- PyPI's `cupy` is sdist-only, so this extra triggers a full local NVCC build. Install
  the matching binary wheel yourself instead (`pip install cupy-cuda12x`) and skip the extra;
  nothing breaks without it, since every cupy import site is `try/except`-guarded.

`pyproject.toml`'s `all`/`gpu`/`polars-ds` comments are the source of truth for these exclusions.

For development:

```bash
git clone https://github.com/fingoldo/pyutilz.git
cd pyutilz
pip install -e ".[all,dev]"
pip install -r requirements-dev.txt   # py-ci-shared -- a git checkout, so it cannot live in [dev]
pip install pre-commit vulture yamllint uv interrogate deptry   # the hooks run them; no extras group declares them
pre-commit install                    # the push hooks need one more package, see CONTRIBUTING.md
pytest
```

Requires Python 3.8+. Tested on 3.8 through 3.15.
<!-- --8<-- [end:installation] -->

## Modules

| Sub-package          | Purpose                                              |
| -------------------- | ---------------------------------------------------- |
| `pyutilz.core`       | Core Python helpers: type handling, object loading, lazy-import proxy, version metadata, matrix utilities, FileMaker integration, sidecar-verified `safe_pickle`, content-addressable `disk_cache` (array keys hash shape, dtype and every byte of the buffer, as a blake2b leaf tree; `_HASH_VERSION` 4, so entries written under the older head/tail summary miss once) |
| `pyutilz.data`       | `pandaslib`, `polarslib`, `numpylib`, `numbalib`, `git_checkpoint_cache` (git-tracked backup + auto-restore for a machine-local cache) |
| `pyutilz.database`   | PostgreSQL/MySQL helpers, parameterised queries, identifier validation, Redis, Delta Lake |
| `pyutilz.web`        | HTTP/scraping utilities, browser automation, GraphQL, statistical proxy health-tracking, `url_guard` SSRF-style URL validation, `cached_client`, Decodo proxy provider |
| `pyutilz.cloud`      | S3 and Google Cloud Storage helpers                  |
| `pyutilz.system`     | System/hardware introspection, monitoring with timeouts, parallel execution, distributed coordination, `gpu_dispatch` backend selection, `resilience` retry/circuit-breaker/dead-letter queue, async `single_flight_cache`, `cli_logging`, hot-reloadable TOML `config` |
| `pyutilz.performance`| Per-host `KernelTuningCache` for dispatching CUDA/numba/cupy kernel variants |
| `pyutilz.text`       | String processing, Numba-accelerated similarity, AI-text humanisation, NLP tokenisers, `inflection` (swap a noun and keep its case, number agreement, by tables of any language), `secrets_scrub` redaction of credentials in logs/tracebacks |
| `pyutilz.dev`        | Logging (`logginglib`), benchmarking, dashboards, Jupyter helpers, LLM-output preservation helpers (`attempt_archive`, `persistence_sweep`, `blast_radius`), `ci_log_analyzer`, tools that take a monolith apart (`freevar_analysis`, `block_extract`, `carve_by_name`) and rewrap its comments (`reflow_prose`), `signature_models` (strict pydantic models generated from a callable's signature + a drift check). The `code_audit` scanners and the meta-test utilities have moved to [py-ci-shared](https://github.com/fingoldo/py-ci-shared) |
| `pyutilz.llm`        | Unified async interface across Anthropic, OpenAI, Google Gemini, DeepSeek, xAI Grok, OpenRouter, Claude Code |
| `pyutilz.stats`      | Numba-jitted normality testing (D'Agostino K², Anderson-Darling) |

## Quick examples

**Shrink a DataFrame's memory** — auto-downcast every column to the
narrowest type that fits; typical 50-80% reduction on real-world tabular
data (measured 2026-09-02). Whole numbers never change. A float column
becomes `float32` when its values survive as decimals of up to 8 digits:
`0.1` is then stored as the `float32` nearest to it. Pass
`exact_float_roundtrip=True` to keep every value to the last bit:

```python
from pyutilz.data.pandaslib import optimize_dtypes
df = optimize_dtypes(df)
```

**Pick the best on-disk format** — measures write/read time and file
size across every parquet/feather/pickle × snappy/lz4/zstd/gzip combo
on the head of the frame, sorted by your chosen metric:

```python
from pyutilz.data.pandaslib import benchmark_dataframe_compression
ranked = benchmark_dataframe_compression(df, head=100_000, sort_by="mean_write_size")
```

**Profile a DataFrame in one call** — per-column dtype, null/unique
counts, value distribution, automatic categorical detection. Works on
pandas and polars frames:

```python
from pyutilz.data.pandaslib import showcase_df_columns
showcase_df_columns(df, max_cat_uniq_qty=50, dropna=False)
```

**Unified LLM interface across 7 providers** — same `generate()` /
`generate_json()` / `get_account_credits()` / `check_account_limits()`
surface (plus `generate_stream()` on the OpenAI-compatible providers);
switch by changing one string:

```python
from pyutilz.llm import get_llm_provider

p = get_llm_provider("openrouter", model="anthropic/claude-sonnet-4.6")
text = await p.generate("Summarise this", system="You are concise.")

print(p.last_call_summary())
# {'generation_id': 'gen-...', 'upstream_provider': 'Anthropic',
#  'cost_usd': 0.0042, 'input_tokens': 1200, 'cache_hit_tokens': 800,
#  'native_finish_reason': 'end_turn', 'is_byok': False, ...}
```

The summary and the `last_*` attributes belong to the task that awaited the call,
so read them in the same coroutine. After `asyncio.run(p.generate(...))` or
`gather` the values of the summary are `None`, and a warning says why.

Streaming preserves token-usage tracking. `get_account_credits()` works
natively for OpenRouter and DeepSeek only; other providers raise
`NotImplementedError`. `check_account_limits()` asks an endpoint of
OpenRouter. For Anthropic, OpenAI, xAI and DeepSeek it returns the
rate-limit headers of the last answer, and raises `NotImplementedError`
before the first one. Gemini always raises it, and Claude Code asks the CLI.

**Pricing tiers.** Cache writes and long-context tiers go through one mechanism in `pyutilz.llm._pricing`: a
`Pricing` record carries an optional `cache_write` rate and an optional `LongContextTier` (prompt threshold plus
input / output / cached-input / cache-write multipliers), and `price_call()` prices one request, billing the WHOLE
request at the tier once its own prompt crosses the threshold. The tier depends on each request's prompt, so it is
charged per call and `get_session_cost()` reports it as `long_context_surcharge_usd` with a `long_context_calls`
count; `estimate_cost()` applies it as well. For the OpenAI-compatible providers `get_session_cost()` also counts, in
`calls_without_usage`, the answers that came without token counts; the totals do not include them. Tiers: Claude
Haiku 5.5 bills every rate x5 above 100K prompt tokens; xAI doubles every rate at >=200K; Gemini 3.1 Pro bills input
and cached input x2, output x1.5 above 200K; OpenAI bills input, cached input and cache writes x2, output x1.5 above
272K on GPT-5.4, 5.5, 5.6 and 6 except the `-mini` and `-nano` sizes. Cache writes: Anthropic 1.25x input (5 min) / 2x
(1 h); OpenAI 1.25x on GPT-5.6 and later, read from `cache_write_tokens` in the usage block; Gemini 4 1.25x from
2027-01-12 on, assumed for prompts of 4,096 tokens and more, because the API does not report them; OpenRouter prices
them from its catalogue per served model.

**Models come and go.** The tables of prices and limits name the pages of the vendors and the day of the last check.
A price that a vendor has announced applies from its day on. A model that a table lacks is priced as the nearest one,
and one that OpenAI, Google or xAI switches off is announced, each with one warning in the log. The default models
change with the tables: name the model that a program relies on.

**OpenRouter health-aware model selection** — two-stage lookup
(offline catalogue → concurrent live `/endpoints` health check) drops
degraded upstreams and adds live uptime, latency and throughput to each row.
`sort_by` orders the rows by a price or by one of these, with those last for
which it is not known; without it they keep the order of the catalogue.
Stage-2 is auth-gated but not billed:

```python
from pyutilz.llm import list_openrouter_models

# Cheapest healthy Claude variant under $1/1M input.
rows = list_openrouter_models(
    name_contains="claude",
    max_input_per_1m=1.0,
    sort_by="input_price",
    min_uptime=0.99,
)
top = rows[0]
print(top["id"], top["health"]["best_uptime_30m"], top["health"]["best_latency_p50_ms"], "ms p50")
```

**OpenRouter routing and request options** — constructor kwargs (hashable: tuples, and tuples of pairs for
mappings, so the factory cache keeps working), all optional and sent only when set:

| kwarg | wire field | notes |
|---|---|---|
| `provider_order`, `provider_only`, `provider_ignore` | `provider.order` / `only` / `ignore` | tuples of provider slugs, or the text of a single one |
| `provider_sort`, `provider_allow_fallbacks` | `provider.sort` / `allow_fallbacks` | `"price"`, `"throughput"`, `"latency"` |
| `provider_require_parameters` | `provider.require_parameters` | `None` (default) = automatic, see below; `True` / `False` = always / never |
| `provider_data_collection` | `provider.data_collection` | `"allow"` or `"deny"`, checked at construction |
| `provider_zdr` | `provider.zdr` | zero-data-retention endpoints only |
| `provider_quantizations` | `provider.quantizations` | e.g. `("fp8", "bf16")` |
| `provider_max_price` | `provider.max_price` | e.g. `(("prompt", 1), ("completion", 2))`, USD per 1M tokens |
| `provider_preferred_min_throughput`, `provider_preferred_max_latency` | `provider.preferred_*` | a number, or percentiles `(("p90", 50),)` |
| `models_fallback` | `models` | limits (`max_output_tokens`, `context_window`) become the minimum across the list; the cost estimate prices each call at the model that served it |
| `enable_web_search`, `web_search_engine`, `web_search_max_results` | `plugins: [{"id": "web", ...}]` | citations land in `last_web_search_citations`, streamed calls included; a `:online` model suffix also works |
| `pdf_engine` | `plugins: [{"id": "file-parser", "pdf": {"engine": ...}}]` | `"mistral-ocr"`, `"cloudflare-ai"`, `"native"` |
| `transforms` | `transforms` | `("middle-out",)`, opt-in: it DROPS prompt content to fit the context |
| `anthropic_top_level_cache` / `system_cache_control` | top-level `cache_control` / a `cache_control` breakpoint on the system prompt | the breakpoint form is what Gemini needs |
| `extra_body` | merged into every request | `seed`, `user`, `stop`, `logprobs`, `verbosity`, ... |

Automatic `require_parameters`: sent as `true` when the request carries `response_format` or asks the model to
reason (an effort or a budget) AND the catalogue lists every parameter in the body for that model. The first half is
the accurate default: without it OpenRouter may route to an endpoint that silently drops the schema or the reasoning
request. The second half keeps it safe: the flag filters on every parameter, so a model whose catalogue lacks one we
send (o-series and `temperature`) would otherwise have no endpoint left.

Per call, `generate()` / `generate_stream()` on every OpenAI-compatible provider accept `tools=`, `tool_choice=`
(tool calls are read from `last_tool_calls`) and `extra_body=` (merged last; a dict value merges one level into an
existing one, so `extra_body={"provider": {"zdr": True}}` adds to the routing block). A `json_schema` without `strict`
is sent with `strict: true`; an explicit `strict: False` is sent as given and leaves `last_json_schema_applied` False.
An upstream failure after generation started (OpenRouter's mid-stream error event, or `finish_reason: "error"`) raises
`LLMStreamInterruptedError` with the fragment in `partial_text`, instead of returning it as an answer.

**Thinking (every provider)** — `thinking=` takes `True` or `False`, a level (`"low"`, `"medium"`, `"high"`, ...) or a
number of tokens. The number is the budget where the API has one: OpenRouter, Claude up to 4.5, Gemini 2.5 and Claude
Code, within the limits of the model. Elsewhere the nearest level is sent, and one warning for each model names it.

**Errors, retries and cache keys (every provider)** — every provider error derives from `LLMProviderError`
(`from pyutilz.llm import ...`): `LLMTruncationError` (output limit hit; `partial_text`), `LLMStreamInterruptedError`
(upstream failed after generating; `partial_text`, `code`, `retryable`), `JSONParsingError` (also for JSON nested too
deep to decode), `LLMRefusalError`, `LLMSafetyBlockError`, `LLMUnparseableResponseError`. An error of the HTTP client
or of a vendor's SDK that ends a call is an `LLMProviderError` too, with the status of the reply in
`details["status_code"]`; it is still an instance of its own class, so `except httpx.HTTPStatusError` keeps working.
Transient failures are retried with backoff, or after the server's `Retry-After` when that is longer, up to
`PYUTILZ_LLM_MAX_RETRIES` attempts (default 50, 0 = unlimited), within a total per-call deadline
`PYUTILZ_LLM_MAX_CALL_SECONDS` (default 7200 s, 0 = none; checked between attempts only, so a long stream is never cut)
and at most `PYUTILZ_LLM_MAX_CONSECUTIVE_TIMEOUTS` read timeouts in a row (default 3, 0 = no cap); HTTP 402 gets
`PYUTILZ_LLM_BILLING_GRACE_SECONDS` (default 300). A status that waiting does not change, such as 401, 404 or 413, ends
the call at once, with the reason that the server gave. `generate_json(..., json_schema=...)` constrains output where
the provider supports it, and `generate_batch` forwards each request's `images`, `thinking`, `json_mode` and
`json_schema`. `provider.route_fingerprint()` is a SHA-256 over the provider, the model and every option that changes
what answers or what it is asked (the routing options of OpenRouter, live search of xAI, cached content and candidates
of Gemini), for keying response caches and benchmark results: equal configurations give equal keys, and credentials
never enter it. A provider can be used from successive `asyncio.run` calls: each event loop gets a semaphore and an
HTTP client of its own, with the same proxy, certificates and headers, and its end closes the client.

**Statistical proxy health tracking** — bans a port only when its
error rate is `ban_rate_multiplier` × the cohort average (computed
across peers with enough data). Survives noisy proxies that
occasionally fail and bans ports that genuinely broke:

```python
from pyutilz.web.proxy.base import PortHealthTracker

tracker = PortHealthTracker(min_requests=30, ban_rate_multiplier=2.0,
                             ban_duration=900.0)
tracker.report_success(port_offset=1)
tracker.report_error(port_offset=2)
port = tracker.pick_port(port_range=10_000)        # random non-banned offset
print(tracker.stats())                              # banned_count + averages
```

**Strip the AI fingerprint from generated text** — removes hedging openers
("Certainly!"), filler phrases ("It's worth noting that", "In conclusion,")
and self-praising asides ("(more idiomatic)"), and replaces overused
vocabulary ("delves into" → "looks into", "utilizes" → "uses"). Words that
belong to the sentence stay ("No problem was found"), and so do code, links
and file names. Em-dashes and smart quotes are the job of `fix_dashes`,
which `humanize` calls:

```python
from pyutilz.text.humanizer import humanize, strip_ai_patterns, introduce_typos

cleaned = strip_ai_patterns(llm_output)
typo_aug = introduce_typos(cleaned, count=3)        # adversarial dataset aug
print(humanize(llm_output, typo_count=2))            # full pipeline
```

**Numba-accelerated similarity at scale** — pre-pack a tokenised
corpus once, then run repeated batch queries with no Python overhead
in the hot loop:

```python
from pyutilz.text.similarity import SentenceSimilarityIndex

# candidates are already tokenised: list[list[str]]
tokenised = [s.split() for s in corpus]
index = SentenceSimilarityIndex(candidates=tokenised, parallel=True)
scores = index.query("query string here".split())
```

**Parallel apply, RAM-aware worker count** — one process per physical
core, or fewer when the free memory does not hold that many of the size
you name; then runs the pool with proper exception propagation:

```python
from pyutilz.system.system import get_max_affordable_workers_count
from pyutilz.system.parallel import applyfunc_parallel

n = get_max_affordable_workers_count(reservedCores=1, ram_per_worker_gb=4)
# iterable is a list of per-call arg tuples (passed to func via starmap);
# return_dataframe=False for scalar/list results (True concatenates
# per-call pandas Series/DataFrame results instead).
results = applyfunc_parallel(iterable=inputs, func=expensive_fn, n_jobs=n,
                              return_dataframe=False)
```

**System & hardware introspection in one call** — CPU info (via
py-cpuinfo + WMI on Windows / lscpu on Linux), free disk space,
NVIDIA GPU stats, RAM, active power plan, external IP address (the only
part that asks a server on the internet); each part has its own flag:

```python
from pyutilz.system.system import get_system_info

info = get_system_info(
    return_usage_stats=True,
    return_hardware_info=True,
    return_network_info=True,
)
```

**Per-host kernel-tuning cache** — when a project ships multiple CUDA / numba / cupy variants of the same hot numerical kernel, the "best" choice depends on the live GPU. Hardcoded thresholds stop being correct as soon as the package runs on a different cc. This module stores empirically-measured `(variant, block_size, ...)` decisions per `hw_fingerprint` and dispatches at runtime:

```python
from pyutilz.performance.kernel_tuning import KernelTuningCache, hw_fingerprint

cache = KernelTuningCache.load_or_create()
print(hw_fingerprint())                # processor, GPU, driver and library versions: "cpu_intel-core-i7-7700hq_p4l8_f28_gpu_nvidia-geforce-gtx-1050-ti_cc6.1_..."

# Project-side tuner emits per-region winners; pyutilz only stores them.
cache.update("joint_hist_batched", axes=["n_samples", "joint_size"], regions=[
    {"n_samples_max": 200_000, "joint_size_max": 25, "variant": "shared", "block_size": 256},
    {"n_samples_max": None,    "joint_size_max": None, "variant": "shared", "block_size": 512},  # catch-all
])

# Runtime dispatch:
region = cache.lookup("joint_hist_batched", n_samples=1_000_000, joint_size=100)
launch_kernel(variant=region["variant"], block=region["block_size"])
```

One file per host, `~/.pyutilz/kernel_tuning/h-<digest>/tunings.jsonl` (override the folder via `$PYUTILZ_KERNEL_CACHE_DIR`): a tuning is one line, appended under an operating-system lock, so concurrent writers can never revert each other's fresher entry. Provenance (CUDA driver/runtime, cupy/numba/numpy versions, GPU summary) auto-stamped; stale entries from upgraded libs are detected via `provenance_changed()`. Concrete consumer: [mlframe MRMR](https://github.com/fingoldo/mlframe) feature selection uses this for joint-histogram CUDA RawKernel dispatch (shared-mem vs global-atomic vs numba.cuda), measured 2.6× cumulative speedup at N=1M, p=30.

**Sidecar-verified pickle load** — a crashed job that gets interrupted
mid-`pickle.dump` leaves a silently-truncated file that loads without
error and fails later, far from the cause. `safe_dump`/`safe_load`
write a SHA-256 sidecar next to every pickle and refuse to load if it's
missing or doesn't match, with an atomic, Windows-safe write path. See
the [safe pickle guide](docs/guides/safe_pickle.md):

```python
from pyutilz.core.safe_pickle import safe_dump, safe_load

safe_dump(model, "model.pkl")   # writes model.pkl + model.pkl.sha256
model = safe_load("model.pkl")  # verifies the sidecar before unpickling
```

**Synchronous timeouts and slow-call alerting:**

```python
from pyutilz.system.monitoring import timeout_wrapper, log_duration

@timeout_wrapper(timeout=10, report_actual_duration=True)
def slow_api_call(): ...

@log_duration(threshold=2.0)           # only logs when call exceeds 2s
def occasionally_slow_function(): ...
```

**Parameterised SQL with identifier validation:**

```python
from pyutilz.database.db import validate_sql_identifier, safe_execute

table = validate_sql_identifier(user_input)             # raises on injection
rows = safe_execute("SELECT * FROM {} WHERE id = %s".format(table), (user_id,))  # table formatted in AFTER validation; only the value goes through the placeholder
```

## Environment variables

All of them are optional. Set them before Python starts: some are read only once, when a module is imported. Switches take `1`, `true`, `yes` or `on`.

| Variable | Default | What it does |
| --- | --- | --- |
| `ANTHROPIC_API_KEY`, `OPENAI_API_KEY`, `GEMINI_API_KEY`, `DEEPSEEK_API_KEY`, `XAI_API_KEY`, `OPENROUTER_API_KEY` | | The key of each LLM provider, unless the provider is created with a key of its own; read at that moment. |
| `PYUTILZ_LLM_ENV_FILE` | | A file with these keys. The environment comes first, and a `.env` in the working directory is not read unless it is named here. |
| `PYUTILZ_LLM_SETTINGS_TTL_SECONDS` | 60 | How long the keys that were read are used before they are read again. |
| `PYUTILZ_LLM_MAX_RETRIES` | 50 | Attempts per LLM call; 0 sets no limit. |
| `PYUTILZ_LLM_MAX_CALL_SECONDS` | 7200 | No new attempt starts after this time; 0 sets no limit. |
| `PYUTILZ_LLM_MAX_CONSECUTIVE_TIMEOUTS` | 3 | A call gives up after this many read timeouts in a row; 0 sets no limit. |
| `PYUTILZ_LLM_BILLING_GRACE_SECONDS` | 300 | How long a call is repeated while the account has no credit (HTTP 402). |
| `PYUTILZ_LLM_PROVIDER_CACHE_MAX_SIZE` | 128 | How many providers `get_llm_provider` keeps for reuse. |
| `PATHEXT` | `.COM;.EXE;.BAT;.CMD` | On Windows, the endings tried for a program that is named without one. |
| `SSL_CERT_FILE`, `SSL_CERT_DIR` | | Certificates that the HTTP clients of the LLM providers trust instead of those of certifi. |
| `PYUTILZ_OR_CATALOGUE_TTL_SECONDS` | 300 | How long the model catalogue of OpenRouter is used before it is fetched again. |
| `PYUTILZ_TOKEN_ENCODING_CACHE_MAX_SIZE` | 256 | How many models the token counter remembers the encoding of. |
| `PYUTILZ_ALLOW_UNVERIFIED_PICKLE` | off | Loads a pickle that has no `.sha256` file beside it; read on each load. See the [safe pickle guide](docs/guides/safe_pickle.md). |
| `PYUTILZ_DISABLE_GPU` | off | Kernel decisions are looked up and stored as for a machine without a GPU. An empty `CUDA_VISIBLE_DEVICES` does the same. |
| `PYUTILZ_KERNEL_CACHE_DIR` | `~/.pyutilz/kernel_tuning` | Where the measured kernel decisions are kept. |
| `PYUTILZ_KERNEL_DISABLE_SWEEP` | off | Never measures: a kernel without a stored decision runs its fallback. |
| `PYUTILZ_KERNEL_SWEEP_START_DELAY` | 10 | Seconds before a measurement in the background starts. |
| `PYUTILZ_KERNEL_SWEEP_HW_BUSY` | 0.4 | The load of the CPU or GPU, from 0 to 1, above which such a measurement waits; a value above 1 never waits. |
| `PYUTILZ_KERNEL_SWEEP_IDLE_MAX_WAIT` | 120 | The longest such wait in seconds; then it measures anyway. |
| `PYUTILZ_KERNEL_SWEEP_BUDGET_SEC` | 1800 | Seconds after which another process may take over a measurement that has not finished. |
| `PYUTILZ_KERNEL_REMOTE` | | `s3://bucket/prefix`: share the decisions between machines with the same hardware. |
| `PYUTILZ_KERNEL_REMOTE_CONNECT_TIMEOUT`, `PYUTILZ_KERNEL_REMOTE_READ_TIMEOUT` | 3, 5 | Seconds to wait for that store. |
| `OMP_NUM_THREADS`, `MKL_NUM_THREADS`, `OPENBLAS_NUM_THREADS`, `NUMBA_NUM_THREADS` | | Read, not set: a change of these limits of the libraries makes the host kernels be measured again. |
| `PYUTILZ_HW_FP_REFRESH` | off | Determines the hardware fingerprint again instead of reading the stored one, for example after a new GPU driver. |

## Security

<!-- --8<-- [start:security] -->
- Database operations use parameterised queries; `validate_sql_identifier`
  rejects identifiers that don't match `^[A-Za-z_][A-Za-z0-9_]*$`.
- `subprocess` calls never pass `shell=True`.
- Bandit (`bandit -ll`) and Vulture dead-code scans run as blocking
  gates both locally (pre-commit) and in CI, triaged to zero findings.
- LLM API keys come from the environment, or from the one file that
  `PYUTILZ_LLM_ENV_FILE` names; a `.env` that happens to lie in the working
  directory is not read. `.env` is gitignored, and a
  [detect-secrets](https://github.com/Yelp/detect-secrets) pre-commit hook
  blocks accidental in-source commits.
<!-- --8<-- [end:security] -->

## Testing

Exact test counts and coverage percentages are intentionally not pinned here -- they drift with
every commit and go stale silently. The codecov badge at the top of this file carries the current line
coverage; for the current test count
run `pytest --collect-only -q`. See [TESTING.md](TESTING.md) for the static meta-test suite,
live LLM tests, and how to run with coverage.

```bash
pytest                                 # full suite
pytest --run-live -m live              # live LLM smoke tests (real API calls, opt-in)
```

## Contributing

See [CONTRIBUTING.md](CONTRIBUTING.md) for development setup, code style
(`black` + `ruff`, line length 160), testing requirements, and the
pull-request process.

## Deferred work

### Meta-test infrastructure

- Standalone GitHub Actions workflow surfacing meta-test status as a
  separate PR badge (CI runs the meta-tests inside its test job, so a
  failure is red there without a name of its own).
- Recurring auto-PR scanning every `_USER_DEFERRED_*` set across the
  meta-test suite, sorted by ease-of-fix.
- Mutation testing on the meta-tests themselves to surface assertions
  whose value doesn't actually depend on what's being checked.

### LLM provider matrix

Remaining items from the 2026-05-07 audit are entire new API families;
each needs an explicit shape decision (persistence semantics, polling
patterns, separate auth keys) best made with a concrete use case:

- **Anthropic Files API**: upload a document or an image once and name it
  in many requests.
- **OpenAI Organisation usage API** (`/v1/organization/usage`,
  `/costs`) — opt-in `admin_api_key=` knob complementing the existing
  per-call rate-limit-header capture. Plus Responses API beta, Batches
  API, Files API.
- **Gemini `cachedContents` full lifecycle** — Gemini's 90% input-token
  discount is the largest unrealised cost saving in this provider; we
  currently only thread the resource name through `generate()`. Plus
  Files API for caching large PDFs / videos.
- **DeepSeek FIM endpoint** (`/beta/completions` with prefix + suffix)
  for IDE-plugin use cases.
- **xAI deferred chat completions** (async-poll for very long
  generations) and image generation.

Out of scope by design: Anthropic Admin `/cost_report` (needs separate
admin key); Gemini Cloud Billing API (separate GCP service-account
auth); OpenAI deprecated `/credit_grants` (endpoint removed); xAI
management API balance (does not exist); OpenRouter `/credits/coinbase`
(niche).

## License

MIT — see [LICENSE](LICENSE).
