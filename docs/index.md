# pyutilz

--8<-- "README.md:badges"

--8<-- "README.md:introduction"

See the [Modules](modules.md) reference for what each sub-package does, and the guides below for the subsystems with real design decisions behind them.

## Installation

--8<-- "README.md:installation"

To build this documentation site locally: `pip install -e ".[docs]" && mkdocs serve`.

## Quick examples

**Shrink a DataFrame's memory** — auto-downcast every column to the
narrowest type that fits; typical 50-80% reduction on real-world tabular
data. Whole numbers never change; a float column becomes `float32` when its
values survive as decimals of up to 8 digits, unless you pass
`exact_float_roundtrip=True`:

```python
from pyutilz.data.pandaslib import optimize_dtypes
df = optimize_dtypes(df)
```

**Unified LLM interface across 7 providers** — same `generate()` /
`generate_json()` surface (plus `generate_stream()` on the
OpenAI-compatible providers); switch by changing one string. See the
[LLM providers guide](guides/llm_providers.md) for the full picture.

```python
from pyutilz.llm import get_llm_provider

p = get_llm_provider("openrouter", model="anthropic/claude-sonnet-4.6")
text = await p.generate("Summarise this", system="You are concise.")
```

**Per-host kernel-tuning cache** — auto-tunes which CUDA/numba/cupy
variant of a hot kernel to run, per hardware fingerprint. See the
[kernel tuning cache guide](guides/kernel_tuning_cache.md).

```python
from pyutilz.performance.kernel_tuning import KernelTuningCache, hw_fingerprint

cache = KernelTuningCache.load_or_create()
print(hw_fingerprint())
```

**Sidecar-verified pickle load** — refuses to unpickle a payload whose
`.sha256` companion is missing or mismatched. See the
[safe pickle guide](guides/safe_pickle.md).

```python
from pyutilz.core.safe_pickle import safe_dump, safe_load

safe_dump(model, "model.pkl")   # writes model.pkl + model.pkl.sha256
model = safe_load("model.pkl")  # verifies the sidecar before unpickling
```

## Security

--8<-- "README.md:security"

## License

MIT — see [LICENSE](https://github.com/fingoldo/pyutilz/blob/master/LICENSE).
