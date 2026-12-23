"""Tests for pyutilz.llm.config."""

import importlib
import importlib.util
from concurrent.futures import ThreadPoolExecutor, as_completed
from unittest.mock import patch

import pytest

pytest.importorskip("pydantic")
pytest.importorskip("pydantic_settings")

import pyutilz.llm.config as config_module


@pytest.fixture(autouse=True)
def _reset_settings_cache():
    """Every test starts from a clean cache so tests don't bleed into each other."""
    config_module.clear_llm_settings_cache()
    yield
    config_module.clear_llm_settings_cache()


class TestSettingsTTLEnvVar:
    """Regression (2026-07-21 audit round 2, LOW): ``@lru_cache`` used to cache the *one*
    ``LLMSettings()`` instance forever -- an API-key rotation never took effect without a
    process restart. ``_SETTINGS_TTL_SECONDS`` is read from ``PYUTILZ_LLM_SETTINGS_TTL_SECONDS``
    at import time, mirroring ``_retry.py``'s ``PYUTILZ_LLM_MAX_RETRIES`` pattern."""

    @staticmethod
    def _reload():
        """Return an independent copy of config_module built from its spec.

        ``importlib.reload`` would rebind the shared module's names in place (``_UNSET_ENV_FILE`` included), so
        the copy is executed without touching ``sys.modules`` or the shared object; nothing needs restoring after.
        """
        spec = importlib.util.find_spec(config_module.__name__)
        fresh = importlib.util.module_from_spec(spec)
        spec.loader.exec_module(fresh)
        return fresh

    def test_default_ttl_is_60(self, monkeypatch):
        monkeypatch.delenv("PYUTILZ_LLM_SETTINGS_TTL_SECONDS", raising=False)
        reloaded = self._reload()
        assert reloaded._SETTINGS_TTL_SECONDS == 60.0

    def test_custom_ttl_env_var_respected(self, monkeypatch):
        monkeypatch.setenv("PYUTILZ_LLM_SETTINGS_TTL_SECONDS", "5")
        reloaded = self._reload()
        assert reloaded._SETTINGS_TTL_SECONDS == 5.0

    def test_a_function_bound_before_a_reload_still_recognises_the_omitted_marker(self, monkeypatch):
        """factory.py binds ``get_llm_settings`` by name at import; a later reload must not orphan its default.

        The enum marker used to be re-minted by each reload, so the pre-reload function's default no longer matched
        the module-level ``_UNSET_ENV_FILE`` its ``is`` test reads, and the marker reached ``os.path.isfile``.
        """
        monkeypatch.delenv("PYUTILZ_LLM_ENV_FILE", raising=False)
        bound_before = config_module.get_llm_settings
        marker_before = config_module._UNSET_ENV_FILE
        reloaded = self._reload()
        assert reloaded._UNSET_ENV_FILE is marker_before
        settings = bound_before()
        assert isinstance(settings, config_module.LLMSettings)
        # bound_before() caches into the SHARED module, which is what the cache-reset contract is about.
        assert config_module._cached_env_file is None


class TestGetLlmSettingsCaching:
    def test_repeated_calls_within_ttl_return_same_instance(self):
        a = config_module.get_llm_settings()
        b = config_module.get_llm_settings()
        assert a is b

    def test_call_after_ttl_expiry_returns_new_instance(self):
        first = config_module.get_llm_settings()

        # Simulate the TTL having elapsed without actually sleeping.
        with patch.object(config_module.time, "monotonic", return_value=config_module._cached_settings_at + config_module._SETTINGS_TTL_SECONDS + 1.0):
            second = config_module.get_llm_settings()

        assert second is not first

    def test_call_before_ttl_expiry_returns_cached_instance(self):
        first = config_module.get_llm_settings()

        with patch.object(config_module.time, "monotonic", return_value=config_module._cached_settings_at + config_module._SETTINGS_TTL_SECONDS - 1.0):
            second = config_module.get_llm_settings()

        assert second is first


class TestClearLlmSettingsCache:
    def test_forces_reload_even_within_ttl(self):
        """A caller rotating an API key shouldn't have to wait out the TTL."""
        first = config_module.get_llm_settings()
        config_module.clear_llm_settings_cache()
        second = config_module.get_llm_settings()
        assert second is not first

    def test_clearing_an_already_empty_cache_does_not_raise(self):
        config_module.clear_llm_settings_cache()
        config_module.clear_llm_settings_cache()  # must not raise
        # The second clear is a no-op, not a partial reset: every cache slot stays at its empty
        # sentinel, so the next get_llm_settings() still re-reads the environment.
        assert config_module._cached_settings is None
        assert config_module._cached_settings_at == float("-inf")
        assert config_module._cached_env_file == config_module._UNSET_ENV_FILE


class TestConcurrentAccess:
    def test_concurrent_callers_within_ttl_get_the_same_instance(self):
        config_module.get_llm_settings()  # warm the cache first

        with ThreadPoolExecutor(max_workers=10) as ex:
            futures = [ex.submit(config_module.get_llm_settings) for _ in range(10)]
            results = [f.result() for f in as_completed(futures)]

        first = results[0]
        assert len(results) == 10, "every submitted caller must have returned"
        assert all(r is first for r in results)


class TestEnvFileSentinel:
    def test_a_path_spelled_like_the_old_sentinel_is_read_as_a_path(self, monkeypatch, tmp_path):
        """The "omitted" default was the string "<unset>" compared with `is`; a caller's own "<unset>" string then meant
        "omitted" when CPython interned it and a path when it did not. It is an enum member now, never equal to a str."""
        monkeypatch.setenv("PYUTILZ_LLM_ENV_FILE", str(tmp_path / "from_env.env"))
        built = "".join(["<un", "set>"])
        config_module.clear_llm_settings_cache()
        config_module.get_llm_settings(env_file=built)
        assert config_module._cached_env_file == built, "an explicit path must be taken as given, never as the omitted default"
        config_module.get_llm_settings(env_file="<unset>")
        assert config_module._cached_env_file == "<unset>"
        config_module.clear_llm_settings_cache()
        config_module.get_llm_settings()
        assert config_module._cached_env_file == str(tmp_path / "from_env.env"), "omitting env_file consults PYUTILZ_LLM_ENV_FILE"
        config_module.clear_llm_settings_cache()


class TestResolveApiKey:
    """Where a key comes from, and what the error says when there is none."""

    @staticmethod
    def _stored(value):
        from pydantic import SecretStr

        return None if value is None else SecretStr(value)

    @pytest.mark.parametrize(
        "given, stored, key", [("own", "saved", "own"), (None, "saved", "saved"), ("", "saved", "saved"), ("  ", " saved\r\n", "saved"), (" own\n", None, "own")]
    )
    def test_the_callers_key_comes_first_and_white_space_is_removed(self, given, stored, key):
        assert config_module.resolve_api_key("DeepSeek", "DEEPSEEK_API_KEY", given, self._stored(stored)) == key

    def test_the_advice_of_the_error_works(self, monkeypatch, tmp_path):
        """A .env file in the working directory is not read, so the text must not send anybody there."""
        from pyutilz.llm.deepseek_provider import DeepSeekProvider

        monkeypatch.delenv("DEEPSEEK_API_KEY", raising=False)
        monkeypatch.delenv("PYUTILZ_LLM_ENV_FILE", raising=False)
        monkeypatch.chdir(tmp_path)
        env_file = tmp_path / ".env"
        env_file.write_text("DEEPSEEK_API_KEY=from-file\n", encoding="utf-8-sig")  # with the mark that Windows editors put first
        advice = r"pass api_key=, set DEEPSEEK_API_KEY in the environment, or name a \.env file that holds it in PYUTILZ_LLM_ENV_FILE"
        with pytest.raises(ValueError, match=advice):
            DeepSeekProvider()

        assert DeepSeekProvider(api_key="given").api_key == "given"  # pragma: allowlist secret
        monkeypatch.setenv("PYUTILZ_LLM_ENV_FILE", str(env_file))
        assert DeepSeekProvider().api_key == "from-file"  # pragma: allowlist secret
        monkeypatch.setenv("DEEPSEEK_API_KEY", "from-environment")
        config_module.clear_llm_settings_cache()
        assert DeepSeekProvider().api_key == "from-environment"  # pragma: allowlist secret

    def test_the_error_says_what_is_wrong_with_the_file(self, monkeypatch, tmp_path):
        missing = tmp_path / "missing.env"
        monkeypatch.setenv("PYUTILZ_LLM_ENV_FILE", str(missing))
        with pytest.raises(ValueError) as caught:
            config_module.resolve_api_key("xAI", "XAI_API_KEY", None, None)
        assert f"(it names {missing}, which does not exist)" in str(caught.value)
        missing.write_text("OTHER=1\n", encoding="utf-8")
        with pytest.raises(ValueError) as caught:
            config_module.resolve_api_key("xAI", "XAI_API_KEY", None, None)
        assert f"(it names {missing}, which holds no XAI_API_KEY)" in str(caught.value)
