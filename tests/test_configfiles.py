"""Round-trip and read behaviour of ``pyutilz.text.strings.configfiles``: base64 encoding by default,
literal coercion on read, section prefixing, append versus replace on write, and the failure returns."""

from __future__ import annotations

import base64
import logging

import pytest

from pyutilz.text.strings.configfiles import read_config_file, write_config_file


@pytest.fixture
def ini_path(tmp_path):
    return str(tmp_path / "settings.ini")


class TestWriteThenRead:
    def test_base64_round_trip_restores_values_and_literal_types(self, ini_path):
        values = {"count": 3, "ratio": 0.5, "flag": True, "names": ["a", "b"]}
        assert write_config_file(ini_path, values, section="MAIN") is True
        out: dict = {}
        assert read_config_file(ini_path, out, section="MAIN") is True
        assert out == values

    def test_values_are_stored_base64_encoded_by_default(self, ini_path):
        write_config_file(ini_path, {"token": "hello"}, section="MAIN")
        out: dict = {}
        read_config_file(ini_path, out, section="MAIN", encryption=None)
        assert out["token"] == base64.b64encode(b"hello").decode()

    def test_plain_mode_stores_the_value_verbatim(self, ini_path):
        write_config_file(ini_path, {"greeting": "hello"}, section="MAIN", encryption=None)
        out: dict = {}
        read_config_file(ini_path, out, section="MAIN", encryption=None)
        assert out["greeting"] == "hello"

    def test_percent_signs_survive_a_round_trip_unescaped(self, ini_path):
        write_config_file(ini_path, {"discount": "50% off"}, section="MAIN", encryption=None)
        out: dict = {}
        read_config_file(ini_path, out, section="MAIN", encryption=None)
        assert out["discount"] == "50% off"


class TestRead:
    def test_a_named_section_keeps_plain_keys(self, ini_path):
        write_config_file(ini_path, {"host": "db"}, section="DEV", encryption=None)
        out: dict = {}
        read_config_file(ini_path, out, section="DEV", encryption=None)
        assert out == {"host": "db"}

    def test_all_sections_are_prefixed_by_their_lowercased_name(self, ini_path):
        write_config_file(ini_path, {"host": "dev-db"}, section="DEV", encryption=None)
        write_config_file(ini_path, {"host": "prod-db"}, section="PROD", encryption=None)
        out: dict = {}
        assert read_config_file(ini_path, out, section=None, encryption=None) is True
        assert out == {"dev_host": "dev-db", "prod_host": "prod-db"}

    def test_variables_as_a_comma_string_select_only_those_keys(self, ini_path):
        write_config_file(ini_path, {"a": 1, "b": 2, "c": 3}, section="MAIN", encryption=None)
        out: dict = {}
        read_config_file(ini_path, out, section="MAIN", variables="a,c", encryption=None)
        assert out == {"a": 1, "c": 3}

    def test_a_missing_variable_is_stored_as_none_under_its_section_key(self, ini_path):
        write_config_file(ini_path, {"a": 1}, section="MAIN", encryption=None)
        out: dict = {}
        read_config_file(ini_path, out, section="MAIN", variables="a,missing", encryption=None)
        assert out == {"a": 1, "missing": None}

    def test_a_section_argument_of_the_wrong_type_returns_none(self, ini_path):
        write_config_file(ini_path, {"a": 1}, section="MAIN", encryption=None)
        assert read_config_file(ini_path, {}, section=5) is None

    @pytest.mark.parametrize(
        ("name", "section", "said"),
        [("absent.ini", "MAIN", "it does not exist or cannot be opened"), ("settings.ini", "NOPE", "it has no section [NOPE]"), ("absent.ini", None, "it does not exist")],
    )
    def test_what_is_not_there_is_a_failure_that_is_named(self, tmp_path, ini_path, caplog, name, section, said):
        """``if read_config_file(...)`` is how callers ask whether they have their credentials."""
        write_config_file(ini_path, {"api_key": 1}, section="MAIN", encryption=None)
        out: dict = {}
        with caplog.at_level(logging.WARNING):
            assert read_config_file(str(tmp_path / name), out, section=section, variables="api_key, mode") is None
        assert out == ({} if section is None else {"api_key": None, "mode": None})
        assert f"Nothing was read from the config file {tmp_path / name}: {said}" in caplog.text
        assert "Traceback" not in caplog.text

    def test_a_missing_variable_is_named(self, ini_path, caplog):
        write_config_file(ini_path, {"a": 1}, section="ONE", encryption=None)
        write_config_file(ini_path, {"b": 2}, section="TWO", encryption=None)
        with caplog.at_level(logging.WARNING):
            assert read_config_file(ini_path, {}, section="ONE", variables="a, b, c", encryption=None) is True
            assert read_config_file(ini_path, {}, variables="a,b,c", encryption=None) is True  # each is in one of the sections, except c
        assert caplog.messages == [f"The config file {ini_path} has no b, c in section [ONE]", f"The config file {ini_path} has no c"]

    @pytest.mark.parametrize("variables", ["api_key, mode", " api_key ,mode,", ("api_key", "mode")])
    def test_spaces_and_a_last_comma_in_the_list_do_not_matter(self, ini_path, variables):
        write_config_file(ini_path, {"api_key": 5, "mode": "x"}, encryption=None)
        out: dict = {}
        assert read_config_file(ini_path, out, section="MAIN", variables=variables, encryption=None) is True
        assert out == {"api_key": 5, "mode": "x"}

    def test_a_byte_order_mark_is_not_part_of_the_first_section(self, tmp_path, ini_path):
        """PowerShell 5.1 (``-Encoding utf8``) and the older Notepad write one, and the whole file was refused."""
        (tmp_path / "settings.ini").write_text("[MAIN]\na = 1\n", encoding="utf-8-sig")
        assert write_config_file(ini_path, {"b": 2}, encryption=None) is True
        out: dict = {}
        assert read_config_file(ini_path, out, section="MAIN", encryption=None) is True
        assert out == {"a": 1, "b": 2}


class TestTheCaseOfNames:
    def test_a_name_comes_back_as_it_was_written(self, ini_path):
        write_config_file(ini_path, {"API_KEY": 5, "Mode": "x"}, encryption=None)
        out: dict = {}
        read_config_file(ini_path, out, section="MAIN", encryption=None)
        assert out == {"API_KEY": 5, "Mode": "x"}

    @pytest.mark.parametrize("written", ["api_key", "API_KEY", "Api_Key"])
    def test_a_name_is_found_in_whatever_case_the_file_has_it(self, ini_path, written):
        """Files that an older version has written hold all names in lower case."""
        write_config_file(ini_path, {written: 5}, encryption=None)
        out: dict = {}
        read_config_file(ini_path, out, section="MAIN", variables="API_KEY,api_key", encryption=None)
        assert out == {"API_KEY": 5, "api_key": 5}

    def test_a_new_spelling_takes_the_place_of_the_older_one(self, ini_path):
        write_config_file(ini_path, {"api_key": "old", "other": 1}, encryption=None)  # pragma: allowlist secret -- made up
        write_config_file(ini_path, {"API_KEY": "new"}, encryption=None)  # pragma: allowlist secret -- made up
        out: dict = {}
        read_config_file(ini_path, out, section="MAIN", encryption=None)
        assert out == {"other": 1, "API_KEY": "new"}  # pragma: allowlist secret -- made up

    def test_the_entry_of_a_section_goes_before_the_default(self, tmp_path, ini_path):
        (tmp_path / "settings.ini").write_text("[DEFAULT]\nhost = everywhere\nport = 1\n[DB]\nHost = here\n", encoding="utf-8")
        out: dict = {}
        read_config_file(ini_path, out, section="DB", variables="host,Host,PORT", encryption=None)
        assert out == {"host": "here", "Host": "here", "PORT": 1}


class TestWriteModes:
    def test_append_merges_into_an_existing_section(self, ini_path):
        write_config_file(ini_path, {"a": 1}, section="MAIN", encryption=None)
        write_config_file(ini_path, {"b": 2}, section="MAIN", encryption=None, mode="append")
        out: dict = {}
        read_config_file(ini_path, out, section="MAIN", encryption=None)
        assert out == {"a": 1, "b": 2}

    def test_replace_discards_the_previous_contents(self, ini_path):
        write_config_file(ini_path, {"a": 1}, section="MAIN", encryption=None)
        write_config_file(ini_path, {"b": 2}, section="MAIN", encryption=None, mode="replace")
        out: dict = {}
        read_config_file(ini_path, out, section="MAIN", encryption=None)
        assert out == {"b": 2}

    def test_none_section_writes_to_main(self, ini_path):
        write_config_file(ini_path, {"a": 1}, section=None, encryption=None)
        out: dict = {}
        read_config_file(ini_path, out, section="MAIN", encryption=None)
        assert out == {"a": 1}

    @pytest.mark.parametrize("failure", ["a value that cannot be encoded", "a file that cannot be read"])
    def test_a_failed_write_leaves_every_section_as_it_was(self, tmp_path, ini_path, caplog, monkeypatch, failure):
        """The file was emptied first and then filled section by section, and a file that could not be opened was taken for an empty one."""
        for section in ("MAIN", "DB", "S3"):
            write_config_file(ini_path, {"key": section}, section=section, encryption=None)
        before = (tmp_path / "settings.ini").read_bytes()
        real_open = open

        def _locked(file, mode="r", *args, **kwargs):
            if failure == "a file that cannot be read" and str(file) == ini_path and "r" in mode:
                raise PermissionError(13, "in use", ini_path)
            return real_open(file, mode, *args, **kwargs)

        monkeypatch.setattr("builtins.open", _locked)
        value = "caf\ud83d" if failure == "a value that cannot be encoded" else "fine"
        assert write_config_file(ini_path, {"title": value}, encryption=None) is None
        monkeypatch.undo()
        assert (tmp_path / "settings.ini").read_bytes() == before
        assert f"The config file {ini_path} was not written" in caplog.text

    def test_a_variable_absent_from_the_values_is_warned_and_skipped(self, ini_path, caplog):
        with caplog.at_level(logging.WARNING):
            assert write_config_file(ini_path, {"a": 1}, section="MAIN", variables="a,nope", encryption=None) is True
        assert any("No variable nope" in rec.getMessage() for rec in caplog.records)
        out: dict = {}
        read_config_file(ini_path, out, section="MAIN", encryption=None)
        assert out == {"a": 1}


class TestEncryptionModes:
    def test_the_deprecated_xor_name_still_round_trips_and_warns(self, ini_path, caplog):
        with caplog.at_level(logging.WARNING):
            assert write_config_file(ini_path, {"k": "v"}, section="MAIN", encryption="xor") is True
        assert any("misnomer" in rec.getMessage() for rec in caplog.records)
        out: dict = {}
        assert read_config_file(ini_path, out, section="MAIN", encryption="xor") is True
        assert out == {"k": "v"}

    def test_a_value_that_is_not_base64_is_read_back_raw(self, ini_path):
        write_config_file(ini_path, {"note": "not base64 at all!"}, section="MAIN", encryption=None)
        out: dict = {}
        read_config_file(ini_path, out, section="MAIN", encryption="base64")
        assert out == {"note": "not base64 at all!"}


class TestConfigFilesSweepSurvivors:
    """The survivors of the configfiles sweep: the deprecated "xor" mode name, the default MAIN section, the messages logged
    for a bad section, a failed write and the undecodable or non-literal values, and the empty-list default of the variable
    names (configfiles.py 14-181)."""

    def test_the_deprecated_xor_mode_still_decodes_base64(self, tmp_path):
        import base64

        from pyutilz.text.strings.configfiles import read_config_file

        path = tmp_path / "old.ini"
        path.write_text("[S]\nk = " + base64.b64encode(b"hello").decode() + "\n", encoding="utf-8")
        out: dict = {}
        assert read_config_file(str(path), out, section="S", encryption="xor") is True
        assert out == {"k": "hello"}

    def test_the_default_section_of_a_write_is_main(self, tmp_path):
        from pyutilz.text.strings.configfiles import write_config_file

        path = tmp_path / "default.ini"
        assert write_config_file(str(path), {"a": 1}, encryption=None) is True
        assert "[MAIN]" in path.read_text(encoding="utf-8")

    def test_a_non_string_section_is_refused_and_logged_with_its_type(self, tmp_path, caplog):
        import logging

        from pyutilz.text.strings.configfiles import read_config_file

        path = tmp_path / "x.ini"
        path.write_text("[S]\nk = 1\n", encoding="utf-8")
        with caplog.at_level(logging.ERROR):
            assert read_config_file(str(path), {}, section=5) is None
        assert "section must be str or None, got int" in caplog.text

    def test_a_failed_write_is_logged_with_the_error_text(self, tmp_path, caplog):
        import logging

        from pyutilz.text.strings.configfiles import write_config_file

        target = tmp_path / "missing_dir" / "x.ini"
        with caplog.at_level(logging.ERROR):
            assert write_config_file(str(target), {"a": 1}) is None
        assert "No such file or directory" in caplog.text

    def test_a_value_that_is_not_base64_is_kept_with_a_debug_note(self, caplog):
        import logging

        from pyutilz.text.strings.configfiles import _maybe_b64_decode

        with caplog.at_level(logging.DEBUG):
            assert _maybe_b64_decode("abc", "key", "base64") == "abc"
        messages = [r.getMessage() for r in caplog.records if r.levelno == logging.DEBUG]
        assert any(m.startswith("Value for key is not base64-encoded, using raw string: ") for m in messages)

    def test_a_value_that_is_not_a_literal_is_kept_with_a_debug_note(self, caplog):
        import logging

        from pyutilz.text.strings.configfiles import _literal_or_raw

        with caplog.at_level(logging.DEBUG):
            assert _literal_or_raw("not a literal", "key") == "not a literal"
        messages = [r.getMessage() for r in caplog.records if r.levelno == logging.DEBUG]
        assert any(m.startswith("Value for key is not a Python literal, keeping as string: ") for m in messages)

    def test_no_variable_list_means_every_key_of_the_object(self):
        from pyutilz.text.strings.configfiles import _normalize_variables

        assert _normalize_variables([], {"a": 1, "b": 2}) == ["a", "b"]
        assert _normalize_variables(None, {"a": 1}) == ["a"]

    def test_a_non_list_of_variables_is_refused_with_its_type(self):
        from pyutilz.text.strings.configfiles import _normalize_variables

        with pytest.raises(AssertionError, match="expected list of variables, got int"):
            _normalize_variables(5, {})
