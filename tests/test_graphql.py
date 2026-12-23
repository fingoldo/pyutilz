from unittest.mock import MagicMock

import pytest

from pyutilz.web.graphql import text_to_graphql, beautify_gql_query, connect, execute


class TestTextToGraphql:
    def test_basic_replacement(self):
        # Regression test: the previous assertion (`== "line1\\nline2"`) was tautologically true
        # regardless of whether the function did anything, since the raw-string input
        # r"line1\nline2" and the non-raw expected value "line1\\nline2" are the textually
        # identical 2-character backslash-n sequence -- confirmed the old implementation was a
        # complete no-op and this test still passed. A literal backslash-n must become a
        # DOUBLED backslash followed by n (3 characters: \, \, n) so a GraphQL/JSON parser reads
        # it back as the literal 2-char sequence \n, not a real newline escape.
        assert text_to_graphql("line1\\nline2") == "line1\\\\nline2"
        assert len(text_to_graphql("line1\\nline2")) == len("line1\\nline2") + 1

    def test_no_op_when_no_backslash(self):
        assert text_to_graphql("hello world") == "hello world"

    def test_empty_string(self):
        assert text_to_graphql("") == ""

    def test_multiple_backslashes(self):
        assert text_to_graphql("a\\b\\c") == "a\\\\b\\\\c"


class TestBeautifyGqlQuery:
    def test_removes_comments(self):
        query = "query {\n  field # this is a comment\n}"
        result = beautify_gql_query(query)
        assert "#" not in result
        assert "field" in result

    def test_collapses_closing_braces(self):
        query = "query {\nfield {\nvalue\n}\n}"
        result = beautify_gql_query(query)
        assert "}\n}" not in result
        assert "}}" in result

    def test_strips_whitespace(self):
        query = "  query {  \n   field   \n  }  "
        result = beautify_gql_query(query)
        lines = result.split("\n")
        assert lines, "beautify_gql_query returned an empty query"
        for line in lines:
            assert line == line.strip()

    @pytest.mark.parametrize(
        "literal",
        ['"C#FFF"', '"a \\" # b"', '"\\\\"', '""', '"""one # two\n\n    three\n  }\n}"""', '"""with \\""" # inside"""'],
    )
    def test_a_string_literal_keeps_every_character(self, literal):
        """A "#" begins a comment only outside a string, and the lines of a block string are part of its value."""
        query = f"query {{\n  a(b: {literal}) # a comment with a {chr(34)} in it\n  {{ c }}\n}}"
        assert beautify_gql_query(query) == f"query {{\na(b: {literal})\n{{ c }}}}"

    def test_a_quote_that_is_never_closed_does_not_protect_the_comment(self):
        assert beautify_gql_query('a: "b # c\nd # e "f"') == 'a: "b\nd'

    def test_removes_comment_only_lines(self):
        query = "query {\n# comment only\nfield\n}"
        result = beautify_gql_query(query)
        assert "comment" not in result

    def test_empty_input(self):
        assert beautify_gql_query("") == ""

    def test_multiline(self):
        query = "query {\n  a # x\n  b # y\n}\n}"
        result = beautify_gql_query(query)
        assert "a" in result
        assert "b" in result
        assert "#" not in result


class TestConnect:
    def test_sets_global_client(self):
        mock_client = MagicMock()
        connect(mock_client)
        import pyutilz.web.graphql as mod
        assert mod.client is mock_client


class TestExecute:
    def test_with_mock_client(self):
        mock_result = MagicMock()
        mock_result.to_dict.return_value = {"data": {"field": 1}}
        mock_client = MagicMock()
        mock_client.graphql.return_value = mock_result

        import pyutilz.web.graphql as mod
        mod.client = mock_client
        result = execute("{ field }")
        assert result == {"data": {"field": 1}}
        mock_client.graphql.assert_called_once_with("{ field }", variables=None)

    def test_with_none_client(self):
        # execute() always returns a dict; no connected client -> empty dict (never None).
        import pyutilz.web.graphql as mod
        mod.client = None
        assert execute("{ field }") == {}

    def test_client_raises_exception(self):
        # A client error is logged and swallowed; execute() returns {} not None.
        mock_client = MagicMock()
        mock_client.graphql.side_effect = RuntimeError("fail")

        import pyutilz.web.graphql as mod
        mod.client = mock_client
        assert execute("{ field }") == {}

    def test_client_returns_none_result(self):
        # graphql() returning None must not crash to_dict(); execute() returns {}.
        mock_client = MagicMock()
        mock_client.graphql.return_value = None

        import pyutilz.web.graphql as mod
        mod.client = mock_client
        assert execute("{ field }") == {}

    def test_query_schema_returns_dict_no_client(self):
        # query_schema() annotated -> dict; with no client it must return {} (not None).
        import pyutilz.web.graphql as mod
        mod.client = None
        result = mod.query_schema()
        assert isinstance(result, dict)
        assert result == {}

    def test_with_variables(self):
        mock_result = MagicMock()
        mock_result.to_dict.return_value = {"data": "ok"}
        mock_client = MagicMock()
        mock_client.graphql.return_value = mock_result

        import pyutilz.web.graphql as mod
        mod.client = mock_client
        result = execute("query($id: ID!){ node(id: $id) }", variables={"id": "1"})
        assert result == {"data": "ok"}
        mock_client.graphql.assert_called_once_with("query($id: ID!){ node(id: $id) }", variables={"id": "1"})


class TestGraphqlSweepSurvivors:
    """The survivors of the graphql sweep: a failing client is logged with its exception, the schema query sends the
    introspection text, and a reformatted multi-line query keeps its line breaks (graphql.py 28-40, 155-169)."""

    def test_a_failing_client_is_logged_with_its_exception_and_gives_an_empty_result(self, caplog):
        import logging

        class _Broken:
            def graphql(self, query, variables=None):
                raise ValueError("endpoint refused")

        connect(_Broken())
        try:
            with caplog.at_level(logging.ERROR):
                assert execute("{ a }") == {}
        finally:
            connect(None)
        assert "endpoint refused" in caplog.text

    def test_the_schema_query_sends_the_introspection_text(self):
        from pyutilz.web.graphql import query_schema

        sent: list = []

        class _Recording:
            def graphql(self, query, variables=None):
                sent.append(query)
                return None

        connect(_Recording())
        try:
            assert query_schema() == {}
        finally:
            connect(None)
        assert len(sent) == 1
        assert "query IntrospectionQuery" in sent[0]
        assert "__schema" in sent[0]

    def test_a_multi_line_query_keeps_its_line_breaks_when_reformatted(self):
        assert beautify_gql_query("query {\n  a\n}") == "query {\na\n}"
