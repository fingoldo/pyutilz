"""``core.retry_after``: the wait that a ``Retry-After`` header asks for, read from a value that the other side controls."""

from __future__ import annotations

import math

import pytest

from pyutilz.core.retry_after import retry_after_seconds

# 2026-10-21 07:28:00 UTC
_DATE = "Wed, 21 Oct 2026 07:28:00 GMT"
_DATE_AS_TIMESTAMP = 1792567680.0


class TestSeconds:
    @pytest.mark.parametrize("raw, seconds", [("7", 7.0), (" 2.5 ", 2.5), (3, 3.0), ("0", 0.0), ("-0", 0.0)])
    def test_a_number_is_the_wait(self, raw, seconds):
        assert retry_after_seconds(raw) == seconds

    @pytest.mark.parametrize("raw", [None, "", "soon", "nan", "-1", "-inf", "²", "1 minute", b"\xff"])
    def test_what_is_no_wait_counts_as_no_header(self, raw):
        assert retry_after_seconds(raw) is None
        assert retry_after_seconds(raw, max_seconds=60) is None

    def test_a_long_wait_is_cut_to_the_limit(self):
        assert retry_after_seconds("999999999", max_seconds=60) == 60
        assert retry_after_seconds("60", max_seconds=60) == 60
        assert retry_after_seconds("59", max_seconds=60) == 59

    @pytest.mark.parametrize("raw", ["inf", "Infinity", "1e999"])
    def test_an_endless_wait_is_the_limit_or_nothing(self, raw):
        assert retry_after_seconds(raw, max_seconds=60) == 60
        assert retry_after_seconds(raw) is None


class TestDate:
    def test_a_date_is_read_only_on_request(self):
        assert retry_after_seconds(_DATE, now=_DATE_AS_TIMESTAMP - 90) is None
        assert retry_after_seconds(_DATE, accept_http_date=True, now=_DATE_AS_TIMESTAMP - 90) == 90

    def test_a_date_that_has_passed_means_no_wait(self):
        assert retry_after_seconds(_DATE, accept_http_date=True, now=_DATE_AS_TIMESTAMP + 5) == 0

    def test_a_date_far_ahead_is_cut_to_the_limit(self):
        assert retry_after_seconds(_DATE, accept_http_date=True, max_seconds=60, now=_DATE_AS_TIMESTAMP - 86400) == 60

    def test_a_date_with_an_unknown_zone_is_taken_as_utc_and_not_as_local_time(self):
        assert retry_after_seconds("Wed, 21 Oct 2026 07:28:00 -0000", accept_http_date=True, now=_DATE_AS_TIMESTAMP - 90) == 90

    def test_the_clock_of_the_machine_is_the_default(self):
        waited = retry_after_seconds("Wed, 21 Oct 2099 07:28:00 GMT", accept_http_date=True)
        assert waited is not None and math.isfinite(waited) and waited > 0

    @pytest.mark.parametrize("raw", ["soon", "Wed, 99 Oct 2026 07:28:00 GMT", "Wed, 21 Oct 2026 77:28:00 GMT", ""])
    def test_a_date_that_cannot_be_read_counts_as_no_header(self, raw):
        assert retry_after_seconds(raw, accept_http_date=True) is None
