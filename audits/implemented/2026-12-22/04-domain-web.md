# WEB domain audit: src/pyutilz/web (2026-12-22, commit 10d19e9)

## Summary

Read in full (every line): web/__init__.py, web/exceptions.py, web/graphql.py, web/url_guard.py, web/cached_client.py, web/browser.py (733 lines), web/proxy/__init__.py, web/proxy/base.py, web/proxy/session.py, web/proxy/ip_check.py, web/proxy/decodo.py (all logic; the ALLOWED_LOCATIONS and ALLOWED_COUNTRIES data literals were read as data), web/web/__init__.py, web/web/_common.py, web/web/fetching.py, web/web/proxy_pool.py, web/web/config.py, web/web/ipinfo.py, web/web/downloads.py.

Checked against the prior audit records (audits/implemented/2026-09-02 and 2026-09-03 domain-web items, 2026-07-21 full-audit web section, 2026-10-15 resources): the fixes for get_url UnboundLocalError, download_to_file 0-byte truncation, the 429 Retry-After path, the ipinfo redirect allow-list, the ip_check HTML-body guard, the text_to_graphql no-op, the close vs quit driver teardown, the LoginAndGetCookies recursion bound, the get_new_smartproxy re-roll and cooldown, and the proxy-auth JS escaping are all present in the current code. No regression of a dispositioned-FIXED item was found. Dispositioned WON'T FIX items (ip-api.com plain http, the scheme-only redirect guard that leaves internal hosts reachable) were not re-raised.

Reproduced with a small script (observed output quoted in each finding): WEB-1, WEB-2, WEB-3, WEB-4, WEB-5, WEB-6, WEB-7, WEB-8, WEB-9, WEB-10, WEB-14, WEB-15, WEB-16, WEB-17. The rest are "not reproduced, by reading".

Checked and found clean or out of scope: the proxy-auth extension JS escaping (json.dumps), the zip temp-file permissions and cleanup, the PortHealthTracker lock discipline and the ban arithmetic, the download_in_parallel None-response handling, the redirect-chain check in downloads, the Decodo pagination bound, the cached_client streaming size cap, and the Retry-After cap in cached_client.

**Counts by severity after verification:** P0 0, P1 4, P2 16, P3 19. Total 39, of which 14 were added by the verifier. Verdicts: CONFIRMED 36, PLAUSIBLE 2, REFUTED 1.

Original auditor count: P0 0, P1 2, P2 12, P3 11. Total 25.

**Verifier note (2026-12-22):** every finding was re-checked against the source. WEB-21 is refuted and half of WEB-24 is too; WEB-1, WEB-7 and WEB-13 were lowered. The cached_client streaming size cap, listed as clean above, is what hides truncated bodies (WEB-26). Reproductions used fake sessions, sockets and drivers; no browser was started. One check of WEB-1 let requests attempt a DNS lookup of the reserved name gate.example; no other network access took place.

## Findings

### WEB-1 (P2) Proxy credentials are spliced into proxy URLs without percent-encoding, so a password with "/" or "#" routes to the wrong host - src/pyutilz/web/proxy/decodo.py:279
- **Disposition**: RESOLVED - fixed in c5f4ad6 and a35a0b1: user name and password are percent-encoded in every proxy address (tests/web/test_decodo.py::TestAddress::test_any_password_reaches_the_gateway_as_it_is).
- **Verification**: CONFIRMED - mechanism reproduced, impact corrected. requests does not connect to a wrong host: 'p/ss' and 'p#ss' both raise InvalidURL locally, so nothing is misrouted. The exception text is 'Failed to parse: http://u:p/ss@gate.example:10001', and get_url logs exception text at WARNING (fetching.py:150), so the proxy password reaches the log. A password containing '%41' is silently decoded ('p%41s' is sent as 'pAs'). '@' works in requests. Lowered to P2.
- **Problem**: `DecodoProvider.proxy_url` builds the proxy URL by plain f-string interpolation of `c.user` and `c.password`: `return f"{c.protocol}://{c.user}:{c.password}@{c.host}:{c.base_port + offset}"`. The web-package helper `make_proxies_dict` does the same thing at src/pyutilz/web/web/proxy_pool.py:29 (`proxy_url = "%s:%s@%s:%s" % (proxy_user, proxy_pass, proxy_server, proxy_port)`) and :33. Credentials are not quoted with urllib.parse.quote(..., safe=""), so any reserved character in the password changes where the URL parser places the authority.
- **Failure scenario**: a generated password containing "/" or "#". Observed with the stdlib parser:
  ```
  p/ss -> hostname user netloc user:p username None password None
  p#ss -> hostname user netloc user:p username None password None
  p@ss -> hostname gate.example.com netloc user:p@ss@gate.example.com:10001 username user password p@ss
  ```
  With "/" or "#" the connection targets host "user" instead of the Decodo gateway, so the proxy call fails or is misrouted, and the username and password are sent to whatever host the parser extracted. The failure surfaces as a generic proxy or timeout error, so the cause is hard to see.
- **Suggested fix**: quote user and password with urllib.parse.quote(value, safe="") in both DecodoProvider.proxy_url and make_proxies_dict (decodo.py:279, proxy_pool.py:29). Regression test: a password containing "/", "#", "@" and "%" must round-trip through urllib.parse.urlsplit to the original username, password and hostname.
- **Suggested fix (verifier correction)**: quote(value, safe='') is right, but callers who already pass percent-encoded credentials would be double-encoded; note the change in the CHANGELOG. Also redact proxy URLs in the exception text that get_url logs.

### WEB-2 (P1) cached_client does not catch http.client.HTTPException, so a body cut short mid-read escapes get_json and get_text and aborts the batch - src/pyutilz/web/cached_client.py:212
- **Disposition**: RESOLVED - fixed in 44fc235: a body shorter than its declared length, or a chunked one without its end, counts as a failed attempt and is neither returned nor stored (tests/test_cached_client_replies.py::TestBodyCutShort).
- **Verification**: CONFIRMED - reproduced with a real http.client.HTTPResponse over a fake socket: a cut chunked body raised IncompleteRead out of get_json. With the default max_bytes this happens for chunked bodies only; a cut Content-Length body does not raise at all and is cached as complete, which is worse, see WEB-26.
- **Problem**: `_fetch_bytes` reads the body inside the `with urlopen_checked(...)` block (line 187, `return self._read_capped(resp, url)`), but its handler at line 212 lists only `(urllib.error.URLError, TimeoutError, OSError)`. `http.client.IncompleteRead` (raised by `resp.read(n)` when the connection closes before Content-Length is satisfied) derives from `http.client.HTTPException`, which derives from `Exception`, not `OSError`. The exception escapes the retry loop entirely and never reaches the `return None` path.
- **Failure scenario**: a remote endpoint drops the connection mid-body. Reproduced by monkeypatching urlopen_checked to return a response whose read() raises IncompleteRead:
  ```
  get_json returned ... -> escapes: IncompleteRead IncompleteRead(3 bytes read)
  ```
  The class docstring promises that a permanent failure returns None so callers can treat "no result" and "service unavailable" the same way, and that neither should abort a batch job. A single truncated response therefore aborts the whole batch, and the truncated body is not retried.
- **Suggested fix**: add `http.client.HTTPException` to the except tuple at line 212 (or catch it beside OSError) so the retry and None path applies. Regression test: a fake response whose read raises IncompleteRead on the first attempt and returns a full body on the second must yield the parsed JSON, and a permanent IncompleteRead must return None.
- **Suggested fix (verifier correction)**: fix together with WEB-26, otherwise the retry covers only chunked responses.

### WEB-3 (P2) download_to_file raises NameError on every non-2xx status because requests is only imported under TYPE_CHECKING - src/pyutilz/web/web/downloads.py:242
- **Disposition**: RESOLVED - fixed in c5f4ad6: a status outside 2xx raises WebError, so the log says 'unexpected status 404' (tests/web/test_downloads.py::TestAttemptsAndReasons::test_the_log_names_the_status).
- **Verification**: CONFIRMED - reproduced: a 503 logged "name 'requests' is not defined". The line dates from fa1aab0.
- **Problem**: downloads.py imports requests only inside `if TYPE_CHECKING:` (lines 14-15). At runtime the name `requests` is unbound in this module, but line 242 executes `raise requests.HTTPError(f"unexpected status {request.status_code} for {url}")` for any status outside 2xx that is not in exit_codes. The NameError is caught by `_try_attempt` as an ordinary attempt failure.
- **Failure scenario**: a 404 with exit_codes=() (the default). Observed with a fake 404 session and max_attempts=3:
  ```
  result False GET calls 3
  ["name 'requests' is not defined", "name 'requests' is not defined"]
  ```
  The download is retried max_attempts times with jittered sleeps (up to 10 s each by default, roughly 40 s of waiting for a 404), the logs name the wrong cause, and the intended "unexpected status 404" diagnosis is lost. The end result (False, file removed) happens to be correct.
- **Suggested fix**: import requests at runtime in the function, or raise a WebError/ValueError subclass that does not depend on the requests module. Regression test: a 404 response must produce a log line containing "unexpected status 404" and must not contain "not defined".
- **Suggested fix (verifier correction)**: use _facade.requests.HTTPError, the pattern the rest of the module follows.

### WEB-4 (P2) get_url(b_use_proxy=False) still sends the request through the previously configured proxy - src/pyutilz/web/web/fetching.py:260
- **Disposition**: RESOLVED - fixed in c5f4ad6: b_use_proxy=False sends proxies=None and never rotates or marks a proxy; the docstring says that requests still honours HTTPS_PROXY. A session made without a proxy no longer serves a request that wants one (tests/web/test_fetching_session.py::TestWithoutProxy).
- **Verification**: CONFIRMED - reproduced: b_use_proxy=False still sent proxies={'https': 'http://u:p@prox:1'}. _handle_ratelimited (fetching.py:169-176) also rotates to a new proxy whatever the flag says.
- **Problem**: `_send_request` always passes `proxies=snap.proxies` (line 260), and `snap.proxies` is whatever `_facade.proxies` holds. `b_use_proxy` is only consulted inside `_ensure_session` (line 63-66, via get_new_session, and only when a new session is created) and in `_handle_request_exception`. When a session already exists, or when get_new_session runs with b_use_proxy=False and no proxy_server, `_facade.proxies` is left untouched (fetching.py:422-440), so a proxy configured earlier by set_proxy() keeps being used.
- **Failure scenario**: set_proxy(...) is called once, then get_url(url, b_use_proxy=False) is called. Observed: the request is issued with `proxies={'https': 'http://u:p@proxy.example.com:10001', 'http': 'http://u:p@proxy.example.com:10001'}` even though the caller asked for no proxy. A caller that relies on the flag to reach a site directly (for example a metered proxy that must not be billed for an internal call) is silently routed through the metered pool.
- **Suggested fix**: when b_use_proxy is False, pass proxies=None (or {}) in _send_request and in the snapshot, or clear _facade.proxies when the flag is False. Regression test: with proxies set and b_use_proxy=False, the fake session must receive proxies=None.
- **Suggested fix (verifier correction)**: proxies=None is not enough for a direct connection, because requests then uses HTTP(S)_PROXY from the environment; decide whether that is wanted. Gate the rotation in _handle_ratelimited on ctx.b_use_proxy as well.

### WEB-5 (P2) get_url returns a response from an earlier attempt when a later attempt raised, and suppresses the "Could not get url" warning - src/pyutilz/web/web/fetching.py:362
- **Disposition**: RESOLVED - fixed in c5f4ad6: the earlier answer is still returned, which is now documented, and 'Could not get url' is logged with its status whenever the last attempt failed (tests/web/test_fetching_answers.py::TestFailedAttempts).
- **Verification**: CONFIRMED - reproduced: 429 then ConnectionError with max_retries=2 returned the 429 response and no 'Could not get url' line was logged.
- **Problem**: `res` is initialised once (line 326) and assigned only on a successful `_send_request` (line 362). When attempt N returns a retryable response (for example 429, handled by `_handle_ratelimited`, which returns False and loops) and attempt N+1 raises before or during the request, the except branch (line 365-366) does not reset `res`. The loop ends with `res` still holding attempt N's response, and line 372 (`if res is None`) is false, so neither the "Could not get url" warning nor a None return happens.
- **Failure scenario**: a fake session returns 429 on the first call and ConnectionError on the second, with max_retries=2. Observed: returned status 429, two calls, and no "Could not get url" line in the log. The caller receives a rate-limited response as if it were the final answer and may cache or parse it.
- **Suggested fix**: set `res = None` at the start of each attempt before `_send_request` (or in the except branch), so only a response from the final attempt is returned. Regression test: 429 then ConnectionError must return None and log "Could not get url".
- **Suggested fix (verifier correction)**: returning None for a final exception hides the 429 from callers that inspect it; document whichever is chosen.

### WEB-6 (P2) report_params logs POST bodies and URL query strings at INFO on blocking statuses, so login passwords and API keys reach the log - src/pyutilz/web/web/_common.py:79
- **Disposition**: RESOLVED - fixed in c5f4ad6: report_params masks the address, params, data and json as well and cuts them (tests/web/test_web_common.py::TestReportParams, tests/web/test_fetching_answers.py::TestLog).
- **Verification**: CONFIRMED - reproduced: the INFO line contained data={'password': 'hunter2'} and url=https://x/?api_key=K. <!-- pragma: allowlist secret -->
- **Problem**: `report_params` redacts proxy credentials and sensitive headers only. It logs `params`, `data`, `json` and the full `url` verbatim (lines 79-88). It is called unconditionally on the blocking-status branch (fetching.py:196, not gated on verbose) and whenever verbose is set (fetching.py:360).
- **Failure scenario**: get_url("https://x.example.com/login", data={"username": "bob", "password": "hunter2"}, blocking_statuses=(403,)) on a 403. Observed INFO line:
  ```
  url=https://x.example.com/login, proxies=None, params=None, data={'username': 'bob', 'password': 'hunter2'}, json=None, ... <!-- pragma: allowlist secret -->
  ```
  Query strings such as `?api_key=...` are logged the same way. The docstring of report_params claims the function redacts secrets before logging, which is true only for headers and proxies.
- **Suggested fix**: redact data and json values whose keys match a secret-name pattern (password, passwd, token, secret, api_key, authorization), and strip the query-string values of the url, before logging. Regression test: a blocking 403 with a password in data must not produce the plaintext password in the captured log.

### WEB-7 (P3) A Retry-After value of "nan" passes the parser and makes time.sleep raise ValueError out of get_url - src/pyutilz/web/web/_common.py:113
- **Disposition**: RESOLVED - fixed in c5f4ad6: core.retry_after returns nothing for nan (tests/web/test_fetching_answers.py::TestPauses::test_a_retry_after_that_makes_no_sense_counts_as_none, tests/test_retry_after.py).
- **Verification**: CONFIRMED - reproduced: ValueError 'Invalid value NaN (not a number)' escaped get_url. No ordinary server sends such a header, so lowered to P3.
- **Problem**: `_parse_retry_after` accepts any value float() accepts. `float("nan")` is NaN, `NaN < 0` is False, and `min(NaN, 300.0)` returns NaN (min keeps its first argument when the comparison is False). The NaN reaches `_facade.sleep` at fetching.py:181 (or :186). `_handle_ratelimited` runs from `_handle_response`, which is in the try/else of the retry loop, so the ValueError escapes get_url entirely, bypassing the retry loop and the Optional[Response] contract.
- **Failure scenario**: a 429 with `Retry-After: nan`. Observed:
  ```
  parsed nan
  sleep raises ValueError Invalid value NaN (not a number)
  ```
- **Suggested fix**: reject non-finite values (`if not math.isfinite(seconds) or seconds < 0: return None`) in _parse_retry_after. Regression test: Retry-After values "nan", "inf" and "-1" must return None or a clamped finite value and never NaN.

### WEB-8 (P2) The redirect guard keeps Authorization and Cookie headers when a redirect downgrades https to http on the same host - src/pyutilz/web/url_guard.py:85
- **Disposition**: RESOLVED - fixed in 44fc235: credentials stay on the scheme, host and port they were given for; only the step from http to https of the same host keeps them (tests/test_url_guard.py::TestRedirectHops::test_a_credential_stays_on_the_connection_it_was_given_for).
- **Verification**: CONFIRMED - reproduced: after a redirect from https://same.host to http://same.host the new request still carried Authorization.
- **Problem**: `_CheckedRedirectHandler.redirect_request` strips sensitive headers only when `old_host != new_host` (line 85). Host equality is compared on netloc, which ignores the scheme. A same-host downgrade from https to http is therefore treated as "same host" and the credentials are re-sent in plaintext on the new hop. The class docstring describes the rule as "cross-host", and the scheme check that runs before it (require_http_url) allows http.
- **Failure scenario**: an https API request with `headers={"Authorization": "Bearer T"}` gets a 302 to `http://same.host/...`. Observed:
  ```
  headers after downgrade: {'Authorization': 'Bearer T'}
  headers cross host: {}
  ```
  The bearer token then travels over cleartext HTTP. The same handler is used by ipinfo and cached_client.
- **Suggested fix**: also strip sensitive headers when the scheme changes from https to http (compare (scheme, netloc) instead of netloc alone, or refuse the https-to-http hop outright, as downloads.py already does). Regression test: https to http on the same host must drop Authorization.
- **Suggested fix (verifier correction)**: strip on any https to http change; http to https on the same host must keep the headers, as the class docstring promises.

### WEB-9 (P2) get_external_ip returns any 200 body that contains a dot or colon, including an HTML page - src/pyutilz/web/web/ipinfo.py:94
- **Disposition**: RESOLVED - fixed in c5f4ad6: only what ipaddress accepts is returned, otherwise the next provider is asked (tests/web/test_ipinfo.py::TestExternalIp::test_the_next_provider_is_asked_and_the_log_names_the_first).
- **Verification**: CONFIRMED - by reading ipinfo.py:93-95: any 200 body containing '.' or ':' is returned.
- **Problem**: after a 200 status, the body is accepted as the IP when `"." in res or ":" in res` (line 94). That test is far looser than the shape check used by proxy/ip_check.py (`_IP_SHAPE_RE`, whose fix for the same class of bug is dispositioned in audits/implemented/2026-09-03 F22). A captive portal or gateway that answers 200 with an HTML page returns the page text as "the external IP".
- **Failure scenario**: the provider answers with an HTML page. Observed:
  ```
  get_external_ip -> <html><body>Service unavailable. Contact your administrator.</body></html>
  ```
  Callers that log or compare this value as an IP get garbage, and a proxy check that uses it can misreport.
- **Suggested fix**: validate the stripped body with ipaddress.ip_address (or the _IP_SHAPE_RE shape from proxy/ip_check.py) and continue to the next provider when it does not match. Regression test: an HTML 200 body must not be returned and the next provider must be tried.

### WEB-10 (P2) get_ipinfo(use_urllib=True) lets a JSON decode error escape, while use_urllib=False returns None for the same failure - src/pyutilz/web/web/ipinfo.py:183
- **Disposition**: RESOLVED - fixed in c5f4ad6: reading, decoding and parsing are inside the try, and every failure is None (tests/web/test_ipinfo.py::TestIpInfo::test_every_failure_is_none).
- **Verification**: CONFIRMED - by reading line 183, and a TimeoutError raised by resp.read() on the same line was observed to escape as well.
- **Problem**: in the use_urllib=True branch, `json_loads(resp.read().decode("utf8").strip())` (line 183) is outside any try. Only the urlopen call is wrapped (lines 174-180). In the use_urllib=False branch, the JSON decode is wrapped and returns None (lines 191-195). The two branches of the same public function therefore have different failure contracts. get_country_by_ip hides this by catching everything, but direct callers do not.
- **Failure scenario**: a 200 response with a non-JSON body (captive portal, HTML error page). Observed:
  ```
  get_ipinfo(use_urllib=True, url=...) -> escapes: JSONDecodeError unexpected character: line 1 column 1 (char 0)
  ```
  The comment at lines 184-187 says the function was made to return None on every failure "for the same 'the request failed' outcome".
- **Suggested fix**: move the decode into the same try block and return None on decode errors, as the use_urllib=False branch does. Regression test: a 200 non-JSON body must return None in both branches.
- **Suggested fix (verifier correction)**: the read, the decode and the JSON parse must all move inside the try.

### WEB-11 (P2) ensure_session_is_valid stamps the session as fresh even when LoginAndGetCookies reports failure - src/pyutilz/web/browser.py:474
- **Disposition**: RESOLVED - fixed in 1caf31f: the time of the last login is kept only when the login worked (tests/web/test_browser.py::TestSession).
- **Verification**: CONFIRMED - reproduced with a stub: LoginAndGetCookies returned False, last_session_updated_at was set, and the second call did not log in again (1 login for 2 calls).
- **Problem**: `LoginAndGetCookies()` returns False when navigation fails (browser.py:712-713) or when the login state is not reached (line 717, `res`). `ensure_session_is_valid` ignores the return value and unconditionally sets `last_session_updated_at = datetime.now(timezone.utc)` on line 476. The next call within `interval_minutes` (default 10) skips the login entirely.
- **Failure scenario**: the login page is unreachable, so LoginAndGetCookies returns False. The caller's next ensure_session_is_valid call, a few seconds later, does nothing, and the caller issues authenticated requests with no cookies or with stale ones for up to 10 minutes, with no error raised.
- **Suggested fix**: stamp last_session_updated_at only when LoginAndGetCookies returns True, and otherwise raise or leave the timestamp unset so the next call retries. Regression test: a False return must leave last_session_updated_at as None and the next call must invoke login again.
- **Suggested fix (verifier correction)**: LoginAndGetCookies returns False on every call while successful_login_signs keeps its empty default (browser.py:86), so gating on the result alone would log in again on each call for users who never set it. Require successful_login_signs to be set, or treat an empty tuple as unknown and keep stamping in that case.

### WEB-12 (P2) _navigate_home restarts Selenium in an unbounded loop with no attempt cap - src/pyutilz/web/browser.py:529
- **Disposition**: RESOLVED - fixed in 1caf31f: at most 20 failures in a row, then the error of the last one is raised (tests/web/test_browser.py::TestABrowserThatDies::test_it_is_not_started_again_for_ever).
- **Verification**: CONFIRMED - now reproduced with stubs: 60 restarts happened before the script stopped the loop. The comment at line 536 claiming the restart is bounded by the surrounding loop is wrong.
- **Problem**: `_navigate_home` is a `while True:` loop. Whenever the error text contains "not reachable" or "no such window", it calls close_browser() and start_selenium() and loops again (lines 535-540). Unlike `_ensure_browser`, which gives up after 20 attempts (browser.py:516), this loop has no counter, no backoff, and no exit other than success or an unrelated error.
- **Failure scenario**: Chrome starts but every navigation reports "no such window" (for example a profile lock or a crashing renderer). The function restarts the browser forever, each cycle spawning a new chromedriver, and the caller never gets control back. Not reproduced (needs a driver); by reading.
- **Suggested fix**: share the attempt counter and cap used by _ensure_browser, raising RuntimeError after N restarts. Regression test: a fake browser_get that always raises "no such window" must raise after the cap instead of looping.

### WEB-13 (P3) CachedHttpClient cache key ignores request headers, so per-credential responses are served to other callers sharing the same tag - src/pyutilz/web/cached_client.py:128
- **Disposition**: RESOLVED - 44fc235: the key cannot know what makes two accounts different, so the class docstring now says that every account needs a tag of its own, and a test shows that this keeps their answers apart (tests/test_cached_client_replies.py, test_a_tag_for_each_account_keeps_their_answers_apart).
- **Verification**: CONFIRMED - by reading, but the class documents one JSON file per URL and tag, and the caller chooses the tag. Lowered to P3: it is a missing warning rather than a broken contract.
- **Problem**: `_cache_path(url, tag, kind)` hashes only the URL (plus the kind), not the `headers` argument of get_json/get_text (line 239 `self._cache_path(url, tag)`, and the same for get_text). The User-Agent is also not in the key. Two calls with different `Authorization` or `Accept-Language` headers, or a different API key sent as a header, share one cache entry.
- **Failure scenario**: client.get_json(url, "api", headers={"Authorization": "Bearer A"}) is followed by client.get_json(url, "api", headers={"Authorization": "Bearer B"}). The second call returns account A's cached payload, and the second caller never reaches the server. With cache_failures=True, an error for one credential is also served to the other.
- **Suggested fix**: include a stable digest of the sorted header items (or the subset of identity-bearing headers) in the key, and document that the tag alone is not a tenant boundary. Regression test: two header sets for the same URL and tag must produce different cache paths and must each reach the transport.
- **Suggested fix (verifier correction)**: including headers in the key would invalidate every existing cache entry that was stored with headers. Prefer documenting that the tag must identify the credential, or add only a digest of Authorization, Cookie and X-Api-Key when present.

### WEB-14 (P2) beautify_gql_query deletes everything after a "#" on a line, including "#" inside GraphQL string literals - src/pyutilz/web/graphql.py:162
- **Disposition**: RESOLVED - fixed in a35a0b1: string literals are set aside before comments and spaces go (tests/test_graphql.py::TestBeautifyGqlQuery::test_a_string_literal_keeps_every_character).
- **Verification**: CONFIRMED - reproduced: 'a(c: "C#F") { b }' became 'a(c: "C'.
- **Problem**: `lineparts = line.split("#")` then `res = lineparts[0].strip()` (lines 162-163) treats every "#" as the start of a comment. GraphQL string literals may contain "#", and that is not a comment.
- **Failure scenario**: `beautify_gql_query('query {\n  a(color: "C#FFF") { b }\n}')` returns the query cut off at the literal (observed output `'query {\na(color: "C\n}'`), which is a syntactically broken query sent to the server. The result is a server-side error or a wrong filter, not a local exception.
- **Suggested fix**: strip comments with a small scanner that tracks whether it is inside a double-quoted string (honouring escaped quotes and block strings), instead of split("#"). Regression test: a "#" inside a string literal must survive unchanged, and a trailing "# comment" outside a string must be removed.

### WEB-15 (P3) parse_ip_response accepts any all-digit or all-hex body as an IP, so a plain-text error code becomes the "exit IP" - src/pyutilz/web/proxy/ip_check.py:22
- **Disposition**: RESOLVED - fixed in a35a0b1: only a text that is an address counts, everything else is unknown (tests/web/test_ip_check.py::TestPlainBodies::test_non_ip_text_is_unknown, TestJsonBodies::test_a_json_body_without_a_usable_field_is_unknown).
- **Verification**: CONFIRMED - reproduced: '503' and 'deadbeef' are returned as addresses, also from the JSON branch ({"ip":"deadbeef"}).
- **Problem**: `_IP_SHAPE_RE = re.compile(r"^(?:\d{1,3}\.){3}\d{1,3}$|^[0-9a-fA-F:]+$")` (line 22) has a second alternative that matches any non-empty run of hex digits or colons. The final fallback on line 79 (`return candidate if _IP_SHAPE_RE.match(candidate) else "?"`) therefore accepts bodies that are not IPs. The JSON branch (line 69) shares the regex.
- **Failure scenario**: a 200 response with body "503", or "deadbeef", is returned as the exit IP. Observed: `parse_ip_response("503") -> 503`, `parse_ip_response("deadbeef") -> deadbeef`. get_ip then reports the proxy as working with a bogus address. Requires a 200 response with such a body, so impact is limited.
- **Suggested fix**: validate with the ipaddress module (ip_address(candidate) succeeds) rather than the regex. Regression test: "503" and "deadbeef" must map to "?", and "203.0.113.7" and "2001:db8::1" must pass.
- **Suggested fix (verifier correction)**: apply the check in the JSON branch too.

### WEB-16 (P3) _safe_int raises OverflowError on infinity, although its contract is to return a default on any conversion failure - src/pyutilz/web/proxy/decodo.py:185
- **Disposition**: RESOLVED - fixed in a35a0b1 (TestCoercion::test_a_non_integer_value_becomes_the_given_default).
- **Verification**: CONFIRMED - reproduced: OverflowError from _safe_int(float('inf')).
- **Problem**: `_safe_int` catches `(TypeError, ValueError)` (line 186) but `int(val)` raises OverflowError for an infinite float. Python's json module parses the literal `Infinity` into a float by default, so a payload carrying it reaches this path.
- **Failure scenario**: `_safe_int(float("inf"))` raises `OverflowError: cannot convert float infinity to integer`, which escapes `_parse_traffic_response` and aborts the whole traffic report. Reproduced directly.
- **Suggested fix**: add OverflowError to the caught tuple in _safe_int (and to the equivalent conversion in DecodoSubscription.from_api). Regression test: _safe_int(float("inf")) must return the default.

### WEB-17 (P3) get_new_session writes the User-Agent into the caller's template_headers dict and never removes it - src/pyutilz/web/web/fetching.py:381
- **Disposition**: RESOLVED - fixed in c5f4ad6: the template of the caller is copied, and the browser's user agent is left out with b_random_ua=False (tests/web/test_fetching_session.py::TestNewSession::test_the_template_of_the_caller_stays_as_it_is).
- **Verification**: CONFIRMED - reproduced: the caller's dict gained a 'user-agent' key, and a later b_random_ua=False session still carried it.
- **Problem**: `new_headers = _facade.template_headers` (line 381) aliases the dict the caller passed to connect(m_template_headers=...). With b_random_ua=True the code writes `new_headers["user-agent"] = ...` into that same object (line 393). The later `b_random_ua=False` branch reuses the same dict without removing the key, so the earlier user agent keeps being sent, and the caller's own dict is changed.
- **Failure scenario**: observed with a caller dict {"x-custom": "1"}: after get_new_session(b_random_ua=True) the dict holds a "user-agent" key, and after get_new_session(b_random_ua=False) the session headers still contain that user-agent. The caller's object is mutated, and `W.headers is mine` is True.
- **Suggested fix**: copy the template (dict(template_headers) or {}) before adding the user agent, and do not add it when b_random_ua is False. Regression test: the caller's dict must be unchanged after get_new_session, and a False flag must not send a user agent.
- **Suggested fix (verifier correction)**: dict(template_headers) fails on None; use dict(template_headers or {}).

### WEB-18 (P3) set_proxy stores the new credentials in module state before validating them, so a rejected call leaves the package half-updated - src/pyutilz/web/web/config.py:101
- **Disposition**: RESOLVED - fixed in c5f4ad6: set_proxy checks its arguments and draws the proxy before it stores anything (tests/web/test_web_config.py::TestSetProxy::test_a_refused_call_leaves_everything_as_it_was).
- **Verification**: CONFIRMED - by reading config.py: assignment precedes the None check.
- **Problem**: the lock block assigns proxy_user, proxy_pass, proxy_server and the port fields (lines 101-117), and only then raises ValueError when proxy_user, proxy_pass or proxy_server is None (line 118-119). The previous proxies dict stays in place, so after a failed call the state holds the new (None) credentials alongside the old proxies.
- **Failure scenario**: set_proxy(None, "pw", "host") raises ValueError, but proxy_user is now None in module state. A later get_url with b_use_proxy=True that needs a new session skips rotation silently, since get_new_session tests `if local_proxy_server:` and proxy_server may be None after a second bad call. Not reproduced end to end; by reading.
- **Suggested fix**: validate the three arguments before taking the lock, and assign state only after validation succeeds. Regression test: a rejected set_proxy call must leave proxy_user, proxy_pass and proxy_server unchanged.

### WEB-19 (P3) get_new_smartproxy's docstring says the port range is inclusive, but _pick_port excludes proxy_max_port - src/pyutilz/web/web/proxy_pool.py:54
- **Disposition**: RESOLVED - fixed in c5f4ad6: the upper port is drawn as well (tests/web/test_proxy_pool.py::TestPortPick::test_a_range_gives_every_port_from_the_first_to_the_last).
- **Verification**: CONFIRMED - by reading: int(random() * (max - min)) never reaches max.
- **Problem**: the docstring says "random port within ``[proxy_min_port, proxy_max_port]``" (line 54). `_pick_port` computes `offset = int(_facade.random() * port_span)` with `port_span = max - min` (lines 121-123), so the result lies in [min, max) and proxy_max_port itself is never chosen.
- **Failure scenario**: a pool configured as [20001, 20002] only ever yields 20001, which the docstring would lead an operator to think is a two-port pool. Documentation-only impact, but it misleads anyone sizing a pool.
- **Suggested fix**: change the docstring to [min, max) or pick `int(min) + randint(0, span)` so the upper bound is inclusive as documented. Regression test: over many draws with min 20001 and max 20002, both values must appear.

### WEB-20 (P3) get_external_ip and get_ipinfo never close the urllib response they read - src/pyutilz/web/web/ipinfo.py:93
- **Disposition**: RESOLVED - fixed in c5f4ad6: both functions close the response (tests/web/test_ipinfo.py::TestExternalIp::test_the_connection_is_closed).
- **Verification**: CONFIRMED - by reading: neither response is closed. On CPython the refcount closes it promptly, so P3 is right.
- **Problem**: `resp = urlopen(...)` (lines 84-86 in get_external_ip, 175-177 in get_ipinfo) is read with `resp.read()` and never closed; neither call uses a `with` block. Each failing or successful provider leaves a socket open until the garbage collector runs. On CPython this is prompt for refcount-zero objects, but it is not guaranteed, and the code is not portable to PyPy.
- **Failure scenario**: a long-running service calling get_country_by_ip per request holds open sockets during GC cycles, and under PyPy the file descriptors accumulate. Not reproduced; by reading.
- **Suggested fix**: wrap each urlopen result in `with ... as resp:`. Regression test: a fake response must have its close() called after read.

### WEB-21 (P3) get_external_ip silently skips a provider on an SSL certificate error with no log line - src/pyutilz/web/web/ipinfo.py:87
- **Disposition**: NOT A DEFECT - urllib wraps a certificate failure in URLError, which was logged all along; the branch was dead code and is gone since c5f4ad6 (tests/web/test_ipinfo.py, case 'certificate').
- **Verification**: REFUTED - urllib wraps a certificate failure in URLError, so the except ssl.SSLCertVerificationError branch is never reached. Observed with HTTPSConnection.connect raising SSLCertVerificationError: 3 log records, each '<urlopen error ...>', so the failure is logged with a traceback. The branch is dead code; tests/test_web_extra.py::test_ssl_error_skipped passes only because it mocks urlopen to raise the SSL error directly.
- **Problem**: `except ssl.SSLCertVerificationError: pass` (lines 87-88) discards the error without logging, while every other failure in the same loop is logged with logger.exception (line 89-90). A certificate problem on a provider (expired cert, or a MITM) is invisible.
- **Failure scenario**: the first provider presents an expired certificate and the second succeeds. Nothing is logged about the rejected certificate, so an interception attempt or an operator misconfiguration cannot be seen. A failure of all providers produces only None.
- **Suggested fix**: log the SSL error at WARNING with the provider URL. Regression test: an SSLCertVerificationError must produce a log record naming the provider.
- **Suggested fix (verifier correction)**: delete the dead branch and make that test raise URLError(SSLCertVerificationError(...)).

### WEB-22 (P3) browser.init(**params) writes any keyword into the module namespace, so a misspelled setting is accepted and silently ignored - src/pyutilz/web/browser.py:145
- **Disposition**: RESOLVED - fixed in 1caf31f: init raises TypeError for a name that is no setting (tests/web/test_browser.py::TestSettings::test_a_misspelt_setting_is_refused_and_nothing_is_set).
- **Verification**: CONFIRMED - reproduced: init(undetectible=True) created browser.undetectible and left undetectable False.
- **Problem**: `globals().update(params)` (line 145) accepts any name. A typo such as `init(proxy_sever=...)` or `init(undetectible=True)` creates a new global that no code reads, and the call returns normally.
- **Failure scenario**: init(undetectible=True) is silently a no-op, so the scraper runs in standard Selenium mode with no warning, and the detection-avoidance behaviour the caller depends on is lost. Reproduced by reading; the call succeeds with no error.
- **Suggested fix**: reject keys that are not already defined module settings (raise TypeError on unknown names, or check against an explicit allow-list). Regression test: init with an unknown key must raise.

### WEB-23 (P3) _ensure_session decides under the lock but acts outside it, so concurrent callers can each rotate the session - src/pyutilz/web/web/fetching.py:62
- **Disposition**: RESOLVED - fixed in c5f4ad6: a lock of its own around the rotation with a second look inside; a thread that finds the session replaced after a block does not replace it again (tests/web/test_fetching_session.py::TestNewSession::test_threads_that_find_the_budget_spent_together_make_one_session, TestBlocks::test_two_threads_that_run_into_the_same_block_make_one_new_session).
- **Verification**: PLAUSIBLE - the double rotation is real by reading, but the stated failure is not: a closed requests.Session stays usable because close() only clears the adapters' pools. The remaining effect is a wasted rotation and proxy draw.
- **Problem**: `need_new_session` is computed under `_state_lock` (lines 62-63), then the lock is released and `get_new_session` runs (line 66). Two threads that both see the budget exhausted each create a session and a proxy. The second `get_new_session` closes the session the first thread has just installed (fetching.py:414-418) while that thread may still be issuing a request on it, which surfaces as an exception in that thread and triggers an extra retry.
- **Failure scenario**: two workers share the module state with max_ip_queries set. At the rollover both call get_new_session, and one worker's in-flight request fails on a closed session. Not reproduced; by reading.
- **Suggested fix**: re-check need_new_session inside the lock that installs the new session, or serialise get_new_session with a dedicated rotation lock. Regression test: two threads entering _ensure_session at the rollover must create exactly one session.

### WEB-24 (P3) DecodoProvider.get_subscriptions lets a JSON decode error escape and reports the first endpoint's HTTP error as a generic failure - src/pyutilz/web/proxy/decodo.py:302
- **Disposition**: RESOLVED - fixed in a35a0b1: the error names what each endpoint answered and is chained (TestRequests::test_a_refused_key_is_named_in_the_error).
- **Verification**: CONFIRMED - half of it. The JSON part is refuted: requests declares >=2.28 and its JSONDecodeError derives from RequestException (MRO checked on 2.34.2), so line 305 catches it. The lost 401 cause is real.
- **Problem**: `data = r.json()` (line 302) sits inside the try, but the except clause at line 305 catches only `requests.RequestException`. A 200 response with a non-JSON body raises ValueError out of the method. Separately, the HTTP status of the first endpoint (for example 401 for a bad API key) is discarded when the loop moves on, so the final `ProxyFetchError("Could not fetch subscriptions from any Decodo API endpoint")` (line 312) gives no cause.
- **Failure scenario**: an invalid DECODO_API_KEY returns 401 from both endpoints. The caller sees "Could not fetch subscriptions from any Decodo API endpoint" with no mention of authentication. A captive or HTML response raises a bare JSONDecodeError instead of ProxyFetchError. Not reproduced against the live API; by reading.
- **Suggested fix**: keep the last exception or status and chain it into ProxyFetchError (raise ... from last_error), and catch ValueError around r.json(). Regression test: both endpoints returning 401 must raise ProxyFetchError whose message or __cause__ names the 401.
- **Suggested fix (verifier correction)**: only the error chaining is needed; no extra ValueError handler.

### WEB-25 (P3) Proxy rotation after a bad response or a rate limit never records the failing proxy, so it stays eligible and can be drawn again - src/pyutilz/web/web/fetching.py:121
- **Disposition**: RESOLVED - fixed in c5f4ad6: the port that failed is left out of the next draw, and the success and block marks go to the proxy that was used. A timeout or a 429 does not put a port aside like a block does: an outage of the site would take every port of a small pool out of use for a day (tests/web/test_fetching_session.py::TestRotation, TestMarks).
- **Verification**: CONFIRMED - by reading the accounting paths. A related defect: set_proxy_last_use_time at fetching.py:233 and :458 marks the live global _facade.proxies, not the snapshot the request used, so with several threads the wrong proxy gets the mark.
- **Problem**: `_rotate_proxy` (lines 121-140) asks get_new_smartproxy for a replacement, which consults `failed_dict` and `last_used_dict`, but nothing writes the failing proxy into `failed_dict`. The exception rotation (line 156) and the rate-limit rotation (line 176) both call _rotate_proxy without marking the old proxy. Only handle_blocking records a failure (fetching.py:458), and set_proxy_last_use_time is called only on success (fetching.py:233).
- **Failure scenario**: a dead port is rotated away from after a timeout. Because nothing records it, the random draw can return the same port on the next rotation, which is common when the port range is small (for example a pool of 2 to 5 ports). Not reproduced; by reading the accounting paths.
- **Suggested fix**: call set_proxy_last_use_time(failed_dict, snap.proxies) before rotating in the exception and rate-limit branches, so the cooldown applies to the proxy that actually failed. Regression test: after a timeout on port A with a two-port pool, the next rotation must return port B.
- **Suggested fix (verifier correction)**: mark snap.proxies in all four places, including the success and blocking paths.

### WEB-26 (P1) a response cut short of its Content-Length is accepted as complete and cached permanently - src/pyutilz/web/cached_client.py:171-176

- **Disposition**: RESOLVED - fixed in 44fc235 together with WEB-2 (tests/test_cached_client_replies.py::TestBodyCutShort).
- **Verification**: CONFIRMED - reproduced with a real http.client.HTTPResponse over a fake socket: Content-Length 1000, 15 bytes delivered. get_text returned '<doc>first half', and a second call with the network blocked returned the same text from the cache. With max_bytes=None the same response raised IncompleteRead. (added by the verifier)
- **Problem**: http.client raises IncompleteRead only from read() without a size (or for chunked bodies). _read_capped reads in sized chunks, where an early close looks like a normal end, and nothing compares the total with the declared Content-Length. The streaming loop is the default path.
- **Failure scenario**: a connection drops halfway through an XML or CSV download. get_text returns half a document and serves it from the cache on every later run. For get_json the half document fails to parse, and with cache_failures=True (the default) the URL is cached as a permanent None.
- **Suggested fix**: after the loop, if Content-Length was declared and total is smaller, raise http.client.IncompleteRead, and add http.client.HTTPException to the except tuple (WEB-2) so it is retried. Regression test: a short body on the first attempt and a full one on the second returns the full text, and a permanently short body writes no cache entry from get_text.

### WEB-27 (P1) download_to_file deletes an existing good file when all attempts fail, even if nothing was written - src/pyutilz/web/web/downloads.py:194-197

- **Disposition**: RESOLVED - fixed in c5f4ad6: the body goes to a part file next to the target, which replaces it when it is complete (tests/web/test_downloads.py::TestTheFileOnDisk).
- **Verification**: CONFIRMED - reproduced: a file with old content was gone after all attempts returned 503, and again after all attempts raised ConnectionError. An interrupted download left b'PART' at the final path, and a re-run with rewrite_existing=False returned True for it. (added by the verifier)
- **Problem**: the cleanup removes filename without checking whether this call wrote to it. The body is also written straight to the final name, so a killed process leaves a partial file that rewrite_existing=False later accepts.
- **Failure scenario**: a nightly refresh of model.bin runs while the server is down. The previous version is deleted and the consumer has no file at all.
- **Suggested fix**: write to a temporary file in the same directory, os.replace it on success, and on failure remove only the temporary file. Say in the CHANGELOG that a failed refresh now keeps the old file. Regression test: an existing file survives a run of 503s, and a partial body never appears under the final name.

### WEB-28 (P1) get_url treats 201, 202 and 204 as errors and re-sends the request when blocking_statuses or exit_statuses is set - src/pyutilz/web/web/fetching.py:213-222 and :227

- **Disposition**: RESOLVED - fixed in c5f4ad6: every 2xx and a 304 is an answer unless the caller lists the status (tests/web/test_fetching_answers.py::TestWhichAnswersAreFinal).
- **Verification**: CONFIRMED - reproduced: a POST answered with 201 and blocking_statuses=(403,) was sent 10 times; with exit_statuses=(404,) and max_retries=4 it was sent 4 times. Without those arguments it was sent once, but 'Error 204 while getting url' was logged. (added by the verifier)
- **Problem**: only 200 and 206 count as success. Any other status goes to _handle_error_status, which keeps retrying when either tuple is non-empty.
- **Failure scenario**: get_url('https://api/orders', verb='post', json=..., blocking_statuses=(403,)) creates ten orders, because the API correctly answers 201 Created.
- **Suggested fix**: treat every 2xx status as success. Regression test: 201 and 204 return after one call with each tuple set.

### WEB-29 (P2) the default logout_signs is a string, so login state is tested letter by letter and credentials are re-submitted on almost any page - src/pyutilz/web/browser.py:85 and :609

- **Disposition**: RESOLVED - fixed in 1caf31f (tests/web/test_browser.py::TestLoginState::test_an_ordinary_page_is_not_taken_for_a_logout, test_one_sign_can_be_given_as_a_text).
- **Verification**: CONFIRMED - reproduced: with the default, 'Inbox' and 'My feed - Site' count as logged out. With successful_login_signs=('Inbox',) and the title 'Inbox', _check_login_state still called _submit_credentials. (added by the verifier)
- **Problem**: anyof_elements_in_string iterates its first argument, and `logout_signs = "Sign-In"` is iterated as 'S', 'i', 'g', 'n', '-', 'I', 'n'. The neighbouring successful_login_signs is a tuple.
- **Failure scenario**: a user who sets only successful_login_signs is already logged in on a page titled 'Inbox'. The code types the login and password into whatever fields it finds, or fails with 'elem_login not located'.
- **Suggested fix**: set logout_signs = ("Sign-In",), and make init() wrap a bare string in a tuple for both settings. Regression test: the title 'Inbox' does not count as logged out.

### WEB-30 (P2) requests_session is bypassed by HTTP(S)_PROXY from the environment, so traffic does not use the provider's proxy - src/pyutilz/web/proxy/session.py:97-98

- **Disposition**: RESOLVED - fixed in a35a0b1: every request of requests_session names the proxies of the provider, so the environment cannot replace them (tests/web/test_session.py::TestRequestsSession).
- **Verification**: CONFIRMED - reproduced with a stub adapter: session.proxies held gate.example:10003, but with HTTPS_PROXY=http://corp-proxy:3128 the request was sent with proxies {'https': 'http://corp-proxy:3128'}. (added by the verifier)
- **Problem**: requests merges environment proxies into the per-request settings before it applies session.proxies, so with trust_env=True the environment wins.
- **Failure scenario**: on a host with HTTPS_PROXY set, a scraper believes it uses the residential pool while every request leaves through the corporate proxy. verify_proxy_ip can still pass, because the exit IP may differ from the direct one.
- **Suggested fix**: set s.trust_env = False on the session, or pass proxies in the wrapped request (which currently exists only when timeout is not None). Regression test: with HTTPS_PROXY set, the adapter receives the provider's proxy.

### WEB-31 (P2) CachedHttpClient ignores the response charset and caches replacement characters for non-UTF-8 pages - src/pyutilz/web/cached_client.py:290

- **Disposition**: RESOLVED - fixed in 44fc235: valid UTF-8 is read as UTF-8, otherwise the encoding comes from the byte order mark, the header, or the XML or meta declaration (tests/test_cached_client_replies.py::TestEncoding).
- **Verification**: CONFIRMED - reproduced: a windows-1251 body with 'charset=windows-1251' in Content-Type came back as six U+FFFD characters. (added by the verifier)
- **Problem**: get_text decodes with utf-8 and errors='replace' in every case. _fetch_bytes returns only bytes, so the Content-Type header is lost. get_json does the same at line 255.
- **Failure scenario**: a Cyrillic or Latin-1 page is cached with its text destroyed. The original bytes are not kept, so only deleting the cache entry helps.
- **Suggested fix**: return the declared charset with the bytes, use it when Python knows it, and fall back to utf-8. For XML without a header charset, honour the encoding declaration. Regression test: a windows-1251 response decodes correctly.

### WEB-32 (P2) get_external_ip raises on a read timeout or an undecodable body instead of trying the next provider - src/pyutilz/web/web/ipinfo.py:91-93

- **Disposition**: RESOLVED - fixed in c5f4ad6 together with WEB-9 (tests/web/test_ipinfo.py, cases 'stalls while sending' and 'not text').
- **Verification**: CONFIRMED - reproduced: a response whose read() raises TimeoutError made get_external_ip raise TimeoutError after the first provider. get_ipinfo(use_urllib=True) did the same. (added by the verifier)
- **Problem**: read() and decode() are in the else branch, which the except clauses do not cover.
- **Failure scenario**: one provider accepts the connection and stalls while sending the body. The call raises, although the loop exists to skip a bad provider.
- **Suggested fix**: move the read and decode into the try, in a with block, which also fixes WEB-20. Regression test: the first provider fails in read(), the second answers, and its IP is returned.

### WEB-33 (P2) the authenticated-proxy extension uses Manifest V2, which current Chrome no longer loads - src/pyutilz/web/browser.py:311-330

- **Disposition**: RESOLVED - fixed in 1caf31f. Confirmed with the installed Chrome 159: the extension is not loaded and the browser connects directly, from the address of the machine. The suggested Manifest V3 extension is not loaded either, so a relay on 127.0.0.1 adds the account (web/proxy/relay.py; tests/web/test_browser.py::TestProxy, tests/web/test_relay.py; tried with the real Chrome).
- **Verification**: PLAUSIBLE - manifest_version 2 is in the source. That Chrome dropped V2 is from general knowledge of its release schedule (around version 139); no browser was started. (added by the verifier)
- **Problem**: the proxy settings live only inside the extension. If Chrome refuses to load it, no proxy is configured and Chrome connects directly.
- **Failure scenario**: with a current Chrome, start_selenium with an authenticated proxy opens a browser that uses the machine's real IP, and nothing checks for it.
- **Suggested fix**: port the extension to Manifest V3 (service worker, webRequestAuthProvider), and also pass --proxy-server so a failed extension cannot fall back to a direct connection. Regression test: the manifest version is 3 and the --proxy-server argument is present.

### WEB-34 (P3) verify_proxy_ip reports success when the real IP could not be determined - src/pyutilz/web/proxy/ip_check.py:144-151

- **Disposition**: RESOLVED - fixed in a35a0b1 (tests/web/test_ip_check.py::TestVerification::test_a_proxy_that_cannot_be_compared_is_reported_as_not_verified).
- **Verification**: CONFIRMED - reproduced: with an unusable no_proxy_session, verify_proxy_ip returned True and logged 'OK proxy : real=? proxy=1.2.3.4'. tests/test_proxy.py pins the case ('5.6.7.8', '?', True), so it is deliberate; the docstring does not mention it. (added by the verifier)
- **Problem**: when real_ip is '?' no comparison is made, but the result is the same True as for a verified proxy.
- **Failure scenario**: the direct lookup fails and the proxy is not in effect. The check passes, although it exists to detect exactly that.
- **Suggested fix**: log at WARNING that the proxy was not verified and document the case; returning False would need the pinned test changed. Regression test: the '?' case logs a warning.

### WEB-35 (P3) a cache entry that is not valid UTF-8 raises UnicodeDecodeError instead of being refetched - src/pyutilz/web/cached_client.py:242-244 and :280-284

- **Disposition**: RESOLVED - fixed in 44fc235: an entry that cannot be read is fetched again (tests/test_cached_client_replies.py::TestStoredEntries::test_a_damaged_entry_is_fetched_again).
- **Verification**: CONFIRMED - reproduced: an entry starting with bytes FF FE made get_json raise UnicodeDecodeError, while a truncated JSON entry was refetched. (added by the verifier)
- **Problem**: the except tuple lists JSONDecodeError and OSError. UnicodeDecodeError from read_text is neither.
- **Failure scenario**: a disk fault or a tool that re-saved the file in another encoding makes that URL fail on every run until the file is deleted by hand.
- **Suggested fix**: read bytes, and catch ValueError, which covers both decode errors. Regression test: an entry with invalid UTF-8 is refetched.

### WEB-36 (P3) the redirect guard forwards X-Api-Key to another host - src/pyutilz/web/url_guard.py:69

- **Disposition**: RESOLVED - fixed in 44fc235: a credential header is recognised by its name (X-Api-Key, X-Auth-Token, Ocp-Apim-Subscription-Key), and secret_headers names the ones that cannot be (tests/test_url_guard.py::TestWhatIsACredential, TestRedirectHops).
- **Verification**: CONFIRMED - reproduced: a redirect to a different host dropped Authorization but kept X-api-key. (added by the verifier)
- **Problem**: SENSITIVE_HEADERS has four names, while _SENSITIVE_HEADER_NAMES in web/web/_common.py:41 already includes x-api-key.
- **Failure scenario**: an API that takes its key in X-Api-Key redirects to a CDN on another host, and the key is sent there.
- **Suggested fix**: share one set between both modules, and let callers name further headers. Regression test: X-Api-Key is dropped across hosts and kept on the same host.

### WEB-37 (P3) download_in_parallel logs the redirect's status instead of the final one - src/pyutilz/web/web/downloads.py:111

- **Disposition**: RESOLVED - fixed in c5f4ad6: the status at the end of the redirects is logged (tests/web/test_downloads.py::TestABatch::test_the_status_in_the_log_is_the_one_at_the_end_of_the_redirects).
- **Verification**: CONFIRMED - reproduced: a 301 followed by a 404 logged 'status_code=301'. (added by the verifier)
- **Problem**: final_status_code takes resp.history[-1].status_code, which is the last redirect. The final response is resp itself.
- **Failure scenario**: every failed URL that was redirected is reported as 301 or 302, hiding the real 404 or 503.
- **Suggested fix**: log resp.status_code. Regression test: a redirected 404 logs 404.

### WEB-38 (P3) get_traffic(days=N) starts at midnight and so covers up to one day more than documented - src/pyutilz/web/proxy/decodo.py:371

- **Disposition**: RESOLVED - fixed in a35a0b1: the last day is counted to its end; the start of a day is kept for group_by='day' only, where the server returns whole days (TestRequests::test_the_last_day_is_a_day_long_except_for_rows_that_are_days).
- **Verification**: CONFIRMED - by reading: start is formatted with a literal 00:00:00, while the docstring says [now - days, now]. (added by the verifier)
- **Problem**: the start keeps only the date, so the window is N days plus the time elapsed today.
- **Failure scenario**: days=1 at 23:00 UTC returns 47 hours of traffic, and a daily quota check nearly doubles the usage.
- **Suggested fix**: document the midnight start if it is meant for group_by='day', otherwise use the current time. Regression test: assert the startDate sent for a fixed clock.

### WEB-39 (P3) retries through an HTTPS proxy send an absolute URL as the request path - src/pyutilz/web/cached_client.py:182-186

- **Disposition**: RESOLVED - fixed in 44fc235 (tests/test_cached_client_replies.py, test_each_one_sends_a_request_of_its_own).
- **Verification**: CONFIRMED - reproduced on urllib alone: calling set_proxy twice on one https Request changed selector from '/a' to 'https://x/a'. The effect on a server was not tested. (added by the verifier)
- **Problem**: _fetch_bytes builds one Request and reuses it for every attempt. The proxy handler calls set_proxy on each open, and the second call treats the request as already proxied.
- **Failure scenario**: with HTTPS_PROXY set, the retry after a 503 sends 'GET https://x/a' inside the tunnel. Servers that do not accept this form for origin requests answer 400 or 404, so the retry cannot succeed.
- **Suggested fix**: build the Request inside the loop. Regression test: two attempts receive different Request objects.

## Found while the findings were being fixed

### WEB-40 (P3) A digit that int() does not read in Retry-After or Content-Length ends get_json with ValueError - src/pyutilz/web/cached_client.py:163 and :193

- **Disposition**: RESOLVED - fixed in 44fc235 (tests/test_cached_client_replies.py).
- **Verification**: CONFIRMED - reproduced with a superscript two. (added by the main session while fixing)
- **Problem**: str.isdigit() is true for characters that int() refuses.
- **Failure scenario**: One broken header of one server ends a batch of thousands of requests.
- **Fix**: Both headers go through a reader that treats what it cannot read as absent.

### WEB-41 (P3) An address with a space or a non-ASCII letter, or a redirect to ftp, ends the whole batch of CachedHttpClient - src/pyutilz/web/cached_client.py:186

- **Disposition**: RESOLVED - fixed in 44fc235 (tests/test_cached_client_replies.py).
- **Verification**: CONFIRMED - reproduced for each of the three. (added by the main session while fixing)
- **Problem**: http.client.InvalidURL, UnicodeEncodeError and UnsafeURLError are not among the exceptions that count as a failed request.
- **Failure scenario**: One such link in a list of thousands stops the run at that point.
- **Fix**: The address is reported as failed and the batch goes on.

### WEB-42 (P3) A cache entry that is valid JSON but not an object raises AttributeError on every lookup - src/pyutilz/web/cached_client.py

- **Disposition**: RESOLVED - fixed in 44fc235 (tests/test_cached_client_replies.py).
- **Verification**: CONFIRMED - reproduced with an entry that holds a list. (added by the main session while fixing)
- **Problem**: The entry is read with json and used as a dict without a check.
- **Failure scenario**: A file damaged or written by another program makes one address fail for good.
- **Fix**: Such an entry counts as missing and the page is fetched again.

### WEB-43 (P2) A refused login (401, 403) and a body over the limit are stored for good as 'there is no such document' - src/pyutilz/web/cached_client.py:163-177

- **Disposition**: RESOLVED - fixed in 44fc235 (tests/test_cached_client_replies.py).
- **Verification**: CONFIRMED - reproduced. (added by the main session while fixing)
- **Problem**: Everything that is not a success is written into the cache as an empty answer.
- **Failure scenario**: The key has expired for an hour: every address asked for in that time stays empty in all later runs.
- **Fix**: Only what the server says about the document itself is stored.

### WEB-44 (P2) A session made without the proxy later serves requests that want it, so they go out directly - src/pyutilz/web/web/fetching.py:59-66

- **Disposition**: RESOLVED - fixed in c5f4ad6 (TestWithoutProxy::test_its_session_does_not_serve_a_request_that_wants_a_proxy).
- **Verification**: CONFIRMED - reproduced. (added by the main session while fixing)
- **Problem**: _ensure_session only asks whether there is a session. get_url(b_use_proxy=False) leaves one without proxies behind, and the next call uses it.
- **Failure scenario**: One request to the own server without a proxy, and all following ones show the real address of the machine to the site that is being scraped.
- **Fix**: A request that wants the configured proxy gets a new session when the present one was made without it.

### WEB-45 (P3) A get_url call that is over still waits for a new proxy after a block - src/pyutilz/web/web/fetching.py:197 and :230

- **Disposition**: RESOLVED - fixed in c5f4ad6 (TestBlocks::test_a_call_that_is_over_does_not_wait_for_a_new_proxy).
- **Verification**: CONFIRMED - reproduced with a pool of one port. (added by the main session while fixing)
- **Problem**: handle_blocking() draws a new proxy also after the last attempt and with quit_on_blocking=True, although nothing is sent any more.
- **Failure scenario**: With a fixed port that has just been blocked the call returns its answer after a day.
- **Fix**: The session is dropped, and the next call that needs one draws the proxy.

### WEB-46 (P2) After a redirect within one host a download loses the Cookie header of the caller, and the login page is stored as the file - src/pyutilz/web/web/downloads.py:229

- **Disposition**: RESOLVED - fixed in c5f4ad6 (TestWhatGoesAlong::test_within_the_host_they_go_along).
- **Verification**: CONFIRMED - reproduced with requests 2.34. (added by the main session while fixing)
- **Problem**: requests drops a Cookie header given in headers= on every redirect that it follows by itself.
- **Failure scenario**: A download link that leads on to a file server path of the same host is answered with the login page and status 200, which becomes the file.
- **Fix**: The redirects are followed by the package, and the caller's cookies are sent on within the host.

### WEB-47 (P3) max_retries=0 and max_attempts=0 send nothing and report a failure - src/pyutilz/web/web/fetching.py:353, src/pyutilz/web/web/downloads.py:182

- **Disposition**: RESOLVED - fixed in c5f4ad6 (test_there_is_at_least_one_attempt).
- **Verification**: CONFIRMED - reproduced. (added by the main session while fixing)
- **Problem**: The loops run zero times. Somebody who wants no repetitions passes 0.
- **Failure scenario**: get_url(max_retries=0) returns None for a page that is available.
- **Fix**: There is at least one attempt.

### WEB-48 (P3) Credentials in the address of a download reach the log - src/pyutilz/web/web/downloads.py:60, :109-129, :175-234

- **Disposition**: RESOLVED - fixed in c5f4ad6 (test_credentials_in_the_address_do_not_reach_the_log).
- **Verification**: CONFIRMED - reproduced with ?token=... in the address. (added by the main session while fixing)
- **Problem**: The address is logged as it is, and the traceback of a failed attempt repeats it. SEC-1 covers get_url only.
- **Failure scenario**: Signed links and API keys in query strings stay in log files.
- **Fix**: Addresses and error texts go through redact_secrets, and the traceback is left out.

### WEB-49 (P2) The first download_in_parallel replaces the sockets, time.sleep and subprocess of the whole process by those of gevent - src/pyutilz/web/web/downloads.py:38

- **Disposition**: RESOLVED - fixed in 451af4e: downloads run in a pool of threads, grequests is no longer a dependency (tests/web/test_downloads.py::TestABatch::test_the_rest_of_the_process_is_left_alone, test_as_many_are_fetched_at_once_as_were_asked_for).
- **Verification**: CONFIRMED - reproduced: a requests.Session used by three threads in turn answers 200, 200, 200 before the call, and '200, cannot switch to a different thread, 200' after it. (added by the main session while fixing)
- **Problem**: import grequests runs gevent.monkey.patch_all(thread=False, select=False). The comment in the module only moved the moment from the import of pyutilz.web to the first call.
- **Failure scenario**: A service uses download_in_parallel once. From then on connection pools that threads share (requests, boto3, redis) fail at random with an error that names neither gevent nor the download.
- **Fix**: The downloads run in a ThreadPoolExecutor. grequests is no longer a dependency.

### WEB-50 (P3) The text of a ProxyConfig shows the password of the proxy - src/pyutilz/web/proxy/base.py:20-40

- **Disposition**: RESOLVED - fixed in a35a0b1 (tests/web/test_decodo.py::TestAddress::test_the_password_is_not_in_the_text_of_a_config).
- **Verification**: CONFIRMED - reproduced: repr() of a config prints password='...'. (added by the main session while fixing)
- **Problem**: ProxyConfig is a dataclass, and its generated repr lists every field.
- **Failure scenario**: A log line or an assertion message with the config in it writes the password of the proxy account to a log file.
- **Fix**: The password is left out of the text.

### WEB-51 (P3) PortHealthTracker.stats counts bans that have run out - src/pyutilz/web/proxy/base.py

- **Disposition**: RESOLVED - fixed in a35a0b1 (tests/test_proxy.py::TestPortHealthTracker::test_a_ban_that_ran_out_is_not_counted).
- **Verification**: CONFIRMED - reproduced with a ban of zero length. (added by the main session while fixing)
- **Problem**: is_banned removes a ban that has run out only for the port it is asked about, and stats returns the number of all entries.
- **Failure scenario**: A status page shows ports as banned that have been in use again for hours, so a healthy pool looks exhausted.
- **Fix**: Only bans that are still in force are counted.
