import time

import pytest

from jarvis.tools import websearch as ws


def hit(url, title="t", body="snip"):
    return {"title": title, "href": url, "body": body}


@pytest.fixture
def calls(monkeypatch):
    log = {"search": [], "fetch": []}
    monkeypatch.setattr(ws, "_fetch_text", lambda url, t: log["fetch"].append((url, t)) or f"PAGE {url}")
    return log


def test_horizon_first_no_bgwiki_when_enough(monkeypatch, calls):
    def fake(q, n):
        calls["search"].append(q)
        return [hit(f"https://horizonxi.com/{i}") for i in range(4)]
    monkeypatch.setattr(ws, "_ddgs_text", fake)
    res = ws.web_search("moat carp fishing", 9)
    assert len(calls["search"]) == 1
    q = calls["search"][0]
    assert q.startswith("moat carp fishing HorizonXI")
    assert "site:horizonxi.com" in q and "site:reddit.com/r/horizonxi" in q and "site:horizonffxi.wiki" in q
    assert "bg-wiki" not in q
    assert [r.rank for r in res] == [1, 1, 1]  # top 3 only
    assert all(r.snippet.startswith("PAGE ") for r in res)
    assert all(abs(t - 3.0) < 1e-6 for _, t in calls["fetch"])


def test_falls_back_to_bgwiki_rank2(monkeypatch, calls):
    def fake(q, n):
        calls["search"].append(q)
        if "bg-wiki" in q:
            return [hit("https://www.bg-wiki.com/a"), hit("https://www.bg-wiki.com/b")]
        return [hit("https://horizonxi.com/x")]
    monkeypatch.setattr(ws, "_ddgs_text", fake)
    res = ws.web_search("moat carp", 9)
    assert len(calls["search"]) == 2 and "site:bg-wiki.com" in calls["search"][1]
    assert [r.rank for r in res] == [1, 2, 2]


def test_failed_fetch_keeps_snippet_and_truncates(monkeypatch):
    monkeypatch.setattr(ws, "_ddgs_text", lambda q, n: [hit("https://a/1", body="search snip"),
                                                        hit("https://a/2"), hit("https://a/3")])
    monkeypatch.setattr(ws, "_fetch_text", lambda u, t: (_ for _ in ()).throw(RuntimeError("403")) if u.endswith("1") else "x" * 5000)
    res = ws.web_search("q", 6)
    assert res[0].snippet == "search snip"
    assert len(res[1].snippet) == 1500


def test_offline_returns_empty_within_timeout(monkeypatch):
    monkeypatch.setattr(ws, "_ddgs_text", lambda q, n: time.sleep(5) or [])
    t0 = time.monotonic()
    assert ws.web_search("q", 0.5) == []
    assert time.monotonic() - t0 <= 0.8


def test_search_error_returns_empty(monkeypatch):
    monkeypatch.setattr(ws, "_ddgs_text", lambda q, n: (_ for _ in ()).throw(OSError("offline")))
    assert ws.web_search("q", 1) == []


def test_slow_fetch_returns_snippet_by_deadline(monkeypatch):
    monkeypatch.setattr(ws, "_ddgs_text", lambda q, n: [hit("https://a/1", body="s")] * 2 + [hit("https://a/2")] * 1)
    monkeypatch.setattr(ws, "_fetch_text", lambda u, t: time.sleep(5) or "late")
    t0 = time.monotonic()
    res = ws.web_search("q", 0.6)
    assert time.monotonic() - t0 <= 0.9
    assert len(res) == 3 and res[0].snippet == "s"


def test_extract_text():
    html = ("<html><nav>MENU</nav><script>bad()</script><body><header>H</header>"
            "<main><p>Moat   carp\n lives here</p><style>x{}</style></main><footer>F</footer></body></html>")
    assert ws.extract_text(html) == "Moat carp lives here"
    assert ws.extract_text("<body><div>plain <b>text</b></div><footer>f</footer></body>") == "plain text"


def test_extract_prefers_mw_content_text():
    html = ("<body><div>Sign In with Discord Not logged in</div><div id='p-views'>View source History</div>"
            "<div id='mw-content-text'><p>Moat carp: little worms.</p></div><div>Privacy policy</div></body>")
    assert ws.extract_text(html) == "Moat carp: little worms."


def test_bgwiki_urls_deduplicated(monkeypatch, calls):
    monkeypatch.setattr(ws, "_ddgs_text", lambda q, n: [hit("https://same/1")] if "bg-wiki" in q
                        else [hit("https://same/1")])
    res = ws.web_search("q", 6)
    assert [r.url for r in res] == ["https://same/1"]
