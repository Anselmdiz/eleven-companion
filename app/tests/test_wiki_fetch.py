import json
from pathlib import Path

import httpx
import pytest

from jarvis.knowledge.dump_import import import_dump
from jarvis.knowledge.wiki_fetch import FetchError, fetch_all, fetch_changed, slug

FIX = Path(__file__).parent / "fixtures"


def test_fetch_changed_dedupes(tmp_path):
    rc = json.loads((FIX / "recentchanges.json").read_text())
    titles = {r["title"] for r in rc["query"]["recentchanges"]}
    assert len(rc["query"]["recentchanges"]) > len(titles)  # fixture has duplicates
    revs = []

    def handler(req: httpx.Request) -> httpx.Response:
        p = req.url.params
        if p.get("list") == "recentchanges":
            return httpx.Response(200, json=rc)
        revs.append(p["titles"])
        pages = [
            {"title": t, "revisions": [{"timestamp": "2026-01-01T00:00:00Z",
                                        "slots": {"main": {"content": "x"}}}]}
            for t in p["titles"].split("|")
        ]
        return httpx.Response(200, json={"query": {"pages": pages}})

    client = httpx.Client(transport=httpx.MockTransport(handler))
    got = fetch_changed("https://x/w/api.php", tmp_path, "2026-01-01T00:00:00Z",
                        client=client, delay=0)
    assert sorted(got) == sorted(titles)
    fetched = [t for r in revs for t in r.split("|")]
    assert sorted(fetched) == sorted(titles)  # each title fetched once
    assert len([p for p in tmp_path.glob("*.json") if p.name != "_state.json"]) == len(titles)


def test_import_dump_count(tmp_path):
    assert import_dump(FIX / "mini_dump.xml", tmp_path) == 3
    assert len(list(tmp_path.glob("*.json"))) == 3


def _pages_json(n_from):
    return {"query": {"pages": [{"title": f"P{n_from}", "revisions": [
        {"timestamp": "t", "slots": {"main": {"content": "x"}}}]}]}}


def _state(tmp_path):
    f = tmp_path / "_state.json"
    return json.loads(f.read_text()) if f.exists() else None


def test_fetch_all_retries_then_succeeds(tmp_path):
    calls = {"n": 0}

    def handler(req):
        calls["n"] += 1
        if calls["n"] < 3:
            return httpx.Response(500)
        return httpx.Response(200, json=_pages_json(1))

    sleeps = []
    c = httpx.Client(transport=httpx.MockTransport(handler))
    assert fetch_all("https://x/api", tmp_path, client=c, delay=0, sleep=sleeps.append) == 1
    assert sleeps == [1, 3]
    assert _state(tmp_path) is not None


def test_fetch_all_no_state_on_failure(tmp_path):
    state = {"n": 0}

    def handler(req):
        state["n"] += 1
        if state["n"] == 1:
            r = _pages_json(1)
            r["continue"] = {"gapcontinue": "Q", "continue": "gapcontinue||"}
            return httpx.Response(200, json=r)
        return httpx.Response(500)

    c = httpx.Client(transport=httpx.MockTransport(handler))
    with pytest.raises(FetchError):
        fetch_all("https://x/api", tmp_path, client=c, delay=0, sleep=lambda s: None)
    assert _state(tmp_path) is None
    assert len(list(tmp_path.glob("P1_*.json"))) == 1  # partial progress kept


def test_fetch_changed_keeps_state_on_failure(tmp_path):
    (tmp_path / "_state.json").write_text(json.dumps({"last_update": "OLD"}))
    rc = json.loads((FIX / "recentchanges.json").read_text())

    def handler(req):
        if req.url.params.get("list") == "recentchanges":
            return httpx.Response(200, json=rc)
        return httpx.Response(503)

    c = httpx.Client(transport=httpx.MockTransport(handler))
    with pytest.raises(FetchError):
        fetch_changed("https://x/api", tmp_path, "2026-01-01T00:00:00Z", client=c,
                      delay=0, sleep=lambda s: None)
    assert _state(tmp_path) == {"last_update": "OLD"}


def test_slug_distinct_for_case_variants():
    titles = ["Moat carp", "Moat Carp", "A/B", "A_B", "x" * 300 + "a", "x" * 300 + "b"]
    names = [slug(t).lower() for t in titles]
    assert len(set(names)) == len(titles)


def _first_then(later):
    """First batch OK with a continuation, then `later(n)` for each further request."""
    state = {"n": 0}

    def handler(req):
        state["n"] += 1
        if state["n"] == 1:
            r = _pages_json(1)
            r["continue"] = {"gapcontinue": "Q", "continue": "gapcontinue||"}
            return httpx.Response(200, json=r)
        return later(state["n"])
    return handler


def test_fetch_all_api_error_in_200_raises_and_writes_no_state(tmp_path):
    c = httpx.Client(transport=httpx.MockTransport(_first_then(lambda n: httpx.Response(
        200, json={"error": {"code": "internal_api_error_DBQueryError", "info": "boom"}}))))
    with pytest.raises(FetchError):
        fetch_all("https://x/api", tmp_path, client=c, delay=0, sleep=lambda s: None)
    assert _state(tmp_path) is None


def test_fetch_all_maxlag_honours_retry_after_then_succeeds(tmp_path):
    def later(n):
        if n == 2:
            return httpx.Response(200, headers={"Retry-After": "7"},
                                  json={"error": {"code": "maxlag", "info": "lagged"}})
        return httpx.Response(200, json=_pages_json(2))
    sleeps = []
    c = httpx.Client(transport=httpx.MockTransport(_first_then(later)))
    assert fetch_all("https://x/api", tmp_path, client=c, delay=0, sleep=sleeps.append) == 2
    assert sleeps == [7]
    assert _state(tmp_path) is not None


def test_fetch_all_ratelimited_forever_gives_up(tmp_path):
    sleeps = []
    c = httpx.Client(transport=httpx.MockTransport(_first_then(lambda n: httpx.Response(
        200, json={"error": {"code": "ratelimited", "info": "slow down"}}))))
    with pytest.raises(FetchError):
        fetch_all("https://x/api", tmp_path, client=c, delay=0, sleep=sleeps.append)
    assert len(sleeps) == 3 and all(s >= 1 for s in sleeps)
    assert _state(tmp_path) is None


def test_fetch_all_non_dict_json_raises(tmp_path):
    c = httpx.Client(transport=httpx.MockTransport(_first_then(lambda n: httpx.Response(
        200, json=["not", "a", "dict"]))))
    with pytest.raises(FetchError):
        fetch_all("https://x/api", tmp_path, client=c, delay=0, sleep=lambda s: None)
    assert _state(tmp_path) is None


def test_resume_api_error_raises(tmp_path):
    from jarvis import wiki_update
    c = httpx.Client(transport=httpx.MockTransport(lambda req: httpx.Response(
        200, json={"error": {"code": "readonly", "info": "wiki is read-only"}})))
    with pytest.raises(FetchError):
        wiki_update._resume_fetch("https://x/api", tmp_path, delay=0, sleep=lambda s: None,
                                  client=c)
