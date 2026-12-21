"""Token budget: the prompt never overflows num_ctx, prompt tokens are logged and the max shown."""
import json
import logging
import threading

import httpx

from jarvis import llm as llm_mod
from jarvis import prompts
from jarvis.knowledge.clean import Chunk
from jarvis.knowledge.index import Passage
from diag import diagnose as d


def _p(title, text):
    return Passage(Chunk(title, f"https://x/{title}", "Overview", text, 1), 0.5, 0.9)


def test_estimate_tokens():
    assert llm_mod.estimate_tokens("") == 0 and llm_mod.estimate_tokens("x" * 7) == 2


def test_build_messages_stays_under_budget_and_keeps_instructions():
    passages = [_p(f"P{i}", "x" * 3000) for i in range(6)]
    kept: list = []
    msgs = prompts.build_messages("q?", "en", passages, player="WHM 39/BLM 19", previous="prev",
                                  extra="e" * 2000, kept=kept)
    total = sum(llm_mod.estimate_tokens(m["content"]) for m in msgs)
    assert total <= 4096 - 700 and msgs[0]["content"] == prompts.SYSTEM_PROMPT
    assert msgs[-1]["content"].rstrip().endswith("q?") and "WHM 39/BLM 19" in msgs[-1]["content"]
    assert 1 <= len(kept) < 6
    assert sum(msgs[-1]["content"].count(f"P{i}") for i in range(6)) == len(kept)


def test_one_huge_passage_is_cut_not_overflowing():
    msgs = prompts.build_messages("q?", "en", [_p("Huge", "y" * 30000)])
    assert sum(llm_mod.estimate_tokens(m["content"]) for m in msgs) <= 4096 - 700


def test_prompt_eval_count_logged_and_max_kept(tmp_path, caplog):
    lines = [json.dumps({"message": {"content": "Hi."}, "done": False}),
             json.dumps({"message": {"content": ""}, "done": True, "prompt_eval_count": 1234})]

    def handler(req):
        return httpx.Response(200, content="".join(l + "\n" for l in lines).encode())
    c = llm_mod.LLM("http://ollama", "qwen3:8b", transport=httpx.MockTransport(handler))
    c.stats_path = tmp_path / "llm_stats.json"
    with caplog.at_level(logging.INFO, logger="jarvis.llm"):
        assert "".join(c.stream([{"role": "user", "content": "hi"}], threading.Event())) == "Hi."
    assert "prompt_tokens=1234" in caplog.text
    assert json.loads(c.stats_path.read_text())["max_prompt_tokens"] == 1234


def test_diag_shows_max_prompt_tokens(tmp_path):
    data = tmp_path / "data"
    data.mkdir()
    (data / "llm_stats.json").write_text(json.dumps({"max_prompt_tokens": 3700}))
    r = d.check_llm_budget(d.Ctx(app_dir=tmp_path))
    assert r.status == "WARN" and "3700" in r.details
    (data / "llm_stats.json").write_text(json.dumps({"max_prompt_tokens": 2100}))
    assert d.check_llm_budget(d.Ctx(app_dir=tmp_path)).status == "OK"
    assert d.check_llm_budget in d.CHECKS_QUICK and d.check_llm_budget in d.CHECKS_FULL
