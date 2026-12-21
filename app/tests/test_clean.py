from pathlib import Path

from jarvis.knowledge.clean import Page, to_chunks

FIX = Path(__file__).parent / "fixtures"


def _page():
    return Page(
        title="Moat Carp",
        url="https://horizonffxi.wiki/Moat_Carp",
        text_wiki=(FIX / "page_moat_carp.wikitext").read_text(encoding="utf-8"),
        source="wiki",
        rank=1,
        updated="2026-01-01T00:00:00Z",
    )


def test_chunks_keep_section_and_url():
    chunks = to_chunks(_page())
    assert chunks
    assert all(c.section for c in chunks)
    assert "Fishing" in {c.section for c in chunks}
    assert all(c.url.startswith("https://horizonffxi.wiki/") for c in chunks)
    assert any("Moat Carp" in c.text for c in chunks)


def test_chunks_size():
    assert all(len(c.text) <= 1200 for c in to_chunks(_page()))


def test_table_rows_kept_as_pipe_lines():
    text = "\n".join(c.text for c in to_chunks(_page()))
    assert "Babubu | Port Windurst C-8 | Guild Fishing" in text
    assert "91-198" in text


def test_drop_rate_zero_denominator():
    w = "==Drops==\n*[[Gil]] {{Hxi Drop Rate|asb=0/0|0|0}}\n"
    chunks = to_chunks(Page("X", "https://horizonffxi.wiki/X", w, "wiki", 1, ""))
    assert any("Gil" in c.text for c in chunks)


def test_resale_price_rendered():
    w = "==Other==\n{{Used In\n| resale price = {{Resale Price|10}}\n}}\n"
    text = "\n".join(c.text for c in to_chunks(Page("X", "https://horizonffxi.wiki/X", w, "wiki", 1, "")))
    assert "resale price: 10" in text


def test_resale_price_is_explicit_not_two_bare_numbers():
    from jarvis.knowledge.clean import Page, to_chunks
    t = ("A fish text that is long enough for a chunk of the page, with many words in it.\n"
         "==Other Uses==\n{{Used In\n| resale price = {{Resale Price|11|150}}\n"
         "| guild resale price = {{Guild Resale Price|599|600|guild = Fishing}}\n"
         "| a = {{Resale Price||15|exact max}}\n| b = {{Resale Price|10}}\n"
         "| c = {{Resale Price|9,500|9,800}}\n| d = {{Resale Price|500|40}}\n}}\n")
    text = "\n".join(c.text for c in to_chunks(Page("Betta", "u", t, "wiki", 1, "")))
    assert "resale price: 11 to 150 gil" in text
    assert "guild resale price: 599 to 600 gil" in text
    assert "a: up to 15 gil (exact maximum)" in text
    assert "b: 10 gil" in text
    assert "c: 9,500 to 9,800 gil" in text
    assert "d: 500 gil" in text  # unordered pair: the second value is not trusted
    assert "11 150" not in text and "599 600" not in text
