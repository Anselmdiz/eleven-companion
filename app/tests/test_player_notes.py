import json
import threading

import pytest

from jarvis.player_notes import CRAFTS, PlayerNotes


def test_empty_when_no_file(tmp_path):
    n = PlayerNotes(tmp_path / "player_notes.json")
    assert n.get_crafts() == {}


def test_set_and_persist(tmp_path):
    p = tmp_path / "player_notes.json"
    n = PlayerNotes(p)
    n.set_craft("Fishing", 10)
    n.set_craft("cooking", 0)  # case-insensitive, 0 is a valid level
    assert PlayerNotes(p).get_crafts() == {"Fishing": 10, "Cooking": 0}
    assert json.loads(p.read_text(encoding="utf-8")) == {
        "characters": {"": {"crafts": {"Fishing": 10, "Cooking": 0}}}}


def test_clear(tmp_path):
    n = PlayerNotes(tmp_path / "n.json")
    n.set_craft("Alchemy", 5)
    n.clear_craft("Alchemy")
    n.clear_craft("Alchemy")  # no error when absent
    assert n.get_crafts() == {}


@pytest.mark.parametrize("name,level", [("Fishing", -1), ("Fishing", 111), ("Fishing", "10"),
                                        ("Fishing", True), ("Basketweaving", 5), ("", 5)])
def test_rejects_bad_values(tmp_path, name, level):
    n = PlayerNotes(tmp_path / "n.json")
    with pytest.raises(ValueError):
        n.set_craft(name, level)
    assert n.get_crafts() == {}


def test_corrupt_file_is_ignored(tmp_path):
    p = tmp_path / "n.json"
    p.write_text("{not json", encoding="utf-8")
    assert PlayerNotes(p).get_crafts() == {}


def test_unknown_names_in_file_are_dropped(tmp_path):
    p = tmp_path / "n.json"
    p.write_text('{"crafts": {"Fishing": 7, "Bogus": 3, "Smithing": 999}}', encoding="utf-8")
    assert PlayerNotes(p).get_crafts() == {"Fishing": 7}


def test_crafts_list():
    assert "Fishing" in CRAFTS and len(CRAFTS) == 9


def test_thread_safe(tmp_path):
    n = PlayerNotes(tmp_path / "n.json")
    def w(i):
        for k in range(10):
            n.set_craft(CRAFTS[i % len(CRAFTS)], k)
    ts = [threading.Thread(target=w, args=(i,)) for i in range(9)]
    [t.start() for t in ts]; [t.join() for t in ts]
    assert len(n.get_crafts()) == 9
    assert json.loads((tmp_path / "n.json").read_text(encoding="utf-8"))["characters"][""]["crafts"]


def test_craft_cap_is_100(tmp_path):
    n = PlayerNotes(tmp_path / "n.json")
    n.set_craft("Fishing", 100)
    with pytest.raises(ValueError):
        n.set_craft("Fishing", 101)


def test_crafts_are_per_character(tmp_path):
    who = {"name": "Testaroo"}
    p = tmp_path / "player_notes.json"
    n = PlayerNotes(p, character=lambda: who["name"])
    n.set_craft("Fishing", 40)
    who["name"] = "Otherone"
    assert n.get_crafts() == {}
    n.set_craft("Cooking", 3)
    who["name"] = "testaroo "  # same character, other spelling
    assert n.get_crafts() == {"Fishing": 40}
    assert PlayerNotes(p, character=lambda: "Otherone").get_crafts() == {"Cooking": 3}


def test_old_notes_move_to_the_current_character(tmp_path):
    p = tmp_path / "player_notes.json"
    p.write_text('{"crafts": {"Fishing": 12}}', encoding="utf-8")
    n = PlayerNotes(p, character=lambda: "Testaroo")
    assert n.get_crafts() == {"Fishing": 12}
    assert json.loads(p.read_text(encoding="utf-8")) == {"characters": {"testaroo": {"crafts": {"Fishing": 12}}}}
    assert PlayerNotes(p, character=lambda: "Otherone").get_crafts() == {}


def test_old_notes_read_before_any_character_follow_the_first_character(tmp_path):
    p = tmp_path / "player_notes.json"
    p.write_text('{"crafts": {"Fishing": 12}}', encoding="utf-8")
    who = {"name": ""}
    n = PlayerNotes(p, character=lambda: who["name"])
    assert n.get_crafts() == {"Fishing": 12}
    who["name"] = "Testaroo"
    assert n.get_crafts() == {"Fishing": 12}
    who["name"] = "Otherone"
    assert n.get_crafts() == {}
