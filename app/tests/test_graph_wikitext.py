import mwparserfromhell as mwp

from jarvis.graph import wikitext as wt


def test_grid_refs_in_position_and_tooltip():
    assert wt.grid_refs("{{Position|West Ronfaure|J-7}}, {{Position|West Ronfaure|J-9}}") == ["J-7", "J-9"]
    assert wt.grid_refs("{{Location Tooltip|area=X|map=Map 1|pos=M-7}}") == ["M-7"]


def test_links_skip_files_and_categories():
    assert wt.links("[[A]] [[B|b]] [[File:x.png]] [[Category:C]] [[D#s]]") == ["A", "B", "D"]


def test_param_reads_named_only():
    tpl = mwp.parse("{{T|positional|Name=Smash the Orcish Scouts}}").filter_templates()[0]
    assert wt.param(tpl, "name") == "Smash the Orcish Scouts"
    assert wt.param(tpl, "1") == ""


def test_table_rows_honour_rowspan():
    block = ('{| class="x"\n! A\n! B\n! C\n|-\n| rowspan="2" |[[Goblin Fisher]]\n| 4-8\n'
             '|[[East Sarutabaruta]]\n|-\n| 5-8\n|[[Dangruf Wadi]]\n|}')
    rows = wt.table_rows(block)
    assert [r[0].strip() for r in rows] == ["[[Goblin Fisher]]", "[[Goblin Fisher]]"]
    assert [r[2].strip() for r in rows] == ["[[East Sarutabaruta]]", "[[Dangruf Wadi]]"]


def test_table_rows_keep_row_class():
    block = '{| class="npc-table"\n|- class="toau"\n|[[Wahnid]]\n|x\n|-\n|[[Gelzerio]]\n|y\n|}'
    rows = wt.table_rows(block, with_class=True)
    assert [(c, r[0]) for c, r in rows] == [("toau", "[[Wahnid]]"), ("", "[[Gelzerio]]")]


def test_drop_post75_removes_later_expansions_only():
    t = '[[WAR]] / [[PLD]] <span class="soa">/ [[RUN]]</span><li class="wotg">[[X (S)]]</li><li class="toau">[[Al Zahbi]]</li>'
    out = wt.drop_post75(t)
    assert "RUN" not in out and "X (S)" not in out and "Al Zahbi" in out and "PLD" in out
