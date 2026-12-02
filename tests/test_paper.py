"""Checks on the manuscript sources: citations, the reference file and the overlap helper."""
from __future__ import annotations

import importlib.util
import re
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]


def _load(name: str):
    spec = importlib.util.spec_from_file_location(name, ROOT / "paper" / f"{name}.py")
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


build = _load("build")
overlap = _load("check_overlap")


def test_every_citation_has_an_entry_and_every_entry_is_cited():
    entries = build.bib_entries()
    cited = build.cited_keys((ROOT / "paper" / "manuscript.template.md").read_text())
    assert set(cited) == set(entries)


def test_entries_carry_the_fields_a_reader_needs():
    for key, entry in build.bib_entries().items():
        assert entry.get("author") and entry.get("title"), key
        assert re.fullmatch(r"\d{4}", entry.get("year", "")), key
        assert entry.get("doi") or entry.get("url") or entry.get("isbn"), key   # can be looked up
        assert entry.get("verified"), key                                        # source of the record
        if entry["type"] == "article":
            assert entry.get("journal") and entry.get("volume") and entry.get("pages"), key
        if entry["type"] == "inproceedings":
            assert entry.get("booktitle") and entry.get("pages"), key


def test_no_two_entries_share_a_doi():
    dois = [entry["doi"].lower() for entry in build.bib_entries().values() if "doi" in entry]
    assert len(dois) == len(set(dois))


def test_cited_keys_ignores_email_addresses_and_code():
    text = "see [@a2020x; @b2021y], mail x.y@mail.org or `z@w`; @c2022z says"
    assert build.cited_keys(text) == ["a2020x", "b2021y", "c2022z"]


def test_shared_runs_finds_copied_text_and_nothing_else():
    a = "the quick brown fox jumps over the lazy dog near the river bank today".split()
    b = "yesterday a quick brown fox jumps over the lazy dog and ran away".split()
    runs = overlap.shared_runs(a, b, n=6)
    assert [" ".join(a[s:s + length]) for s, length in runs] == ["quick brown fox jumps over the lazy dog"]
    assert overlap.shared_runs(a, "nothing in common with that sentence at all here".split(), n=6) == []
    assert overlap.shared_runs(a, a, n=6) == [(0, len(a))]


def test_prose_drops_tables_maths_code_and_citations():
    text = "A cell $x_u$ is scored [@key2020a].\n| a | b |\n\\cite{k} and `code` stay out."
    assert overlap.tokens(text) == ["a", "cell", "is", "scored", "and", "stay", "out"]
