import sqlite3

from schemalink_engine.utils import grounding


def manager(tmp_path, monkeypatch):
    db = sqlite3.connect(tmp_path / "toy.db")
    db.execute("CREATE TABLE statements (subject TEXT, predicate TEXT, value TEXT)")
    db.execute("INSERT INTO statements VALUES ('TOY:1', 'rdfs:label', 'Fever')")
    db.commit()
    monkeypatch.setenv("OAK_DATA_DIR", str(tmp_path))
    monkeypatch.setattr(grounding, "_SQLITE_DB_CACHE", {})
    result = grounding.GroundingManager(threshold=1.0, mode="exact")
    result.project_root = str(tmp_path)
    return result


def test_exact_mode_uses_the_database_when_the_lookup_table_is_missing(tmp_path, monkeypatch):
    found = manager(tmp_path, monkeypatch).ground_entities(["fever", "nonsense"], "sqlite:obo:toy")
    assert found == [{"name": "fever", "id": "TOY:1", "ids": ["TOY:1"]}]


def test_an_existing_lookup_table_has_the_last_word(tmp_path, monkeypatch):
    (tmp_path / "lookup_tables").mkdir()
    (tmp_path / "lookup_tables" / "toy.txt").write_text("cough\tTOY_2\n")
    found = manager(tmp_path, monkeypatch).ground_entities(["fever", "cough"], "sqlite:obo:toy")
    assert [entity["id"] for entity in found] == ["TOY_2"]


def test_only_lowercase_prefixes_are_changed(tmp_path, monkeypatch):
    found = manager(tmp_path, monkeypatch)
    db = sqlite3.connect(tmp_path / "toy.db")
    db.executemany("INSERT INTO statements VALUES (?, 'rdfs:label', ?)", [("NCBITaxon:9606", "human"), ("hgnc:1", "a1bg")])
    db.commit()
    assert [e["id"] for e in found.ground_entities(["human", "a1bg"], "sqlite:obo:toy")] == ["NCBITaxon:9606", "HGNC:1"]
