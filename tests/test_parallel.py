import json
import threading
import time
from types import SimpleNamespace

import pytest

from schemalink_engine import pipeline
from schemalink_engine.llm import ModelError
from schemalink_engine.utils import parallel, process_inherited_entities, process_named_entities, process_relationship_entities

SCHEMA = """
id: https://example.org/toy
name: toy
title: Toy
classes:
  Drug:
    is_a: NamedEntity
    attributes: {id: {identifier: true}, dose: {description: how much}}
  Disease: {is_a: NamedEntity}
  Gene: {is_a: NamedEntity}
  Tumor: {is_a: Disease}
  Lymphoma: {is_a: Tumor}
  DrugTreatsDiseaseRelationship:
    is_a: Triple
    slot_usage:
      subject: {range: Drug}
      object: {range: Disease}
      predicate: {range: DrugTreatsDiseasePredicate}
  GeneCausesDiseaseRelationship:
    is_a: Triple
    slot_usage:
      subject: {range: Gene}
      object: {range: Disease}
      predicate: {range: GeneCausesDiseasePredicate}
  DrugTreatsDiseasePredicate:
    is_a: RelationshipType
    attributes: {id: {range: string}}
  GeneCausesDiseasePredicate:
    is_a: RelationshipType
    attributes: {id: {range: string}}
"""


@pytest.fixture
def model(monkeypatch, tmp_path):
    """A model that answers every class with an entity of that name and records the calls."""
    calls = []
    active = []

    def complete(messages, response_format, model=None):
        prompt = messages[0]["content"]
        active.append(1)
        call = SimpleNamespace(prompt=prompt, start=time.monotonic(), together=len(active))
        calls.append(call)
        time.sleep(0.1)
        call.end = time.monotonic()
        active.pop()
        answer = {"mentions": [name.lower() for name in ("Drug", "Gene", "Lymphoma", "Tumor", "Disease") if f"for the class {name}" in prompt]}
        for source, relation in (("Drug", "DrugTreatsDisease"), ("Gene", "GeneCausesDisease")):
            if "# Entities" in prompt and f"class {source}" in prompt:
                answer = {f"{relation}RelationshipRelationships": [{"subject": source.lower(), "object": "disease", "predicate": "x"}]}
        return SimpleNamespace(usage=None, choices=[SimpleNamespace(message=SimpleNamespace(content=json.dumps(answer)))])

    for module in (process_named_entities, process_inherited_entities, process_relationship_entities):
        monkeypatch.setattr(module, "complete", complete)
    monkeypatch.setenv("SCHEMALINK_MODEL", "qwen3.5:35b")
    monkeypatch.chdir(tmp_path)
    (tmp_path / "schema.yaml").write_text(SCHEMA)
    (tmp_path / "text.txt").write_text("text")
    return calls


def extract(tmp_path, **options):
    pipeline.run_extraction_pipeline("schema.yaml", "text.txt", **options)
    name = "generated_responses" + ("" if options.get("with_dependencies", True) else "_without_dependencies")
    return json.loads((tmp_path / "output" / f"{name}.json").read_text())


@pytest.mark.parametrize("with_dependencies", [True, False])
def test_parallel_and_sequential_extractions_are_equal(model, tmp_path, monkeypatch, capsys, with_dependencies):
    results = []
    for requests in ("1", "4"):
        monkeypatch.setenv("ENGINE_PARALLEL_REQUESTS", requests)
        model.clear()
        found = extract(tmp_path, with_dependencies=with_dependencies)
        results.append((json.dumps(found), sorted(call.prompt for call in model)))
        assert (max(call.together for call in model) > 1) == (requests == "4")
        for line in capsys.readouterr().out.splitlines():
            if "TRACE:" in line:
                assert line.startswith("TRACE:") and line.count("TRACE:") == 1
                json.loads(line.split(":", 3)[3])
    assert results[0] == results[1]
    assert {"Drug", "Disease", "Gene", "Tumor", "Lymphoma"} <= set(found)


def test_a_class_starts_after_what_it_needs(model, tmp_path, capsys):
    found = extract(tmp_path)
    assert found["DrugTreatsDiseaseRelationship"]["DrugTreatsDiseaseRelationshipRelationships"]
    trace = [line.split(":")[1:3] for line in capsys.readouterr().out.splitlines() if line.startswith("TRACE:")]
    at = lambda event, name: trace.index([event, name])
    # Inherited classes are also extracted once without their parent
    last = lambda event, name: len(trace) - 1 - trace[::-1].index([event, name])
    assert at("NE_DONE", "Disease") < last("NE_START", "Tumor")
    assert last("NE_DONE", "Tumor") < last("NE_START", "Lymphoma")
    for relation, source in (("DrugTreatsDiseaseRelationship", "Drug"), ("GeneCausesDiseaseRelationship", "Gene")):
        assert at("NE_DONE", source) < at("RE_START", relation)
        assert last("NE_DONE", "Lymphoma") < at("RE_START", relation)


def test_a_model_error_stops_the_classes_not_started(monkeypatch):
    monkeypatch.setenv("ENGINE_PARALLEL_REQUESTS", "2")
    started = []

    def work(name):
        started.append(name)
        if name == 0:
            raise ModelError("unreachable")
        time.sleep(0.1)

    with pytest.raises(ModelError, match="unreachable"):
        parallel.run_by_dependency(range(20), work)
    assert len(started) < 6


def test_limit_and_circular_dependencies(monkeypatch):
    monkeypatch.setenv("ENGINE_PARALLEL_REQUESTS", "3")
    lock, active, most, done = threading.Lock(), [], [], []

    def work(name):
        with lock:
            active.append(name)
            most.append(len(active))
        time.sleep(0.02)
        with lock:
            active.remove(name)
            done.append(name)

    parallel.run_by_dependency("abcdefgh", work, depends_on={"a": "b", "b": "a", "c": "missing"})
    assert max(most) == 3 and sorted(done) == list("abcdefgh")
    monkeypatch.setenv("ENGINE_PARALLEL_REQUESTS", "many")
    assert parallel.max_requests() == parallel.DEFAULT_REQUESTS


def test_graphs_are_drawn_only_when_requested(model, tmp_path):
    found = extract(tmp_path, draw_graphs=False)
    assert not list((tmp_path / "generated" / "graphs").iterdir())
    assert extract(tmp_path) == found
    assert len(list((tmp_path / "generated" / "graphs").iterdir())) == 3
