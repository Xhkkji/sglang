import hashlib
import importlib.util
import json
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[4]
spec = importlib.util.spec_from_file_location(
    "prepare_loogle", ROOT / "benchmark/hicache/strata/prepare_loogle.py"
)
prepare = importlib.util.module_from_spec(spec)
spec.loader.exec_module(prepare)


def test_reuse_cohort_preserves_real_rows_and_deterministic_selection(monkeypatch):
    import sys

    monkeypatch.setitem(sys.modules, "prepare_loogle", prepare)
    spec = importlib.util.spec_from_file_location(
        "prepare_reuse_trace", ROOT / "benchmark/hicache/strata/prepare_reuse_trace.py"
    )
    reuse = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(reuse)
    rows = [
        dict(id=f"{doc}:{q:02d}", document=doc, input_tokens=length)
        for doc, length, count in [
            ("a", 29000, 25),
            ("b", 27000, 24),
            ("short", 1000, 30),
            ("few", 30000, 23),
        ]
        for q in range(count)
    ]
    before = json.dumps(rows)
    selected, documents = reuse.select(dict(requests=rows), documents=2)
    assert documents == ["a", "b"]
    assert len(selected) == len({r["id"] for r in selected}) == 48
    assert all(any(r is source for source in rows) for r in selected)
    assert json.dumps(rows) == before
    assert reuse.select(dict(requests=list(reversed(rows))), documents=2) == (
        selected,
        documents,
    )
    with pytest.raises(ValueError, match="not enough"):
        reuse.select(dict(requests=rows), documents=3)


class Tokenizer:
    chat_template = "test-template"

    def encode(self, text, **kwargs):
        return list(text.encode())

    def apply_chat_template(self, messages, **kwargs):
        return self.encode(messages[0]["content"])


def row(identity, body="document", task="shortdep_qa", title="title"):
    return dict(
        id=identity,
        doc_id="split-specific-" + identity,
        context=body,
        task=task,
        title=title,
        question="Question " + identity,
        answer="answer",
    )


def test_context_join_ignores_split_ids_and_rejects_title_only_match():
    data = prepare.prepare(
        [row("a")],
        [row("b", task="longdep_qa"), row("c", body="different", task="longdep_qa")],
        Tokenizer(),
        1024,
    )
    assert data["source_documents"] == 1 and data["source_queries"] == 2
    assert {r["id"] for r in data["requests"]} == {"shortdep_qa:a", "longdep_qa:b"}
    assert len({r["document"] for r in data["requests"]}) == 1


def test_oversize_is_rejected_not_truncated_and_output_is_bounded():
    data = prepare.prepare([row("a"), row("b", "x" * 3000)], [], Tokenizer(), 1024)
    assert len(data["requests"]) == 1
    assert data["requests"][0]["output_tokens"] == 6
    assert data["rejected"][0]["reason"] == "context_limit"
    assert list(data["documents"].values()) == ["document"]
    with pytest.raises(ValueError, match="duplicate"):
        prepare.prepare([row("a"), row("a")], [], Tokenizer())


def test_trace_reproducibility_and_rate_scaling():
    rows = [{"id": str(i)} for i in range(20)]
    a = prepare.make_trace(rows, 42, 1)
    assert a == prepare.make_trace(rows, 42, 1)
    b = prepare.make_trace(rows, 42, 2)
    assert [x["id"] for x in a["requests"]] == [x["id"] for x in b["requests"]]
    assert len({x["id"] for x in a["requests"]}) == 20
    assert all(
        x["timestamp_ms"] == 2 * y["timestamp_ms"]
        for x, y in zip(a["requests"], b["requests"])
    )
    for invalid in [0, -1, float("inf"), float("nan")]:
        with pytest.raises(ValueError):
            prepare.make_trace(rows, 42, invalid)


def prepared(tmp_path):
    data = prepare.prepare([row("a"), row("b")], [], Tokenizer(), 1024)
    data["tokenizer"] = {
        "chat_template_sha256": prepare.digest(Tokenizer.chat_template)
    }
    raw = json.dumps(data).encode()
    (tmp_path / "bundle.json").write_bytes(raw)
    trace = prepare.make_trace(data["requests"], 42, 1)
    trace.update(bundle="bundle.json", bundle_sha256=hashlib.sha256(raw).hexdigest())
    path = tmp_path / "trace.json"
    path.write_text(json.dumps(trace))
    return path, trace, data


def test_replay_uses_verified_token_ids_and_frozen_order(tmp_path):
    from sglang.benchmark.datasets.frozen_prefix import FrozenPrefixDataset

    path, trace, data = prepared(tmp_path)
    rows = FrozenPrefixDataset(str(path), -1).load(Tokenizer())
    lookup = {r["id"]: r for r in data["requests"]}
    assert len(rows) == 2
    for r, t in zip(rows, trace["requests"]):
        source = lookup[t["id"]]
        assert r.timestamp == t["timestamp_ms"]
        assert r.prompt_len == len(r.prompt) == source["input_tokens"]
        assert r.output_len == source["output_tokens"]
    assert len(FrozenPrefixDataset(str(path), 1).load(Tokenizer())) == 1


@pytest.mark.parametrize("fault", ["bundle", "template", "order", "duplicate"])
def test_replay_rejects_changed_data_and_invalid_trace(tmp_path, fault):
    from sglang.benchmark.datasets.frozen_prefix import FrozenPrefixDataset

    path, trace, data = prepared(tmp_path)
    tok = Tokenizer()
    if fault == "bundle":
        (tmp_path / "bundle.json").write_text("{}")
    elif fault == "template":
        tok.chat_template = "different"
    elif fault == "order":
        trace["requests"][1]["timestamp_ms"] = -1
    else:
        trace["requests"][1]["id"] = trace["requests"][0]["id"]
    path.write_text(json.dumps(trace))
    with pytest.raises(ValueError):
        FrozenPrefixDataset(str(path), -1).load(tok)
