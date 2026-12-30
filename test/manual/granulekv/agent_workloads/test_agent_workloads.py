"""Unit tests without weights, hardware, a live service, or a dataset."""

import json
import random

import pytest

from build_sets import choose
from capacity import PAGE, Reuse, calibrate, pages, replay
from prepare import common, is_observation, normalize, split, turns


def test_observation_formats():
    raw = [
        {"role": "system", "content": "system"},
        {"role": "user", "content": [{"type": "text", "text": "question"}]},
        {
            "role": "assistant",
            "content": None,
            "tool_calls": [
                {"id": "q", "function": {"name": "look", "arguments": '{"text":"a"}'}}
            ],
        },
        {
            "role": "tool",
            "tool_call_ids": ["q"],
            "content": [{"type": "text", "text": "result"}],
        },
    ]
    result = normalize(raw)
    assert result[1]["content"] == "question"
    assert result[2]["tool_calls"][0]["function"]["arguments"] == {"text": "a"}
    assert isinstance(raw[2]["tool_calls"][0]["function"]["arguments"], str)
    assert result[3]["tool_call_ids"] == ["q"]
    assert is_observation(result[-1], "tau-bench", 3)
    msg = dict(role="user", content="OBSERVATION: result")
    assert is_observation(msg, "swe-smith", 3)
    assert not is_observation(msg, "sharegpt", 3)
    assert not is_observation(msg, "swe-smith", 1)
    with pytest.raises(ValueError, match="non_text"):
        normalize([dict(role="user", content=[{"type": "image"}])])


class CharTokenizer:
    @property
    def backend_tokenizer(self):
        return self

    def encode(self, text, **kwargs):
        self.ids = list(text)
        return self

    def apply_chat_template(self, messages, **kwargs):
        return "".join(
            "<|im_start|>" + m["role"] + "\n" + m["content"] + "<|im_end|>\n"
            for m in messages
        )


def test_parent_and_page_alignment():
    tok = CharTokenizer()
    messages = [
        dict(role=r, content=c)
        for r, c in (
            ("user", "U"),
            ("assistant", "A"),
            ("user", "Observation: X"),
            ("assistant", "B"),
        )
    ]
    first, second = turns(tok, "swe-smith", messages)
    assert first["parent"] is None and first["reusable_tokens"] == 0
    assert second["parent"] == 0 and second["user_turn"] == 1
    assert second["tool_tokens"] == len("Observation: X")
    assert second["previous_prompt_lcp"] == first["prompt_tokens"]
    assert second["reusable_tokens"] == first["prompt_tokens"] + 1
    assert (
        second["extend_tokens"]
        == second["prompt_tokens"] - second["reusable_tokens"] // 16 * 16
    )
    assert common([0, 1], [0, 2, 3]) == 1
    messages[0]["content"] = "<|im_start|>"
    with pytest.raises(ValueError):
        turns(tok, "swe-smith", messages)


def test_select_by_distinct_task():
    rows = [
        dict(
            session=str(i),
            task=str(i // 2),
            split="screen",
            calls=[dict(call=j, prompt_tokens=5000 + j * 1000) for j in range(8)],
        )
        for i in range(30)
    ]
    groups = choose(rows, "swe-smith")
    assert groups == choose(rows[::-1], "swe-smith")
    chosen = [r["task"] for group, _ in groups.values() for r in group]
    assert len(chosen) == len(set(chosen)) == 12
    assert split(chosen[0]) in {"screen", "validation"}


def test_reuse_distance_against_naive():
    trace = random.Random(42).choices(range(15), k=150)
    tree = Reuse(len(trace))
    last = {}
    for i, key in enumerate(trace):
        expected = None if key not in last else len(set(trace[last[key] + 1 : i]))
        assert tree.access(key) == expected
        last[key] = i


def test_complete_pages_include_parent():
    intern = {}
    assert pages([1] * 15, intern) == []
    a = pages([1] * 16 + [2] * 16, intern)
    b = pages([3] * 16 + [2] * 16, intern)
    assert a[1] != b[1] and a == pages([1] * 16 + [2] * 16, intern)
    assert PAGE == 1572864


def test_order_and_budget():
    trace = [[([1], [2]), ([1, 2, 3], [])], [([4], []), ([4], [])]]
    short = replay(trace, 1)
    wide = replay(trace, 2)
    assert short["schedule"] == [[0, 0], [0, 1], [1, 0], [1, 1]]
    assert wide["schedule"] == [[0, 0], [1, 0], [0, 1], [1, 1]]
    assert wide["repeated_reads"] == 3 and wide["unique_pages"] == 4
    assert wide["budgets"]["6/4"]["cpu_pages"] == 2538
    assert wide["budgets"]["6/4"]["gpu_hits"] == 3
    pageset = list(range(7000))
    pressure = replay([[(pageset, []), (pageset, [])]], 1)
    assert pressure["budgets"]["6/4"]["reloaded_pages"] == 7000
    assert pressure["budgets"]["6/8"]["cpu_hits"] == 7000


def test_mooncake_only_full_blocks(tmp_path):
    path = tmp_path / "sample.jsonl"
    path.write_text(
        "\n".join(
            json.dumps(
                dict(input_length=513, output_length=12, timestamp=i, hash_ids=[1, 2])
            )
            for i in (5, 1)
        )
    )
    assert calibrate(path)["repeated_blocks"] == 1


def test_cohorts_share_prefix_ids_and_exclude_same_task(monkeypatch):
    import capacity

    def histories(tok, rows):
        assert tok == "offline"
        return [[([1, i + 2], [])] for i, _ in enumerate(rows)]

    monkeypatch.setattr(capacity, "histories", histories)
    rows = [dict(task=i, session=i) for i in range(12)]
    sets = dict(pressure=rows[:4], small=rows[4:])
    cases = capacity.sensitivity("offline", sets)
    assert [r["width"] for r in cases.values()] == [8, 10, 12]
    assert cases["pressure+small4"]["unique_pages"] == 9
    assert cases["pressure+small8"]["sessions"] == list(range(12))
    sets["small"][0] = rows[0]
    with pytest.raises(ValueError, match="repeated task"):
        capacity.sensitivity("offline", sets)


def test_scale_snapshot_preserves_turns_and_task_split(tmp_path):
    import gzip

    from scale import select

    path = tmp_path / "sample.jsonl.gz"
    with gzip.open(path, "wt") as stream:
        for i, (split_name, task, last) in enumerate(
            [
                ("screen", "a", 110),
                ("screen", "a", 120),
                ("screen", "b", 126),
                ("validation", "c", 120),
            ]
        ):
            row = dict(
                task=task,
                session=str(i),
                split=split_name,
                calls=[dict(prompt_tokens=n, output_tokens=4) for n in (16, 100, last)],
            )
            stream.write(json.dumps(row) + "\n")
    rows = select(path, 100, 128, 4, 2, "screen")
    assert len(rows) == 1
    assert rows[0]["task"] == "a" and rows[0]["start"] == 1
    assert rows[0]["calls"][0]["prompt_tokens"] == 100
    assert select(path, 100, 128, 4, 2, "validation")[0]["task"] == "c"
