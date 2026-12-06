import json

import pytest

from ftpipe.config import load_config
from ftpipe.data import detect_format, normalize, prepare, split, validate


def test_detect_and_normalize_formats():
    alpaca = {"instruction": "Add", "input": "2+2", "output": "4"}
    pc = {"prompt": "Hi", "completion": "Hello"}
    sharegpt = {"conversations": [{"from": "human", "value": "Q"}, {"from": "gpt", "value": "A"}]}
    assert detect_format(alpaca) == "alpaca"
    assert detect_format(pc) == "prompt_completion"
    assert detect_format(sharegpt) == "messages"

    msgs = normalize(alpaca, "auto", "SYS")
    assert msgs[0] == {"role": "system", "content": "SYS"}
    assert msgs[1]["content"] == "Add\n\n2+2"
    assert normalize(sharegpt, "auto", None) == [{"role": "user", "content": "Q"},
                                                 {"role": "assistant", "content": "A"}]


def test_validate_rejects_bad_conversations():
    assert validate([{"role": "assistant", "content": "x"}], 1) == "must_start_with_user"
    assert validate([{"role": "user", "content": "x"}], 1) == "must_end_with_assistant"
    assert validate([{"role": "user", "content": "x"}, {"role": "assistant", "content": ""}], 1) == "too_short"
    assert validate([{"role": "user", "content": "a"}, {"role": "user", "content": "b"},
                     {"role": "assistant", "content": "c"}], 1) == "roles_not_alternating"


def test_split_is_deterministic_and_complete():
    rows = list(range(100))
    a = split(rows, 0.1, 0.2, seed=1)
    b = split(rows, 0.1, 0.2, seed=1)
    assert a == b
    train, val, test = a
    assert (len(train), len(val), len(test)) == (70, 10, 20)
    assert sorted(train + val + test) == rows


def test_prepare_end_to_end(tmp_path):
    src = tmp_path / "raw.jsonl"
    rows = [{"prompt": f"q{i}", "completion": f"a{i}"} for i in range(20)]
    rows += [{"prompt": "q0", "completion": "a0"}, {"prompt": "", "completion": "x"}, {"foo": 1}]
    src.write_text("\n".join(json.dumps(r) for r in rows), encoding="utf-8")
    cfg = load_config(None, [f"data.source={src.as_posix()}", f"output_dir={tmp_path.as_posix()}",
                             "run_name=t", "data.max_test_samples=2"])
    out = prepare(cfg)
    s = out["stats"]
    assert s["kept"] == 20
    assert s["rejected"] == {"duplicate": 1, "too_short": 1, "unrecognized_format": 1}
    assert (s["train"], s["val"], s["test"]) == (16, 2, 2)
    assert len((tmp_path / "t" / "data" / "train.jsonl").read_text().splitlines()) == 16


def test_unknown_config_key_rejected():
    with pytest.raises(ValueError):
        load_config(None, ["train.epochz=1"])
