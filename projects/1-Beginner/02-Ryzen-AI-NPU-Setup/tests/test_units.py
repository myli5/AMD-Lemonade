import numpy as np
import pytest

from hybrid_pipeline import winperf
from hybrid_pipeline.config import deep_merge
from hybrid_pipeline.onnx_stage import input_layout, load_labels, to_probabilities, top_k
from hybrid_pipeline.pipeline import build_prompt, cross_check
from hybrid_pipeline.stats import latency_stats, percentile
from hybrid_pipeline.telemetry import _integrate


def test_engine_parsing_and_adapter_roles():
    values = {
        "pid_10_luid_0x00000000_0x0000AAAA_phys_0_eng_0_engtype_3D": 40.0,
        "pid_11_luid_0x00000000_0x0000AAAA_phys_0_eng_0_engtype_3D": 70.0,
        "pid_11_luid_0x00000000_0x0000AAAA_phys_0_eng_1_engtype_Copy": 5.0,
        "pid_12_luid_0x00000000_0x0000BBBB_phys_0_eng_0_engtype_Compute 0": 30.0,
        "pid_13_luid_0x00000000_0x0000CCCC_phys_0_eng_0_engtype_3D": 0.0,
        "garbage": 1.0,
    }
    eng = winperf.parse_engine_instances(values)
    assert len(eng) == 5
    types = {}
    for e in eng:
        types.setdefault(e.luid, set()).add(e.engtype)
    roles = winperf.classify_adapters(types)
    assert roles["0x00000000_0x0000aaaa"] == "igpu"
    assert roles["0x00000000_0x0000bbbb"] == "npu"
    assert roles["0x00000000_0x0000cccc"] == "other"
    util = winperf.adapter_utilization(eng)
    assert util["0x00000000_0x0000aaaa"] == 100.0  # 40 + 70 capped
    assert winperf.adapter_utilization(eng, {10})["0x00000000_0x0000aaaa"] == 40.0


def test_adapter_memory_parsing():
    mem = winperf.parse_adapter_instances({"luid_0x00000000_0x0000AAAA_phys_0": 1024.0})
    assert mem == {"0x00000000_0x0000aaaa": 1024.0}


def test_stats():
    s = latency_stats([1, 2, 3, 4, 5])
    assert s["p50_ms"] == 3 and s["min_ms"] == 1 and s["max_ms"] == 5
    assert percentile([0, 10], 90) == pytest.approx(9.0)
    assert latency_stats([]) == {}


def test_integrate_energy():
    samples = [{"t": 1.0, "p": 10.0}, {"t": 2.0, "p": 20.0}]
    # flat 10 W for 1 s before, trapezoid 15 J, flat 20 W for 1 s after
    assert _integrate(samples, "p", 0.0, 3.0) == pytest.approx(10 + 15 + 20)


def test_input_layout():
    assert input_layout(["N", 3, 224, 224]) == ("NCHW", 224, 224, None)
    assert input_layout([1, 224, 224, 3]) == ("NHWC", 224, 224, 1)


def test_probabilities_and_topk(tmp_path):
    labels_file = tmp_path / "synset.txt"
    labels_file.write_text("n01 cat, kitty\nn02 dog\nn03 fish\n")
    labels = load_labels(str(labels_file))
    assert labels == ["cat", "dog", "fish"]
    probs = to_probabilities(np.array([1.0, 3.0, 2.0]))
    assert probs.sum() == pytest.approx(1.0)
    top = top_k(probs, labels, 2)
    assert [t["label"] for t in top] == ["dog", "fish"]
    # 1001-class (TF background) output maps index 2 -> labels[1]
    top = top_k(np.array([0.0, 0.1, 0.9, 0.0]), labels, 1)
    assert top[0]["label"] == "dog"


def _stage(model, preds):
    return {"status": "ok", "model": model, "predictions": [
        {"image": img, "top": [{"index": i, "label": lab, "prob": p}]} for img, i, lab, p in preds]}


def test_cross_check_and_prompt():
    npu = _stage("m.onnx", [("a.jpg", 1, "dog", 0.9), ("b.jpg", 2, "cat", 0.4)])
    igpu = _stage("m.onnx", [("a.jpg", 1, "dog", 0.91), ("b.jpg", 3, "fox", 0.5)])
    xc = cross_check(npu, igpu)
    assert xc["top1_agreement"] == 0.5 and xc["same_model"]
    prompt = build_prompt(npu, igpu, xc)
    assert "a.jpg: dog 90.0%" in prompt
    assert "NPU says cat, iGPU says fox" in prompt
    assert cross_check(npu, {"status": "error"}) is None
    assert build_prompt(None, None, None) is None


def test_deep_merge():
    assert deep_merge({"a": {"b": 1, "c": 2}}, {"a": {"c": 3}}) == {"a": {"b": 1, "c": 3}}


def test_parse_vitisai_log():
    from hybrid_pipeline.pipeline import parse_vitisai_log

    log = """I2026 stat.cpp:198] [Vitis AI EP] No. of Operators :
I2026 stat.cpp:198]    NPU   398 
I2026 stat.cpp:198] VITIS_EP_CPU     2 
I2026 stat.cpp:198] [Vitis AI EP] No. of Subgraphs :
I2026 stat.cpp:198]    NPU     1 
I2026 stat.cpp:198] Actually running on NPU      1"""
    r = parse_vitisai_log(log)
    assert r["device_nodes"] == {"NPU": 398, "VITIS_EP_CPU": 2}
    assert r["npu_node_fraction"] == 398 / 400 and r["running_on_npu"]
    assert parse_vitisai_log("nothing") is None
