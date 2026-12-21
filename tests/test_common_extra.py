import json
from pathlib import Path

import numpy as np
import pytest
from PIL import Image

import nitpick_chan.common as nc


def test_decode_bytes_variants():
    assert nc._decode_bytes(b"ASCII\x00\x00\x00hello") == "hello"
    assert nc._decode_bytes(b"UNICODE\x00\x00\x00h\x00i\x00") == "hi"
    assert nc._decode_bytes(b"plain") == "plain"
    assert nc._decode_bytes(None) == ""
    assert nc._decode_bytes(123) == "123"


def test_strip_prefix_variants():
    assert nc._strip_prefix("workflow:{x}") == "{x}"
    assert nc._strip_prefix("prompt:{x}") == "{x}"
    assert nc._strip_prefix("sd-metadata:{x}") == "{x}"
    assert nc._strip_prefix(" {x}") == "{x}"


def test_node_text_and_title():
    assert nc._node_text({"inputs": {"text": "abc"}}) == "abc"
    assert nc._node_text({"widgets_values": ["xyz"]}) == "xyz"
    assert nc._node_text({"inputs": {"text": "  "}}) == ""
    assert nc._node_text({}) == ""
    assert nc._node_title({"title": "Positive Prompt"}) == "Positive Prompt"
    assert nc._node_title({"_meta": {"title": "Negative"}}) == "Negative"
    assert nc._node_title({}) == ""


def test_is_sampler_node_variants():
    assert nc._is_sampler_node({"inputs": {"positive": ["1", 0]}}, "KSampler") is True
    assert nc._is_sampler_node({"inputs": [{"name": "positive"}]}, "SamplerCustom") is True
    assert nc._is_sampler_node({"inputs": {"x": 1}}, "KSampler") is False
    assert nc._is_sampler_node({}, "CLIPTextEncode") is False


def test_parse_comfy_json_invalid_and_dict():
    assert nc.parse_comfy_json("not json") == {"positive": "", "negative": "", "all": ""}
    assert nc.parse_comfy_json("") == {"positive": "", "negative": "", "all": ""}
    assert nc.parse_comfy_json({"nodes": []}) == {"positive": "", "negative": "", "all": ""}
    assert nc.parse_comfy_json({"3": {"class_type": "KSampler", "inputs": {"positive": ["6", 0]}}, "6": {"class_type": "CLIPTextEncode", "inputs": {"text": "p"}}})["positive"] == "p"


def test_parse_comfy_api_fallback_titles():
    data = {
        "6": {"class_type": "CLIPTextEncode", "inputs": {"text": "pos"}, "_meta": {"title": "CLIP Text Encode (Positive Prompt)"}},
        "7": {"class_type": "CLIPTextEncode", "inputs": {"text": "neg"}, "_meta": {"title": "CLIP Text Encode (Negative Prompt)"}},
    }
    parsed = nc.parse_comfy_json(json.dumps(data))
    assert parsed["positive"] == "pos"
    assert parsed["negative"] == "neg"


def test_parse_comfy_ui_fallback_titles():
    data = {
        "nodes": [
            {"id": 6, "type": "CLIPTextEncode", "widgets_values": ["pos"], "title": "CLIP Text Encode (Positive Prompt)"},
            {"id": 7, "type": "CLIPTextEncode", "widgets_values": ["neg"], "title": "CLIP Text Encode (Negative Prompt)"},
        ],
        "links": [],
    }
    parsed = nc.parse_comfy_json(json.dumps(data))
    assert parsed["positive"] == "pos"
    assert parsed["negative"] == "neg"


def test_extract_a1111_bytes_and_prompt_prefix():
    raw = b"Prompt: hello\nNegative prompt: bad\nSteps: 20"
    parsed = nc.extract_a1111_prompt(raw)
    assert parsed["positive"] == "hello"
    assert parsed["negative"] == "bad"


def test_extract_metadata_missing_file(tmp_path):
    assert nc.extract_metadata_from_image(tmp_path / "missing.png") == {"positive": "", "negative": "", "all": ""}


def test_extract_prompt_from_image_modes_default(tmp_path):
    p = tmp_path / "img.png"
    Image.fromarray(np.random.randint(0, 255, (16, 16, 3), dtype=np.uint8)).save(p)
    assert nc.extract_prompt_from_image(p) == ""
    assert nc.extract_prompt_from_image(p, "negative") == ""
    assert nc.extract_prompt_from_image(p, "full") == ""
    assert nc.extract_prompt_from_image(p, "all") == ""


def test_gather_files_single_file(tmp_path):
    p = tmp_path / "a.png"
    Image.fromarray(np.random.randint(0, 255, (16, 16, 3), dtype=np.uint8)).save(p)
    assert nc.gather_files(p) == [p]
    assert nc.gather_files(tmp_path / "missing") == []


def test_compute_boundaries_methods():
    data = np.linspace(0, 1, 20)
    for method in ("jenks", "kmeans", "gmm", "percentile", "equal_width"):
        b, tiers = nc.compute_boundaries(data, 4, method)
        assert tiers == 4
        assert len(b) == 5
        assert np.all(np.diff(b) >= 0)


def test_compute_boundaries_unknown_method():
    with pytest.raises(ValueError):
        nc.compute_boundaries([1.0, 2.0], 2, "nope")


def test_compute_boundaries_jenks_fallback():
    # jenkspy requires unique values; with duplicates and requested tiers > unique
    # tiers are clamped, so fallback path is not hit; force fallback by monkeypatch.
    import nitpick_chan.common as mod
    original = mod.jenks_breaks
    try:
        mod.jenks_breaks = lambda d, n: mod.percentile_breaks(d, n)
        b, tiers = mod.compute_boundaries([0.1, 0.2, 0.3], 3, "jenks")
        assert tiers == 3
    finally:
        mod.jenks_breaks = original


def test_assign_tiers_list():
    boundaries = np.array([0.0, 0.5, 1.0])
    assert nc.assign_tiers([0.1, 0.5, 0.9, float("nan")], boundaries, 2) == [0, 1, 1, -1]


def test_extract_prompts_parallel_order():
    import numpy as np
    import tempfile
    from PIL import Image
    tmp = Path(tempfile.mkdtemp())
    files = []
    for i in range(3):
        p = tmp / f"{i}.png"
        Image.fromarray(np.random.randint(0, 255, (16, 16, 3), dtype=np.uint8)).save(p)
        files.append(p)
    _, prompts = nc.extract_prompts_parallel(files, max_workers=2)
    assert len(prompts) == len(files)
    assert all(p == nc.GENERIC_PROMPT for p in prompts)
