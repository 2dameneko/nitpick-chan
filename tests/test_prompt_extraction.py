import json
from pathlib import Path

import numpy as np
import pytest
from PIL import Image

import nitpick_chan.common as nc


def _make_png(path: Path, metadata: dict, size=(64, 64)):
    from PIL import PngImagePlugin
    img = Image.fromarray(np.random.randint(0, 255, (size[1], size[0], 3), dtype=np.uint8))
    info = PngImagePlugin.PngInfo()
    for key, value in metadata.items():
        info.add_text(key, value)
    img.save(path, format="PNG", pnginfo=info)
    return path


def test_parse_comfy_api_positive_only():
    data = {
        "3": {"class_type": "KSampler", "inputs": {"positive": ["6", 0], "negative": ["7", 0]}},
        "6": {"class_type": "CLIPTextEncode", "inputs": {"text": "good prompt"}},
        "7": {"class_type": "CLIPTextEncode", "inputs": {"text": "bad prompt"}},
    }
    parsed = nc.parse_comfy_json(json.dumps(data))
    assert parsed["positive"] == "good prompt"
    assert parsed["negative"] == "bad prompt"


def test_parse_comfy_api_with_prefix():
    data = {
        "3": {"class_type": "KSampler", "inputs": {"positive": ["6", 0], "negative": ["7", 0]}},
        "6": {"class_type": "CLIPTextEncode", "inputs": {"text": "good"}},
        "7": {"class_type": "CLIPTextEncode", "inputs": {"text": "bad"}},
    }
    parsed = nc.parse_comfy_json("prompt:" + json.dumps(data))
    assert parsed["positive"] == "good"


def test_parse_comfy_ui_positive_only():
    data = {
        "nodes": [
            {"id": 6, "type": "CLIPTextEncode", "inputs": [{"name": "clip", "link": 74}], "widgets_values": ["good prompt"]},
            {"id": 7, "type": "CLIPTextEncode", "inputs": [{"name": "clip", "link": 75}], "widgets_values": ["bad prompt"]},
            {"id": 3, "type": "KSampler", "inputs": [
                {"name": "positive", "link": 46},
                {"name": "negative", "link": 52},
            ], "widgets_values": [1, "randomize", 6, 1, "euler", "beta57", 1]},
        ],
        "links": [
            [46, 6, 0, 3, 1, "CONDITIONING"],
            [52, 7, 0, 3, 2, "CONDITIONING"],
        ],
    }
    parsed = nc.parse_comfy_json(json.dumps(data))
    assert parsed["positive"] == "good prompt"
    assert parsed["negative"] == "bad prompt"


def test_parse_comfy_ui_trace_through_conditioning_nodes():
    data = {
        "nodes": [
            {"id": 10, "type": "ConditioningCombine", "inputs": [
                {"name": "conditioning_1", "link": 100},
                {"name": "conditioning_2", "link": 101},
            ]},
            {"id": 6, "type": "CLIPTextEncode", "inputs": [], "widgets_values": ["positive text"]},
            {"id": 7, "type": "CLIPTextEncode", "inputs": [], "widgets_values": ["negative text"]},
            {"id": 3, "type": "KSampler", "inputs": [
                {"name": "positive", "link": 102},
                {"name": "negative", "link": 103},
            ]},
        ],
        "links": [
            [100, 6, 0, 10, 0, "CONDITIONING"],
            [101, 7, 0, 10, 1, "CONDITIONING"],
            [102, 10, 0, 3, 1, "CONDITIONING"],
            [103, 7, 0, 3, 2, "CONDITIONING"],
        ],
    }
    parsed = nc.parse_comfy_json(json.dumps(data))
    assert "positive text" in parsed["positive"]
    assert parsed["negative"] == "negative text"


def test_extract_a1111_prompt():
    raw = "Prompt: hello world\nNegative prompt: bad quality\nSteps: 20, Sampler: Euler"
    parsed = nc.extract_a1111_prompt(raw)
    assert parsed["positive"] == "hello world"
    assert parsed["negative"] == "bad quality"


def test_extract_a1111_unknown_is_empty():
    parsed = nc.extract_a1111_prompt("unknown\nNegative prompt: unknown\nSteps: 20")
    assert parsed["positive"] == ""
    assert parsed["negative"] == ""


def test_png_comfy_metadata(tmp_path):
    data = {
        "3": {"class_type": "KSampler", "inputs": {"positive": ["6", 0], "negative": ["7", 0]}},
        "6": {"class_type": "CLIPTextEncode", "inputs": {"text": "png positive"}},
        "7": {"class_type": "CLIPTextEncode", "inputs": {"text": "png negative"}},
    }
    png = _make_png(tmp_path / "a.png", {"prompt": json.dumps(data)})
    parsed = nc.extract_metadata_from_image(png)
    assert parsed["positive"] == "png positive"
    assert parsed["negative"] == "png negative"


def test_png_a1111_parameters(tmp_path):
    png = _make_png(tmp_path / "b.png", {"parameters": "Prompt: a1111 pos\nNegative prompt: a1111 neg\nSteps: 20"})
    parsed = nc.extract_metadata_from_image(png)
    assert parsed["positive"] == "a1111 pos"
    assert parsed["negative"] == "a1111 neg"


def test_webp_exif_comfy_metadata(tmp_path):
    data = {
        "3": {"class_type": "KSampler", "inputs": {"positive": ["6", 0], "negative": ["7", 0]}},
        "6": {"class_type": "CLIPTextEncode", "inputs": {"text": "webp positive"}},
        "7": {"class_type": "CLIPTextEncode", "inputs": {"text": "webp negative"}},
    }
    exif = Image.Exif()
    exif[0x010f] = "workflow:" + json.dumps({"nodes": []})
    exif[0x0110] = "prompt:" + json.dumps(data)
    img = Image.fromarray(np.random.randint(0, 255, (64, 64, 3), dtype=np.uint8))
    img.save(tmp_path / "c.webp", format="WEBP", exif=exif.tobytes())
    parsed = nc.extract_metadata_from_image(tmp_path / "c.webp")
    assert parsed["positive"] == "webp positive"
    assert parsed["negative"] == "webp negative"


def test_webp_exif_usercomment_a1111(tmp_path):
    exif = Image.Exif()
    exif[0x9286] = b"ASCII\x00\x00\x00" + b"Prompt: uc pos\nNegative prompt: uc neg\nSteps: 20"
    img = Image.fromarray(np.random.randint(0, 255, (64, 64, 3), dtype=np.uint8))
    img.save(tmp_path / "d.webp", format="WEBP", exif=exif.tobytes())
    parsed = nc.extract_metadata_from_image(tmp_path / "d.webp")
    assert parsed["positive"] == "uc pos"


def test_extract_prompt_modes(tmp_path):
    data = {
        "3": {"class_type": "KSampler", "inputs": {"positive": ["6", 0], "negative": ["7", 0]}},
        "6": {"class_type": "CLIPTextEncode", "inputs": {"text": "pos"}},
        "7": {"class_type": "CLIPTextEncode", "inputs": {"text": "neg"}},
    }
    png = _make_png(tmp_path / "e.png", {"prompt": json.dumps(data)})
    assert nc.extract_prompt_from_image(png, "positive") == "pos"
    assert nc.extract_prompt_from_image(png, "negative") == "neg"
    assert nc.extract_prompt_from_image(png, "full") == "pos\nneg"
    assert nc.extract_prompt_from_image(png, "all") == "pos\nneg"


def test_extract_prompts_parallel_fallback():
    files = [Path("nonexistent.png")]
    _, prompts = nc.extract_prompts_parallel(files, max_workers=1)
    assert prompts == [nc.GENERIC_PROMPT]


def test_gather_files_and_parse_tier(tmp_path):
    (tmp_path / "a.png").write_bytes(b"x")
    (tmp_path / "b.txt").write_text("x")
    sub = tmp_path / "sub"
    sub.mkdir()
    (sub / "c.webp").write_bytes(b"x")
    files = nc.gather_files(tmp_path, recursive=True)
    assert len(files) == 2
    assert nc.parse_tier("3 ultra best") == 3
    assert nc.parse_tier("x") == -1


def test_assign_tier_nan_and_boundaries():
    boundaries = np.array([0.1, 0.2, 0.5, 0.7, 0.9])
    assert nc.assign_tier(float("nan"), boundaries, 4) == -1
    assert nc.assign_tier(0.1, boundaries, 4) == 0
    assert nc.assign_tier(0.2, boundaries, 4) == 1
    assert nc.assign_tier(0.5, boundaries, 4) == 2
    assert nc.assign_tier(0.9, boundaries, 4) == 3


def test_compute_boundaries_clamps():
    boundaries, tiers = nc.compute_boundaries([0.1, 0.2, 0.5, 0.9], 10, "jenks")
    assert tiers == 4
    assert len(boundaries) == 5
    boundaries2, tiers2 = nc.compute_boundaries([0.1, 0.2, 0.5, 0.9], 5, "kmeans")
    assert tiers2 == 4


def test_compute_boundaries_empty():
    boundaries, tiers = nc.compute_boundaries([], 5, "jenks")
    assert tiers == 0
    assert len(boundaries) == 0
