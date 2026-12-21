"""
Metadata and prompt extraction for nitpick-chan.

Supports:
- ComfyUI API graph (KSampler positive/negative traced through conditioning nodes)
- ComfyUI UI workflow (links/nodes tracing)
- Automatic1111 `parameters` text
- EXIF tags in PNG/JPEG/WEBP (0x0110 prompt, 0x010f workflow, 0x9286 UserComment)
- Generic JSON metadata (sd-metadata / NovelAI prompt fields)
"""

import json
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
from typing import Any, Dict, List, Tuple, Union

from PIL import Image
from tqdm import tqdm

from .constants import GENERIC_PROMPT

_EMPTY_META = {"positive": "", "negative": "", "all": ""}


def _strip_prefix(raw: Any) -> str:
    raw_str = str(raw).strip()
    for prefix in ("workflow:", "prompt:", "sd-metadata:"):
        if raw_str.startswith(prefix):
            raw_str = raw_str[len(prefix):]
            break
    return raw_str


def _decode_bytes(raw: Any) -> str:
    if isinstance(raw, bytes):
        try:
            if raw.startswith(b"ASCII\x00\x00\x00"):
                raw = raw[8:]
            elif raw.startswith(b"UNICODE\x00\x00\x00"):
                raw = raw[10:]
                try:
                    return raw.decode("utf-16-le", errors="ignore")
                except Exception:
                    pass
            return raw.decode("utf-8", errors="ignore")
        except Exception:
            return ""
    if raw is None:
        return ""
    return str(raw)


def _node_text(node: Any) -> str:
    if not isinstance(node, dict):
        return ""
    inputs = node.get("inputs", {})
    if isinstance(inputs, dict):
        t = inputs.get("text")
        if isinstance(t, str) and t.strip():
            return t.strip()
    wv = node.get("widgets_values")
    if isinstance(wv, list) and wv:
        t = wv[0]
        if isinstance(t, str) and t.strip():
            return t.strip()
    return ""


def _node_title(node: Any) -> str:
    if not isinstance(node, dict):
        return ""
    title = node.get("title") or node.get("_meta", {}).get("title") or ""
    return str(title).strip()


def _is_sampler_node(node: Any, node_type: str) -> bool:
    t = str(node_type).lower()
    if "sampler" not in t:
        return False
    inputs = node.get("inputs", {}) if isinstance(node, dict) else {}
    if isinstance(inputs, dict):
        return "positive" in inputs or "negative" in inputs
    if isinstance(inputs, list):
        names = {str(i.get("name", "")).lower() for i in inputs if isinstance(i, dict)}
        return "positive" in names or "negative" in names
    return False


def _parse_comfy_api(data: Dict[str, Any]) -> Dict[str, str]:
    nodes = data
    samplers: List[Tuple[str, Dict[str, Any]]] = []
    for nid, node in nodes.items():
        if isinstance(node, dict) and _is_sampler_node(node, node.get("class_type", "")):
            samplers.append((str(nid), node))

    def trace_link(link: Any, visited: set) -> List[str]:
        if isinstance(link, list) and len(link) >= 1:
            target_id = str(link[0])
            if target_id in visited:
                return []
            visited.add(target_id)
            target = nodes.get(target_id)
            if not isinstance(target, dict):
                return []
            t = _node_text(target)
            if t:
                return [t]
            inp = target.get("inputs", {})
            texts: List[str] = []
            if isinstance(inp, dict):
                for key, value in inp.items():
                    if key in ("conditioning", "conditioning_1", "conditioning_2", "positive", "negative"):
                        texts.extend(trace_link(value, visited))
            return texts
        return []

    positive_texts: List[str] = []
    negative_texts: List[str] = []
    for _, sampler in samplers:
        inp = sampler.get("inputs", {})
        if isinstance(inp, dict):
            pos = trace_link(inp.get("positive"), set())
            neg = trace_link(inp.get("negative"), set())
            if pos and not positive_texts:
                positive_texts = pos
            if neg and not negative_texts:
                negative_texts = neg
            if positive_texts and negative_texts:
                break

    if not positive_texts and not negative_texts:
        for node in nodes.values():
            if not isinstance(node, dict):
                continue
            ct = str(node.get("class_type", ""))
            if "CLIPTextEncode" not in ct and "TextEncode" not in ct:
                continue
            t = _node_text(node)
            if not t:
                continue
            title = _node_title(node).lower()
            if "negative" in title:
                negative_texts.append(t)
            elif "positive" in title:
                positive_texts.append(t)
            else:
                positive_texts.append(t)

    return {
        "positive": "\n".join(dict.fromkeys(positive_texts)),
        "negative": "\n".join(dict.fromkeys(negative_texts)),
        "all": "\n".join(dict.fromkeys(positive_texts + negative_texts)),
    }


def _parse_comfy_ui(data: Dict[str, Any]) -> Dict[str, str]:
    nodes = data.get("nodes", [])
    links = data.get("links", [])
    node_by_id: Dict[str, Any] = {}
    for node in nodes:
        if isinstance(node, dict) and node.get("id") is not None:
            node_by_id[str(node.get("id"))] = node
    link_by_id: Dict[str, Tuple[str, str, str, str]] = {}
    for link in links:
        if isinstance(link, list) and len(link) >= 5:
            link_id, from_node, from_slot, to_node, to_slot = link[:5]
            link_by_id[str(link_id)] = (str(from_node), str(from_slot), str(to_node), str(to_slot))

    def trace_link(link_id: Any, visited: set) -> List[str]:
        lid = str(link_id)
        if lid not in link_by_id:
            return []
        from_node, _from_slot, _to_node, _to_slot = link_by_id[lid]
        if from_node in visited:
            return []
        visited.add(from_node)
        node = node_by_id.get(from_node)
        if not isinstance(node, dict):
            return []
        t = _node_text(node)
        if t:
            return [t]
        texts: List[str] = []
        inputs = node.get("inputs", [])
        if isinstance(inputs, list):
            for inp in inputs:
                if isinstance(inp, dict) and inp.get("link") is not None:
                    name = str(inp.get("name", "")).lower()
                    if name in ("conditioning", "conditioning_1", "conditioning_2", "positive", "negative") or name.startswith("conditioning"):
                        texts.extend(trace_link(inp.get("link"), visited))
        return texts

    positive_texts: List[str] = []
    negative_texts: List[str] = []
    samplers: List[Dict[str, Any]] = []
    for node in nodes:
        if isinstance(node, dict) and _is_sampler_node(node, node.get("type", "")):
            samplers.append(node)

    for sampler in samplers:
        inputs = sampler.get("inputs", [])
        if not isinstance(inputs, list):
            continue
        pos_link = None
        neg_link = None
        for inp in inputs:
            if isinstance(inp, dict):
                name = str(inp.get("name", "")).lower()
                if name == "positive":
                    pos_link = inp.get("link")
                elif name == "negative":
                    neg_link = inp.get("link")
        pos = trace_link(pos_link, set())
        neg = trace_link(neg_link, set())
        if pos and not positive_texts:
            positive_texts = pos
        if neg and not negative_texts:
            negative_texts = neg
        if positive_texts and negative_texts:
            break

    if not positive_texts and not negative_texts:
        for node in nodes:
            if not isinstance(node, dict):
                continue
            nt = str(node.get("type", ""))
            if "CLIPTextEncode" not in nt and "TextEncode" not in nt:
                continue
            t = _node_text(node)
            if not t:
                continue
            title = _node_title(node).lower()
            if "negative" in title:
                negative_texts.append(t)
            elif "positive" in title:
                positive_texts.append(t)
            else:
                positive_texts.append(t)

    return {
        "positive": "\n".join(dict.fromkeys(positive_texts)),
        "negative": "\n".join(dict.fromkeys(negative_texts)),
        "all": "\n".join(dict.fromkeys(positive_texts + negative_texts)),
    }


def parse_comfy_json(raw: Any) -> Dict[str, str]:
    """Parse ComfyUI metadata (API graph or UI workflow) and return positive/negative prompts."""
    if isinstance(raw, dict):
        data = raw
    else:
        raw_str = _strip_prefix(raw)
        if not raw_str:
            return dict(_EMPTY_META)
        try:
            data = json.loads(raw_str)
        except Exception:
            return dict(_EMPTY_META)
    if not isinstance(data, dict):
        return dict(_EMPTY_META)
    if isinstance(data.get("nodes"), list):
        return _parse_comfy_ui(data)
    parsed = _parse_comfy_api(data)
    if parsed.get("positive") or parsed.get("negative"):
        return parsed
    pos = data.get("prompt") or data.get("positive_prompt") or data.get("Prompt")
    neg = data.get("negative_prompt") or data.get("negative") or data.get("Negative prompt")
    if isinstance(pos, str) and pos.strip():
        pos = pos.strip()
        neg_text = neg.strip() if isinstance(neg, str) else ""
        return {"positive": pos, "negative": neg_text, "all": pos}
    return parsed


_A1111_PARAM_PREFIXES = (
    "Steps:", "Sampler:", "CFG scale:", "Seed:", "Size:", "Model hash:", "Model:",
    "Denoising strength:", "Clip skip:", "ENSD:", "Hires", "VAE", "Version:",
    "Hashes:", "Schedule type:", "Schedule:", "Padding", "Negative prompt:",
)


def _clean_a1111_text(text: str) -> str:
    lines: List[str] = []
    for line in text.splitlines():
        stripped = line.strip()
        if stripped.startswith(_A1111_PARAM_PREFIXES):
            break
        lines.append(line)
    return "\n".join(lines).strip()


def extract_a1111_prompt(raw: Any) -> Dict[str, str]:
    text = _decode_bytes(raw).strip()
    if not text:
        return dict(_EMPTY_META)
    neg_marker = "Negative prompt:"
    if neg_marker in text:
        pos_part, neg_part = text.split(neg_marker, 1)
    else:
        pos_part, neg_part = text, ""
    pos = _clean_a1111_text(pos_part)
    neg = _clean_a1111_text(neg_part) if neg_part else ""
    if pos.startswith("Prompt:"):
        pos = pos[len("Prompt:"):].lstrip()
    if pos.strip().lower() in ("unknown", ""):
        pos = ""
    if neg.strip().lower() in ("unknown", ""):
        neg = ""
    return {"positive": pos, "negative": neg, "all": pos}


def _extract_metadata_from_open_image(img: Image.Image) -> Dict[str, str]:
    info = getattr(img, "info", {}) or {}
    text = getattr(img, "text", {}) or {}
    sources: List[Dict[Any, Any]] = [info, text]
    exif = img.getexif()
    exif_dict: Dict[Any, Any] = {}
    if exif:
        for tag_id, value in exif.items():
            exif_dict[tag_id] = value
        try:
            ifd = exif.get_ifd(0x8769)
            for tag_id, value in ifd.items():
                exif_dict[tag_id] = value
        except Exception:
            pass
        sources.append(exif_dict)

    # ComfyUI WebP/JPEG EXIF layout:
    # 0x0110 (272) -> prompt JSON, 0x010f (271) -> workflow JSON,
    # 0x9286 -> optional combined JSON or A1111 text.
    if exif_dict:
        for tag in (0x0110, 0x010f, 0x9286):
            if tag not in exif_dict:
                continue
            raw = exif_dict[tag]
            decoded = _decode_bytes(raw)
            if not decoded.strip():
                continue
            stripped = _strip_prefix(decoded)
            if stripped.startswith("{"):
                parsed = parse_comfy_json(decoded)
                if parsed.get("positive") or parsed.get("negative"):
                    return parsed
                if tag == 0x010f:
                    continue
            parsed = extract_a1111_prompt(decoded)
            if parsed.get("positive") or parsed.get("negative"):
                return parsed

    for src in sources:
        for key in ("prompt", "workflow", "parameters", "sd-metadata"):
            if key not in src:
                continue
            raw = src[key]
            decoded = _decode_bytes(raw)
            if not decoded.strip():
                continue
            stripped = _strip_prefix(decoded)
            if stripped.startswith("{") or stripped.startswith("["):
                parsed = parse_comfy_json(decoded)
                if parsed.get("positive") or parsed.get("negative"):
                    return parsed
                if key == "workflow":
                    continue
                parsed = extract_a1111_prompt(decoded)
                if parsed.get("positive") or parsed.get("negative"):
                    return parsed
            else:
                parsed = extract_a1111_prompt(decoded)
                if parsed.get("positive") or parsed.get("negative"):
                    return parsed

    return dict(_EMPTY_META)


def extract_metadata_from_image(img_path: Union[str, Path]) -> Dict[str, str]:
    """Extract positive/negative prompts from ComfyUI, A1111, or EXIF metadata."""
    try:
        with Image.open(img_path) as img:
            return _extract_metadata_from_open_image(img)
    except Exception:
        return dict(_EMPTY_META)


def extract_prompt_from_image(img_path: Union[str, Path], mode: str = "positive") -> str:
    """Return the prompt from an image. mode: positive (default), negative, full, all."""
    meta = extract_metadata_from_image(img_path)
    if mode == "negative":
        return meta.get("negative", "")
    if mode == "full":
        pos = meta.get("positive", "")
        neg = meta.get("negative", "")
        if pos and neg:
            return pos + "\n" + neg
        return pos or neg
    if mode == "all":
        return meta.get("all", "")
    return meta.get("positive", "")


def extract_prompts_parallel(
    files: List[Path],
    max_workers: int = 16,
    mode: str = "positive",
    fallback: str = GENERIC_PROMPT,
) -> Tuple[List[Path], List[str]]:
    """Extract prompts in parallel, preserving input order. Empty prompts get fallback."""
    prompts: List[str] = []
    with ThreadPoolExecutor(max_workers=max_workers) as executor:
        for prompt in tqdm(executor.map(lambda f: extract_prompt_from_image(f, mode), files), total=len(files), desc="Extracting"):
            prompts.append(prompt if prompt.strip() else fallback)
    return files, prompts


def inspect_image(img_path: Union[str, Path], mode: str = "positive") -> Tuple[bool, str]:
    """Verify image integrity and extract metadata.

    Returns (valid, prompt). Invalid/corrupt images get (False, fallback prompt).
    verify() must be called directly after open(), so we open twice.
    """
    valid = False
    try:
        with Image.open(img_path) as img:
            img.verify()
        valid = True
    except Exception:
        valid = False

    meta = extract_metadata_from_image(img_path)
    prompt = _select_prompt(meta, mode)
    if not prompt.strip():
        prompt = GENERIC_PROMPT
    return valid, prompt


def _select_prompt(meta: Dict[str, str], mode: str) -> str:
    if mode == "negative":
        return meta.get("negative", "")
    if mode == "full":
        pos = meta.get("positive", "")
        neg = meta.get("negative", "")
        if pos and neg:
            return pos + "\n" + neg
        return pos or neg
    if mode == "all":
        return meta.get("all", "")
    return meta.get("positive", "")


def inspect_images_parallel(files: List[Path], max_workers: int = 8, mode: str = "positive") -> List[Tuple[bool, str]]:
    """Inspect images in parallel, returning (valid, prompt) aligned with files."""
    if not files:
        return []
    with ThreadPoolExecutor(max_workers=max(1, max_workers)) as executor:
        return list(tqdm(executor.map(lambda f: inspect_image(f, mode), files), total=len(files), desc="Inspecting"))
