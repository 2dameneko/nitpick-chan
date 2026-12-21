"""
Facade for common utilities: metadata extraction, file discovery, tier parsing, clustering.
"""

from .constants import GENERIC_PROMPT, IMAGE_EXTS
from .metadata import (
    _decode_bytes,
    _strip_prefix,
    _node_text,
    _node_title,
    _is_sampler_node,
    parse_comfy_json,
    extract_a1111_prompt,
    extract_metadata_from_image,
    extract_prompt_from_image,
    extract_prompts_parallel,
    inspect_image,
    inspect_images_parallel,
)
from .files import is_image_file, gather_files, parse_tier
from .clustering import (
    kmeans_breaks,
    gmm_breaks,
    percentile_breaks,
    equal_width_breaks,
    jenks_breaks,
    compute_boundaries,
    assign_tier,
    assign_tiers,
    clustering_effective_method,
)


def resolve_prompts(
    files,
    *,
    mode: str = "fixed",
    fixed_prompt: str = "masterpiece, best quality, highly detailed",
    workers: int = 8,
    skip: bool = False,
):
    """Resolve prompts for a file list with one shared contract for scorer/eval.

    fixed: one shared prompt for every image (production ranking regime).
    skip: generic prompt for every image.
    positive/negative/full/all: extract each image's embedded workflow prompt.
    """
    files = list(files)
    if mode == "fixed":
        prompt = (fixed_prompt or "").strip() or GENERIC_PROMPT
        return [prompt] * len(files)
    if skip:
        return [GENERIC_PROMPT] * len(files)
    _, prompts = extract_prompts_parallel(files, max_workers=workers, mode=mode)
    return [p if p and p.strip() else GENERIC_PROMPT for p in prompts]
