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
)
