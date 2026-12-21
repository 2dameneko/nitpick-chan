#!/usr/bin/env python3
"""
Scorer CLI and orchestration: score images, sort into tiers, write reports.
"""

import argparse
import json
import sys
import time
from pathlib import Path
from typing import Dict, List, Optional

import torch

import nitpick_chan.common as common
import nitpick_chan.core as core
import nitpick_chan.ensemble as ensemble
import nitpick_chan.reporting as reporting


def parse_args(argv: Optional[List[str]] = None) -> argparse.Namespace:
    p = argparse.ArgumentParser(description="Score images with imscore + weighted clustering")
    p.add_argument("input", type=Path, nargs="?")
    p.add_argument("-o", "--output", type=Path, default=None)
    p.add_argument("--mode", choices=["hierarchy", "txt", "both"], default="both")
    p.add_argument("--tiers", type=int, default=5)
    mg = p.add_mutually_exclusive_group()
    mg.add_argument("--models", type=str, default=None)
    mg.add_argument("--preset", type=str, default=None)
    p.add_argument("--weighting", type=str, default="benchmark", choices=["uniform", "benchmark", "custom"])
    p.add_argument("--weights", type=str, default=None)
    p.add_argument("--weights-file", type=Path, default=None)
    p.add_argument("--batch-size", type=int, default=16)
    p.add_argument("--no-recursive", action="store_true")
    p.add_argument("--clustering", choices=["jenks", "kmeans", "gmm", "percentile", "equal_width"], default="jenks")
    p.add_argument("--extract-workers", type=int, default=16)
    p.add_argument("--preprocess-workers", type=int, default=8)
    p.add_argument("--skip-prompts", action="store_true")
    p.add_argument(
        "--prompt-mode", choices=["fixed", "positive", "negative", "full", "all"], default="fixed",
        help="fixed: score every image with one shared --prompt (best for ranking curated "
             "selections across scenes); other modes extract the generation prompt from each "
             "image's embedded workflow metadata (per-image prompt, matches training regime).",
    )
    p.add_argument(
        "--prompt", type=str, default="masterpiece, best quality, highly detailed",
        help="Shared prompt used when --prompt-mode fixed.",
    )
    p.add_argument("--prompt-cache", type=Path, default=None)
    p.add_argument("--debug", action="store_true")
    p.add_argument("--custom-model-path", type=str, default=None)
    p.add_argument("--list-models", action="store_true")
    p.add_argument("--model-info", type=str, default=None)
    p.add_argument("--strict-models", action="store_true")
    p.add_argument("--config", type=Path, default=None)
    p.add_argument("--models-config", type=Path, default=None)
    p.add_argument("--include-prompts", action="store_true")
    p.add_argument("--report", choices=["csv", "json", "both"], default="csv")
    p.add_argument("--top-k", type=int, default=None)
    p.add_argument("--min-score", type=float, default=None)
    p.add_argument("--failed-dir", action="store_true", default=True)
    p.add_argument("--no-failed-dir", dest="failed_dir", action="store_false")
    p.add_argument("--copy-mode", choices=["copy", "move", "link"], default="copy")
    p.add_argument("--dry-run", action="store_true")
    p.add_argument("--seed", type=int, default=42)
    p.add_argument("--local-files-only", action="store_true")
    p.add_argument("--cache-dir", type=Path, default=None)
    p.add_argument("--score-cache", type=Path, default=None)
    p.add_argument("--resume", action="store_true")
    p.add_argument("--only-new", action="store_true", help="Score only images not already present in score cache")
    p.add_argument("--device", choices=["auto", "cuda", "cpu"], default="auto")
    p.add_argument("--dtype", choices=["float32", "bfloat16"], default="bfloat16")
    p.add_argument("--max-side", type=int, default=1024)
    p.add_argument("--tier-labels", type=str, default=None, help="Comma-separated tier folder labels")
    p.add_argument("--calibration-file", type=Path, default=None, help="Calibration JSON produced by eval_scorer.py")
    p.add_argument("--html-report", action="store_true", help="Write an HTML report with thumbnails and score stats")
    p.add_argument("--watch", action="store_true", help="Watch input directory and score new images incrementally")
    p.add_argument("--watch-interval", type=float, default=5.0, help="Watch polling interval in seconds")
    p.add_argument("--watch-max-runs", type=int, default=None, help="Stop watch loop after N scoring runs (for tests)")
    return p.parse_args(argv)


def load_config(args: argparse.Namespace) -> argparse.Namespace:
    if args.config:
        import yaml
        data = yaml.safe_load(Path(args.config).read_text(encoding="utf-8")) or {}
        for key, value in data.items():
            if hasattr(args, key) and value is not None:
                setattr(args, key, value)
    return args


def resolve_weights(args: argparse.Namespace, selected_models: List[str], registry: Dict[str, Dict]) -> Dict[str, float]:
    weights: Dict[str, float] = {}
    if args.weighting == "uniform":
        for m in selected_models:
            weights[m] = 1.0
    elif args.weighting == "benchmark":
        for m in selected_models:
            weights[m] = float(registry[m]["default_weight"]) if m in registry else 1.0
    elif args.weighting == "custom":
        if args.weights_file:
            import yaml
            data = yaml.safe_load(Path(args.weights_file).read_text(encoding="utf-8")) or {}
            for m in selected_models:
                weights[m] = float(data.get(m, registry[m]["default_weight"] if m in registry else 1.0))
        elif args.weights:
            for item in args.weights.split(","):
                if "=" in item:
                    k, v = item.split("=", 1)
                    weights[k.strip()] = float(v)
        else:
            print("[Warn] --weighting custom without --weights/--weights-file; using default weights.", file=sys.stderr)
            for m in selected_models:
                weights[m] = float(registry[m]["default_weight"]) if m in registry else 1.0
    return weights


def _extract_prompts_for(args: argparse.Namespace, files: List[Path]) -> List[str]:
    if getattr(args, "prompt_mode", "positive") == "fixed":
        fixed = (getattr(args, "prompt", "") or "").strip() or common.GENERIC_PROMPT
        return [fixed] * len(files)
    if args.skip_prompts:
        return [common.GENERIC_PROMPT] * len(files)
    prompt_cache_path = args.prompt_cache
    prompt_cache: Dict[str, str] = {}
    if prompt_cache_path and prompt_cache_path.exists():
        try:
            prompt_cache = json.loads(prompt_cache_path.read_text(encoding="utf-8"))
        except Exception:
            prompt_cache = {}
    prompts: List[str] = []
    uncached_files: List[Path] = []
    uncached_positions: List[int] = []
    for idx, f in enumerate(files):
        key = str(f.resolve())
        if key in prompt_cache and isinstance(prompt_cache[key], str) and prompt_cache[key].strip():
            prompts.append(prompt_cache[key])
        else:
            prompts.append("")
            uncached_files.append(f)
            uncached_positions.append(idx)
    if uncached_files:
        _, extracted = common.extract_prompts_parallel(uncached_files, max_workers=args.extract_workers, mode=args.prompt_mode)
        for pos, prompt in zip(uncached_positions, extracted):
            prompts[pos] = prompt
            if prompt_cache_path:
                prompt_cache[str(files[pos].resolve())] = prompt
    if prompt_cache_path:
        prompt_cache_path.parent.mkdir(parents=True, exist_ok=True)
        prompt_cache_path.write_text(json.dumps(prompt_cache, indent=2, ensure_ascii=False), encoding="utf-8")
    return [p if p.strip() else common.GENERIC_PROMPT for p in prompts]


def _score_files(
    args: argparse.Namespace,
    registry: Dict[str, Dict],
    selected_models: List[str],
    device: str,
    dtype: torch.dtype,
    score_cache: Optional[core.ScoreCache],
    files: List[Path],
    prompts: List[str],
) -> List[Dict]:
    results: List[Dict] = []
    for idx, f in enumerate(files):
        results.append({"file": str(f), "filename": f.name, "prompt": prompts[idx]})
    for model_name in selected_models:
        reg = registry[model_name]
        model = core.load_model(model_name, registry, device=device, dtype=dtype,
                                local_files_only=args.local_files_only, cache_dir=args.cache_dir)
        scores, model_failed = core.score_model(
            model_name, reg, model, files, prompts,
            batch_size=args.batch_size, max_side=args.max_side, workers=args.preprocess_workers,
            device=device, dtype=dtype, cache=score_cache,
        )
        if not model_failed:
            for idx, s in enumerate(scores):
                results[idx][model_name] = float(s)
        del model
        if device == "cuda":
            torch.cuda.empty_cache()
    if score_cache:
        score_cache.save()
    return results


def _select_models(args: argparse.Namespace, registry: Dict[str, Dict], presets: Dict[str, List[str]]) -> Optional[List[str]]:
    if args.models:
        selected_models = [m.strip() for m in args.models.split(",") if m.strip()]
    else:
        preset = args.preset or "balanced"
        if preset not in presets:
            print(f"Unknown preset: {preset}", file=sys.stderr)
            return None
        selected_models = list(presets[preset])

    unknown = [m for m in selected_models if m not in registry]
    if unknown:
        msg = f"Unknown model(s): {', '.join(unknown)}"
        if args.strict_models:
            print(msg, file=sys.stderr)
            return None
        print(f"[Warn] {msg}; skipping.", file=sys.stderr)
    selected_models = [m for m in selected_models if m in registry]
    if not selected_models:
        print("No valid models selected.", file=sys.stderr)
        return None
    return selected_models


def _only_new_filter(
    files: List[Path],
    prompts: List[str],
    selected_models: List[str],
    registry: Dict[str, Dict],
    score_cache: Optional[core.ScoreCache],
) -> tuple:
    if score_cache is None:
        return files, prompts
    new_files: List[Path] = []
    new_prompts: List[str] = []
    for idx, f in enumerate(files):
        all_cached = True
        for model_name in selected_models:
            reg = registry[model_name]
            prompt = prompts[idx] if reg.get("multimodal", False) else ""
            key = core.make_cache_key(f, model_name, reg.get("repo", ""), prompt)
            if score_cache.get(key) is None:
                all_cached = False
                break
        if not all_cached:
            new_files.append(f)
            new_prompts.append(prompts[idx])
    print(f"Only-new: {len(new_files)} new image(s), skipping {len(files) - len(new_files)} cached.")
    return new_files, new_prompts


def main(argv: Optional[List[str]] = None) -> int:
    args = parse_args(argv)
    args = load_config(args)

    registry, presets = core.load_model_config(args.models_config)
    if args.list_models:
        for name, reg in registry.items():
            print(f"{name:<20} {reg['repo']:<55} multimodal={reg['multimodal']} weight={reg['default_weight']}")
        print("\nPresets:")
        for name, models in presets.items():
            print(f"  {name}: {', '.join(models)}")
        return 0
    if args.model_info:
        if args.model_info not in registry:
            print(f"Unknown model: {args.model_info}", file=sys.stderr)
            return 1
        info = registry[args.model_info]
        printable = dict(info)
        printable["class"] = info["class"].__name__
        print(json.dumps({args.model_info: printable}, indent=2))
        return 0

    if args.input is None:
        print("Error: input path is required.", file=sys.stderr)
        return 1
    input_path = args.input.resolve()
    if not input_path.exists():
        print(f"Error: '{input_path}' not found.", file=sys.stderr)
        return 1

    if input_path.is_file():
        output_dir = args.output.resolve() if args.output else input_path.parent / f"{input_path.stem}_scored"
    else:
        output_dir = args.output.resolve() if args.output else input_path.parent / f"{input_path.name}_scored"
    output_dir.mkdir(parents=True, exist_ok=True)

    files = common.gather_files(input_path, not args.no_recursive)
    if not files:
        print("No images found.")
        return 0
    print(f"Found {len(files)} images")

    prompts = _extract_prompts_for(args, files)

    if args.debug:
        print("\n" + "=" * 60 + "\nDEBUG: First 10 extracted prompts\n" + "=" * 60)
        for i in range(min(10, len(files))):
            shown = prompts[i][:150] + ("..." if len(prompts[i]) > 150 else "")
            print(f"[{i}] {files[i].name}:\n    PROMPT: '{shown}'\n    LENGTH: {len(prompts[i])}")
        print("=" * 60)
        return 0

    selected_models = _select_models(args, registry, presets)
    if selected_models is None:
        return 1

    weights = resolve_weights(args, selected_models, registry)

    if args.custom_model_path:
        custom_path = Path(args.custom_model_path)
        if custom_path.is_dir():
            print(f"\nOverriding 'neko_pickscore' with local model path: {custom_path.resolve()}")
            registry["neko_pickscore"]["repo"] = str(custom_path.resolve())
            if "neko_pickscore" not in selected_models and args.models is None and args.preset is None:
                selected_models.append("neko_pickscore")
        else:
            print(f"[Warn] Local path '{args.custom_model_path}' not found. Using default HuggingFace repo.", file=sys.stderr)

    device = core.resolve_device(args.device)
    dtype = core.resolve_dtype(args.dtype)
    if device != "cuda" and dtype == torch.bfloat16:
        print("[Warn] bfloat16 on CPU is slow; using float32 instead.", file=sys.stderr)
        dtype = torch.float32
    print(f"Device: {device} | Models: {', '.join(selected_models)} | dtype={dtype}")

    score_cache = core.ScoreCache(args.score_cache) if args.score_cache else None
    if args.resume and args.score_cache is None:
        score_cache = core.ScoreCache(output_dir / "score_cache.json")

    if args.only_new and score_cache is not None:
        files, prompts = _only_new_filter(files, prompts, selected_models, registry, score_cache)
        if not files:
            print("No new images to score.")
            return 0

    tier_labels: Optional[List[str]] = None
    if args.tier_labels:
        tier_labels = [t.strip() for t in args.tier_labels.split(",") if t.strip()]
    calibration = ensemble.load_calibration(args.calibration_file)

    def run_once(cur_files: List[Path], cur_prompts: List[str]) -> None:
        results = _score_files(args, registry, selected_models, device, dtype, score_cache, cur_files, cur_prompts)
        if args.dry_run:
            print("\nDry run: skipping output writing.")
            print(json.dumps(results[:5], indent=2, ensure_ascii=False))
            return
        print("\nSaving results...")
        reporting.save_outputs(
            results, output_dir, args.mode, args.tiers, selected_models, weights,
            clustering_method=args.clustering, include_prompts=args.include_prompts,
            seed=args.seed, failed_dir=args.failed_dir, tier_labels=tier_labels,
            copy_mode=args.copy_mode, report_format=args.report,
            calibration=calibration, top_k=args.top_k, min_score=args.min_score,
            html_report=args.html_report,
        )
        print(f"\nDone! Results: {output_dir}")

    run_once(files, prompts)

    if args.watch and input_path.is_dir():
        seen = {str(f.resolve()) for f in files}
        print(f"\nWatching {input_path} every {args.watch_interval}s. Press Ctrl+C to stop.")
        polls = 0
        try:
            while True:
                if args.watch_max_runs is not None and polls >= args.watch_max_runs:
                    break
                time.sleep(max(0.1, args.watch_interval))
                polls += 1
                current = common.gather_files(input_path, not args.no_recursive)
                new = [f for f in current if str(f.resolve()) not in seen]
                if not new:
                    continue
                seen.update(str(f.resolve()) for f in new)
                new_prompts = _extract_prompts_for(args, new)
                print(f"\nFound {len(new)} new image(s); scoring...")
                run_once(new, new_prompts)
        except KeyboardInterrupt:
            print("\nWatch stopped.")
    return 0


# Re-export reporting/ensemble helpers for compatibility with tests and external callers.
save_outputs = reporting.save_outputs
normalize_scores = ensemble.normalize_scores
load_calibration = ensemble.load_calibration
generate_html_report = ensemble.generate_html_report
core = core

