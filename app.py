import runtime_config  # Must be first to set thread limits before numpy/torch
import logging
import os
import re
import sys
from datetime import datetime
from pathlib import Path
from typing import Any, List, Optional, Tuple

import numpy as np
from PIL import Image, ImageDraw, ImageFont
import torch

logging.basicConfig(level=logging.INFO)
logger = logging.getLogger(__name__)

MODEL_ID = "facebook/sam3"
LOCAL_MODEL_DIR = Path("model")
DATA_DIR = Path("Data")
OUTPUT_DIR = Path("outputs")
IMAGE_EXTENSIONS = {".jpg", ".jpeg", ".png", ".bmp", ".webp"}

DEFAULT_THRESHOLD = 0.3
DEFAULT_MASK_THRESHOLD = 0.85

INSTANCE_COLORS = [
    (255, 0, 0),
    (0, 200, 0),
    (0, 100, 255),
    (255, 200, 0),
    (255, 0, 200),
    (0, 220, 220),
    (180, 100, 255),
    (255, 128, 0),
]


def list_images(data_dir: Path) -> List[Path]:
    if not data_dir.exists() or not data_dir.is_dir():
        raise FileNotFoundError(f"Data folder not found: {data_dir.resolve()}")
    images = sorted([p for p in data_dir.iterdir() if p.suffix.lower() in IMAGE_EXTENSIONS])
    if not images:
        raise FileNotFoundError(f"No images found in {data_dir.resolve()}")
    return images


def choose_image(images: List[Path]) -> Path:
    print("\nAvailable images:")
    for i, image_path in enumerate(images, start=1):
        print(f"  {i}. {image_path.name}")

    print("\nWhich image do you want to apply it on?")
    user_input = input("> ").strip()
    if not user_input:
        raise ValueError("No image input provided.")

    if user_input.isdigit():
        index = int(user_input) - 1
        if 0 <= index < len(images):
            return images[index]
        raise ValueError("Image number is out of range.")

    image_name = Path(user_input).name
    for image_path in images:
        if image_path.name == image_name:
            return image_path

    raise ValueError("Image not found in Data folder.")


def load_local_sam3(
    model_dir: Path = LOCAL_MODEL_DIR,
    device: str = "auto",
) -> Tuple[Any, Any, str]:
    if not model_dir.exists() or not any(model_dir.iterdir()):
        raise RuntimeError(
            f"Local model not found at '{model_dir.resolve()}'.\n"
            "Run download_model.py first to download and save SAM3 locally."
        )

    try:
        from transformers import Sam3Model, Sam3Processor
        processor = Sam3Processor.from_pretrained(model_dir, local_files_only=True)
        model = Sam3Model.from_pretrained(model_dir, local_files_only=True)
    except Exception as err:
        raise RuntimeError(
            f"Failed to load SAM3 from '{model_dir.resolve()}'. "
            "Re-run download_model.py or install dependencies from requirements.txt."
        ) from err

    if device == "auto":
        device_str = "cuda" if torch.cuda.is_available() else "cpu"
    else:
        device_str = device

    model.to(device_str)
    model.eval()
    logger.info("SAM3 loaded from %s on %s", model_dir, device_str)
    return processor, model, device_str


def _build_inputs(
    processor: Any,
    image: Image.Image,
    prompt: str,
    device_str: str,
) -> dict:
    """Try known processor signatures and return tokenised inputs on *device_str*."""
    candidates = (
        {"images": image, "text": prompt, "return_tensors": "pt"},
        {"images": image, "input_text": [prompt], "return_tensors": "pt"},
        {"images": image, "input_prompts": [prompt], "return_tensors": "pt"},
    )
    errors: List[str] = []
    for kwargs in candidates:
        try:
            inputs = processor(**kwargs)
            return {k: v.to(device_str) if hasattr(v, "to") else v for k, v in inputs.items()}
        except Exception as err:
            errors.append(str(err))

    raise RuntimeError(
        "Could not build SAM3 processor inputs.\n" + "\n".join(f"- {e}" for e in errors[-2:])
    )


def _log_model_outputs(outputs: Any) -> None:
    """Log keys, shapes, and dtypes of model output for debugging."""
    if os.getenv("SAM3_DEBUG_LOGS", "").lower() not in {"1", "true", "yes"}:
        return
    if hasattr(outputs, "items"):
        items = outputs.items()
    elif hasattr(outputs, "__dict__"):
        items = vars(outputs).items()
    else:
        logger.debug("Model output type: %s (cannot inspect keys)", type(outputs).__name__)
        return

    logger.info("--- Model output keys ---")
    for key, value in items:
        if isinstance(value, torch.Tensor):
            logger.info("  %s: Tensor shape=%s dtype=%s", key, tuple(value.shape), value.dtype)
        elif isinstance(value, (list, tuple)):
            inner = [f"Tensor{tuple(v.shape)}" if isinstance(v, torch.Tensor) else type(v).__name__
                     for v in value[:3]]
            logger.info("  %s: %s[%d] → %s", key, type(value).__name__, len(value), inner)
        elif value is not None:
            logger.info("  %s: %s", key, type(value).__name__)

    post_methods = [attr for attr in dir(type(outputs))
                    if attr.startswith("post") or "process" in attr.lower()]
    if post_methods:
        logger.info("  Output object has methods: %s", post_methods)
    logger.info("--- End model output ---")


def _postprocess_via_processor(
    processor: Any,
    outputs: Any,
    image: Image.Image,
    inputs: dict,
    threshold: float,
    mask_threshold: float,
) -> Optional[dict]:
    """Use the processor's built-in post-processing if available."""
    fn = getattr(processor, "post_process_instance_segmentation", None)
    if fn is None:
        logger.warning("post_process_instance_segmentation not found on processor")
        return None

    # Move tensors to CPU in-place on the original ModelOutput object
    # (the processor expects a ModelOutput, not a plain dict).
    for key in list(outputs.keys()) if hasattr(outputs, "keys") else list(vars(outputs).keys()):
        value = outputs[key] if hasattr(outputs, "__getitem__") else getattr(outputs, key)
        if isinstance(value, torch.Tensor):
            cpu_val = value.to("cpu")
            try:
                outputs[key] = cpu_val
            except Exception:
                setattr(outputs, key, cpu_val)
        elif isinstance(value, (list, tuple)):
            cpu_val = [v.to("cpu") if isinstance(v, torch.Tensor) else v for v in value]
            try:
                outputs[key] = cpu_val
            except Exception:
                setattr(outputs, key, cpu_val)

    target_sizes = inputs.get("original_sizes")
    if target_sizes is None:
        target_sizes = [[image.height, image.width]]
    elif hasattr(target_sizes, "tolist"):
        target_sizes = target_sizes.tolist()

    try:
        results_list = fn(
            outputs,
            threshold=threshold,
            mask_threshold=mask_threshold,
            target_sizes=target_sizes,
        )
    except Exception as err:
        logger.warning("post_process_instance_segmentation FAILED: %s: %s", type(err).__name__, err)
        return None

    if not results_list:
        logger.warning("post_process_instance_segmentation returned empty list")
        return None

    results = results_list[0]

    masks = results.get("masks")
    scores = results.get("scores")
    boxes = results.get("boxes")

    if masks is None or len(masks) == 0:
        logger.warning("post_process_instance_segmentation returned 0 masks — falling back")
        return None

    # Infer score source from model outputs for consistent reporting
    score_source = None
    if getattr(outputs, "iou_scores", None) is not None:
        score_source = "iou_scores"
    elif getattr(outputs, "pred_logits", None) is not None:
        score_source = "pred_logits"

    return {
        "masks": masks,
        "scores": scores,
        "boxes": boxes,
        "score_source": score_source,
    }


def _postprocess_manual(
    outputs: Any,
    mask_threshold: float,
    score_threshold: float = DEFAULT_THRESHOLD,
    max_instances: int = 20,
) -> dict:
    """Fallback: extract masks directly from model output tensors.

    Note: This function does not resize masks to the original image size.
    If needed, resize should be done by the caller using the target_sizes from processor inputs."""
    pred_masks = getattr(outputs, "pred_masks", None)
    if pred_masks is None:
        pred_masks = getattr(outputs, "masks", None)
    if pred_masks is None:
        raise RuntimeError("SAM3 output does not contain mask tensors.")

    if pred_masks.ndim == 4:
        pred_masks = pred_masks[0]

    # Try iou_scores first, then fall back to pred_logits (sigmoided)
    iou_scores = getattr(outputs, "iou_scores", None)
    if iou_scores is not None and iou_scores.ndim == 2:
        iou_scores = iou_scores[0]
    
    pred_logits = getattr(outputs, "pred_logits", None)
    if pred_logits is not None and pred_logits.ndim == 2:
        pred_logits = pred_logits[0]

    # Decide which scores to use
    scores_tensor = None
    if iou_scores is not None and iou_scores.numel() >= pred_masks.shape[0]:
        scores_tensor = iou_scores
        score_source = "iou_scores"
    elif pred_logits is not None and pred_logits.numel() >= pred_masks.shape[0]:
        scores_tensor = torch.sigmoid(pred_logits)
        score_source = "pred_logits"
    
    has_scores = scores_tensor is not None

    if has_scores:
        # Debug log score stats
        min_s, max_s, mean_s = scores_tensor.min(), scores_tensor.max(), scores_tensor.mean()
        logger.info(
            "Manual fallback using %s: min=%.4f, max=%.4f, mean=%.4f (threshold=%.2f)",
            score_source, min_s, max_s, mean_s, score_threshold
        )

    candidates: List[Tuple[torch.Tensor, float, torch.Tensor, float]] = []
    num_masks = pred_masks.shape[0]
    
    for idx in range(num_masks):
        mask = pred_masks[idx]
        if mask.dtype.is_floating_point:
            mask = torch.sigmoid(mask)
        binary = (mask > mask_threshold).to(torch.uint8).cpu()

        if not binary.any():
            continue

        score = float(scores_tensor[idx]) if has_scores else -1.0

        # Filter by score if available
        if has_scores and score < score_threshold:
            continue

        ys, xs = torch.where(binary)
        box = torch.tensor([xs.min(), ys.min(), xs.max(), ys.max()], dtype=torch.float32)
        area = float(binary.sum())
        candidates.append((binary, score, box, area))

    if not candidates:
        logger.warning(
            "No masks survived thresholding (mask_threshold=%.2f, score_threshold=%.2f). "
            "Model might be predicting low confidence scores.",
            mask_threshold, score_threshold
        )
        # Return empty dict structure instead of crashing
        return {"masks": [], "scores": [], "boxes": []}

    if has_scores:
        candidates.sort(key=lambda c: c[1], reverse=True)
    else:
        candidates.sort(key=lambda c: c[3], reverse=True)

    candidates = candidates[:max_instances]

    masks_out = [c[0] for c in candidates]
    scores_out = [c[1] if c[1] >= 0 else 0.0 for c in candidates]
    boxes_out = [c[2] for c in candidates]

    if not has_scores:
        logger.warning(
            "No scores available (iou_scores/pred_logits missing); kept top %d masks by area.",
            len(masks_out),
        )

    return {"masks": masks_out, "scores": scores_out, "boxes": boxes_out, "score_source": score_source if has_scores else None}


def run_sam3_local(
    prompt: str,
    image_path: Path,
    processor: Any,
    model: Any,
    device_str: str,
    threshold: float = DEFAULT_THRESHOLD,
    mask_threshold: float = DEFAULT_MASK_THRESHOLD,
    image: Optional[Image.Image] = None,
) -> dict:
    """Run SAM3 segmentation and return post-processed results dict.

    Args:
        prompt: Text prompt for SAM3
        image_path: Path to input image (used if image not provided)
        processor: SAM3 processor
        model: SAM3 model
        device_str: Device to run on
        threshold: Detection threshold
        mask_threshold: Mask threshold
        image: Optional pre-loaded PIL Image (avoids double-loading)

    Returns dict with keys: masks (list[Tensor]), scores (list), boxes (list).
    """
    if image is None:
        image = Image.open(image_path).convert("RGB")
    inputs = _build_inputs(processor, image, prompt, device_str)

    with torch.no_grad():
        outputs = model(**inputs)

    _log_model_outputs(outputs)

    results = _postprocess_via_processor(
        processor, outputs, image, inputs, threshold, mask_threshold,
    )
    if results is not None:
        postprocess_path = "processor"
        logger.info("Used processor.post_process_instance_segmentation (threshold=%.2f, mask_threshold=%.2f)",
                     threshold, mask_threshold)
    else:
        postprocess_path = "manual"
        logger.info("Processor post-processing unavailable or empty; using manual fallback (mask_threshold=%.2f)",
                     mask_threshold)
        results = _postprocess_manual(
            outputs,
            mask_threshold,
            score_threshold=threshold,
        )

    masks = results.get("masks", [])
    scores = results.get("scores", [])
    boxes = results.get("boxes", [])
    score_source = results.get("score_source")
    results["scores"] = scores
    results["boxes"] = boxes
    results["postprocess_path"] = postprocess_path

    has_scores = scores is not None and len(scores) > 0

    mask_areas = []
    for mask in masks:
        mask_np = mask.cpu().numpy() if hasattr(mask, "cpu") else np.array(mask)
        if mask_np.dtype != bool:
            mask_np = mask_np > 0.5
        mask_areas.append(float(mask_np.sum()))

    area_mean = float(np.mean(mask_areas)) if mask_areas else 0.0
    area_max = float(np.max(mask_areas)) if mask_areas else 0.0
    score_mean = None
    score_max = None
    if has_scores:
        scores_np = scores.detach().cpu().numpy() if hasattr(scores, "detach") else np.array(scores)
        score_mean = float(np.mean(scores_np))
        score_max = float(np.max(scores_np))

    # Log with explicit score source information
    if score_source:
        logger.info(
            "Segmentation summary | prompt='%s' | mode=%s | masks=%d | score_source=%s | score_mean=%.3f | score_max=%.3f | area_mean=%.0f px | area_max=%.0f px",
            prompt,
            postprocess_path,
            len(masks),
            score_source,
            score_mean,
            score_max,
            area_mean,
            area_max,
        )
    else:
        logger.info(
            "Segmentation summary | prompt='%s' | mode=%s | masks=%d | scores_unavailable | area_mean=%.0f px | area_max=%.0f px",
            prompt,
            postprocess_path,
            len(masks),
            area_mean,
            area_max,
        )

    return results


def overlay_masks_on_image(
    image_path: Path,
    results: dict,
    alpha: float = 0.5,
    image: Optional[Image.Image] = None,
) -> Image.Image:
    """Overlay all instance masks on the original image with distinct colors.

    Args:
        image_path: Path to input image (used if image not provided)
        results: Segmentation results dict with masks
        alpha: Blend factor for mask overlay
        image: Optional pre-loaded PIL Image (avoids double-loading)
    """
    if image is None:
        image = Image.open(image_path).convert("RGB")
    base_np = np.array(image, dtype=np.float32)

    masks = results["masks"]
    for i, mask in enumerate(masks):
        mask_np = mask.cpu().numpy() if hasattr(mask, "cpu") else np.array(mask)
        if mask_np.dtype != bool:
            mask_np = mask_np > 0.5

        if mask_np.shape[:2] != base_np.shape[:2]:
            mask_pil = Image.fromarray(mask_np.astype(np.uint8) * 255, mode="L")
            mask_pil = mask_pil.resize(image.size, Image.Resampling.BILINEAR)
            mask_np = np.array(mask_pil) > 127

        color = np.array(INSTANCE_COLORS[i % len(INSTANCE_COLORS)], dtype=np.float32)
        base_np[mask_np] = (1 - alpha) * base_np[mask_np] + alpha * color

    return Image.fromarray(base_np.astype(np.uint8), mode="RGB")


def _safe_prompt_for_filename(prompt: str, max_len: int = 80) -> str:
    cleaned = re.sub(r"\s+", "_", prompt.strip())
    cleaned = re.sub(r"[^A-Za-z0-9._-]", "_", cleaned)
    cleaned = cleaned.strip("._-")
    if not cleaned:
        cleaned = "prompt"
    return cleaned[:max_len]


def add_prompt_text(
    image: Image.Image,
    prompt: str,
    threshold: Optional[float] = None,
    mask_threshold: Optional[float] = None,
) -> Image.Image:
    out = image.copy()
    draw = ImageDraw.Draw(out)
    font_size = max(20, out.height // 30)
    try:
        font = ImageFont.truetype("arial.ttf", font_size)
    except Exception:
        font = ImageFont.load_default()

    label = f"prompt: {prompt}"
    if threshold is not None:
        label += f"  |  threshold: {threshold:.2f}"
    if mask_threshold is not None:
        label += f"  |  mask_threshold: {mask_threshold:.2f}"

    text_bbox = draw.textbbox((0, 0), label, font=font)
    text_width = text_bbox[2] - text_bbox[0]
    text_height = text_bbox[3] - text_bbox[1]
    padding = max(8, font_size // 3)
    x = 12
    y = max(12, out.height - text_height - (2 * padding) - 12)
    draw.rectangle(
        [x - padding, y - padding, x + text_width + padding, y + text_height + padding],
        fill=(0, 0, 0),
    )
    draw.text((x, y), label, fill=(255, 255, 255), font=font, stroke_fill=(0, 0, 0), stroke_width=1)
    return out


def save_output(
    image_path: Path,
    overlay_image: Image.Image,
    prompt: str,
    output_dir: Path = OUTPUT_DIR,
    threshold: Optional[float] = None,
    mask_threshold: Optional[float] = None,
) -> Path:
    output_dir.mkdir(parents=True, exist_ok=True)
    stem = image_path.stem
    prompt_part = _safe_prompt_for_filename(prompt)

    if threshold is not None and mask_threshold is not None:
        filename = f"threshold_{threshold:.2f}_mask_{mask_threshold:.2f}.png"
    elif mask_threshold is not None:
        filename = f"mask_threshold_{mask_threshold:.2f}.png"
    else:
        filename = f"{stem}_{prompt_part}.png"

    output_path = _ensure_unique_path(output_dir / filename)
    overlay_with_text = add_prompt_text(
        overlay_image,
        prompt,
        threshold=threshold,
        mask_threshold=mask_threshold,
    )
    overlay_with_text.save(output_path)
    return output_path


def _ensure_unique_path(path: Path) -> Path:
    """Return a non-colliding path by appending _001, _002, ... if needed."""
    if not path.exists():
        return path
    stem = path.stem
    suffix = path.suffix
    parent = path.parent
    idx = 1
    while True:
        candidate = parent / f"{stem}_{idx:03d}{suffix}"
        if not candidate.exists():
            return candidate
        idx += 1


def _create_run_dir(base_dir: Path = OUTPUT_DIR) -> Path:
    """Create a new outputs/run_### directory for this app execution."""
    base_dir.mkdir(parents=True, exist_ok=True)
    existing_ids: List[int] = []
    for p in base_dir.iterdir():
        if not p.is_dir():
            continue
        match = re.fullmatch(r"run_(\d+)", p.name)
        if match:
            existing_ids.append(int(match.group(1)))
    next_id = max(existing_ids, default=0) + 1
    run_dir = base_dir / f"run_{next_id:03d}"
    run_dir.mkdir(parents=True, exist_ok=True)
    return run_dir


def _write_run_summary_header(run_dir: Path, device_str: str) -> Path:
    """Write static run metadata and pipeline characteristics."""
    summary_path = run_dir / "run_summary.txt"
    lines = [
        "SAM3 Run Summary",
        f"created_at: {datetime.now().isoformat(timespec='seconds')}",
        f"run_folder: {run_dir.name}",
        f"model_id: {MODEL_ID}",
        f"model_dir: {LOCAL_MODEL_DIR.resolve()}",
        f"device: {device_str}",
        "",
        "Pipeline characteristics:",
        "- Input path: image + text prompt through processor candidates.",
        "- Inference: local Sam3Model forward pass.",
        "- Preferred post-processing: processor.post_process_instance_segmentation.",
        "- Fallback post-processing: manual thresholding on pred_masks.",
        "- Manual fallback filtering: top 20 masks by score/area when scores missing.",
        "- Overlay: instance masks blended with fixed color palette (alpha=0.5).",
        "",
        "Run events:",
    ]
    summary_path.write_text("\n".join(lines) + "\n", encoding="utf-8")
    return summary_path


def _sanitize_for_log(text: str, max_len: int = 200) -> str:
    """Sanitize text for log files: normalize whitespace, escape newlines/tabs."""
    sanitized = text.replace("\n", "\\n").replace("\r", "\\r").replace("\t", "\\t")
    return sanitized[:max_len]


def _append_run_event(
    summary_path: Path,
    *,
    prompt: str,
    image_name: str,
    mode: str,
    output_path: Path,
    threshold: Optional[float] = None,
    mask_threshold: Optional[float] = None,
    notes: Optional[str] = None,
) -> None:
    # Sanitize prompt and notes for single-line log format
    safe_prompt = _sanitize_for_log(prompt)
    safe_notes = _sanitize_for_log(notes) if notes else None

    event_lines = [
        f"- time: {datetime.now().isoformat(timespec='seconds')}",
        f"  mode: {mode}",
        f"  prompt: {safe_prompt}",
        f"  image: {image_name}",
        f"  output: {output_path}",
    ]
    if threshold is not None:
        event_lines.append(f"  threshold: {threshold:.4f}")
    if mask_threshold is not None:
        event_lines.append(f"  mask_threshold: {mask_threshold:.4f}")
    if safe_notes:
        event_lines.append(f"  notes: {safe_notes}")

    with summary_path.open("a", encoding="utf-8") as f:
        f.write("\n".join(event_lines) + "\n")


def _ask_threshold_range() -> Optional[List[float]]:
    """Ask user whether to run a mask-threshold sweep. Returns list of mask thresholds or None."""
    answer = input("Run mask-threshold sweep? (yes/no)\n> ").strip().lower()
    if answer not in {"yes", "y"}:
        return None

    try:
        low = float(input("Lower mask threshold (e.g. 0.55): ").strip())
        high = float(input("Upper mask threshold (e.g. 0.95): ").strip())
        step = float(input("Step size (e.g. 0.05): ").strip())
    except ValueError:
        print("Invalid number entered, skipping mask-threshold sweep.")
        return None

    if not (0.0 < low <= 1.0 and 0.0 < high <= 1.0 and step > 0):
        print("Mask thresholds must be in (0, 1] and step must be positive.")
        return None

    if low > high:
        low, high = high, low

    thresholds: List[float] = []
    val = low
    while val <= high + 1e-9:
        thresholds.append(round(val, 4))
        val += step

    print(f"Will generate {len(thresholds)} images with mask_thresholds: {[f'{t:.2f}' for t in thresholds]}")
    return thresholds


def _build_range(low: float, high: float, step: float) -> Optional[List[float]]:
    if not (0.0 < low <= 1.0 and 0.0 < high <= 1.0 and step > 0):
        return None
    if low > high:
        low, high = high, low
    values: List[float] = []
    val = low
    while val <= high + 1e-9:
        values.append(round(val, 4))
        val += step
    return values


def _ask_grid_search() -> Optional[List[Tuple[float, float]]]:
    """Ask whether to run a threshold x mask-threshold grid search."""
    answer = input("Do you want to do a grid search? (yes/no)\n> ").strip().lower()
    if answer not in {"yes", "y"}:
        return None

    try:
        t_low = float(input("Detection threshold lower bound (e.g. 0.01): ").strip())
        t_high = float(input("Detection threshold upper bound (e.g. 0.20): ").strip())
        t_step = float(input("Detection threshold step (e.g. 0.03): ").strip())
        m_low = float(input("Mask threshold lower bound (e.g. 0.40): ").strip())
        m_high = float(input("Mask threshold upper bound (e.g. 0.70): ").strip())
        m_step = float(input("Mask threshold step (e.g. 0.05): ").strip())
    except ValueError:
        print("Invalid number entered, skipping grid search.")
        return None

    t_values = _build_range(t_low, t_high, t_step)
    m_values = _build_range(m_low, m_high, m_step)
    if not t_values or not m_values:
        print("Invalid range values. All thresholds must be in (0, 1] and steps must be positive.")
        return None

    combos = [(t, m) for t in t_values for m in m_values]
    print(
        f"Will generate {len(combos)} images "
        f"({len(t_values)} detection thresholds x {len(m_values)} mask thresholds)."
    )
    return combos


def _run_single(
    prompt: str,
    image_path: Path,
    processor: Any,
    model: Any,
    device_str: str,
    threshold: float = DEFAULT_THRESHOLD,
    mask_threshold: float = DEFAULT_MASK_THRESHOLD,
    output_dir: Path = OUTPUT_DIR,
    include_threshold_in_name: bool = False,
) -> Path:
    # Load image once to avoid repeated I/O
    image = Image.open(image_path).convert("RGB")
    results = run_sam3_local(
        prompt=prompt,
        image_path=image_path,
        processor=processor,
        model=model,
        device_str=device_str,
        threshold=threshold,
        mask_threshold=mask_threshold,
        image=image,
    )
    overlay = overlay_masks_on_image(image_path=image_path, results=results, image=image)
    return save_output(
        image_path=image_path,
        overlay_image=overlay,
        prompt=prompt,
        output_dir=output_dir,
        threshold=threshold if include_threshold_in_name else None,
        mask_threshold=mask_threshold if include_threshold_in_name else None,
    )


def main() -> None:
    # Apply runtime configuration: limit threads and check RAM
    runtime_config.apply_torch_thread_limit()
    available_gb = runtime_config.check_available_ram()
    thread_cfg = runtime_config.get_thread_config()
    logger.info(
        "Runtime: using %d/%d CPU threads (reserve_cores=%d), available RAM: %.1f GB",
        thread_cfg["using_threads"],
        thread_cfg["total_cores"],
        thread_cfg["reserve_cores"],
        available_gb,
    )

    print(f"\nLoading SAM3 from '{LOCAL_MODEL_DIR}' ...")
    try:
        processor, model, device_str = load_local_sam3()
    except Exception as err:
        print(f"Model loading failed: {err}")
        sys.exit(1)

    run_dir = _create_run_dir(OUTPUT_DIR)
    summary_path = _write_run_summary_header(run_dir, device_str)
    print(f"Outputs for this session will be saved to: {run_dir.resolve()}")

    while True:
        prompt = input("Which prompt do you want to give to SAM3?\n> ").strip()
        if not prompt:
            print("Prompt cannot be empty.")
            continue

        try:
            images = list_images(DATA_DIR)
            image_path = choose_image(images)
        except Exception as err:
            print(f"Image selection error: {err}")
            continue

        grid_combos = _ask_grid_search()
        if grid_combos is not None:
            prompt_part = _safe_prompt_for_filename(prompt)
            grid_dir = run_dir / f"{image_path.stem}_{prompt_part}_gridsearch"

            for i, (thr, mask_thr) in enumerate(grid_combos, 1):
                try:
                    print(
                        f"\n[{i}/{len(grid_combos)}] "
                        f"threshold={thr:.2f}, mask_threshold={mask_thr:.2f} ..."
                    )
                    output_path = _run_single(
                        prompt=prompt,
                        image_path=image_path,
                        processor=processor,
                        model=model,
                        device_str=device_str,
                        threshold=thr,
                        mask_threshold=mask_thr,
                        output_dir=grid_dir,
                        include_threshold_in_name=True,
                    )
                    _append_run_event(
                        summary_path,
                        prompt=prompt,
                        image_name=image_path.name,
                        mode="grid_search",
                        output_path=output_path,
                        threshold=thr,
                        mask_threshold=mask_thr,
                    )
                except Exception as err:
                    print(f"  Combo threshold={thr:.2f}, mask_threshold={mask_thr:.2f} failed: {err}")
                    _append_run_event(
                        summary_path,
                        prompt=prompt,
                        image_name=image_path.name,
                        mode="grid_search_error",
                        output_path=grid_dir,
                        threshold=thr,
                        mask_threshold=mask_thr,
                        notes=str(err),
                    )

            print(f"\nGrid search complete. {len(grid_combos)} images saved to: {grid_dir.resolve()}")
        else:
            thresholds = _ask_threshold_range()

            if thresholds is not None:
                prompt_part = _safe_prompt_for_filename(prompt)
                sweep_dir = run_dir / f"{image_path.stem}_{prompt_part}_sweep"

                for i, thresh in enumerate(thresholds, 1):
                    try:
                        print(f"\n[{i}/{len(thresholds)}] mask_threshold={thresh:.2f} ...")
                        output_path = _run_single(
                            prompt=prompt,
                            image_path=image_path,
                            processor=processor,
                            model=model,
                            device_str=device_str,
                            mask_threshold=thresh,
                            output_dir=sweep_dir,
                            include_threshold_in_name=True,
                        )
                        _append_run_event(
                            summary_path,
                            prompt=prompt,
                            image_name=image_path.name,
                            mode="mask_threshold_sweep",
                            output_path=output_path,
                            threshold=DEFAULT_THRESHOLD,
                            mask_threshold=thresh,
                        )
                    except Exception as err:
                        print(f"  Threshold {thresh:.2f} failed: {err}")
                        _append_run_event(
                            summary_path,
                            prompt=prompt,
                            image_name=image_path.name,
                            mode="mask_threshold_sweep_error",
                            output_path=sweep_dir,
                            threshold=DEFAULT_THRESHOLD,
                            mask_threshold=thresh,
                            notes=str(err),
                        )

                print(f"\nSweep complete. {len(thresholds)} images saved to: {sweep_dir.resolve()}")
            else:
                try:
                    print(f"Running local segmentation on {image_path.name} ...")
                    output_path = _run_single(
                        prompt=prompt,
                        image_path=image_path,
                        processor=processor,
                        model=model,
                        device_str=device_str,
                        output_dir=run_dir,
                    )
                    _append_run_event(
                        summary_path,
                        prompt=prompt,
                        image_name=image_path.name,
                        mode="single_run",
                        output_path=output_path,
                        threshold=DEFAULT_THRESHOLD,
                        mask_threshold=DEFAULT_MASK_THRESHOLD,
                    )
                    print(f"\nSegmentation complete.")
                    print(f"Segmented image saved to: {output_path.resolve()}")
                except Exception as err:
                    print(f"Segmentation failed: {err}")
                    continue

        while True:
            answer = input("Do you want to segment another image? (yes/no)\n> ").strip().lower()
            if answer in {"yes", "y"}:
                break
            if answer in {"no", "n"}:
                return
            print("Please answer yes or no.")


if __name__ == "__main__":
    main()
