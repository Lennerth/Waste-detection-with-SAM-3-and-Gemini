import runtime_config  # Must be first to set thread limits before numpy/torch
import logging
import os
import sys
import json
from datetime import datetime
from pathlib import Path
from typing import List, Tuple, Optional, Dict, Any

import numpy as np
import torch
from PIL import Image, ImageDraw, ImageFont
from google import genai
from google.genai import types

try:
    from app import (
        load_local_sam3,
        list_images,
        choose_image,
        run_sam3_local,
        overlay_masks_on_image,
        save_output,
        _create_run_dir,
        _write_run_summary_header,
        _append_run_event,
        _safe_prompt_for_filename,
        DATA_DIR,
        OUTPUT_DIR,
        LOCAL_MODEL_DIR,
        DEFAULT_THRESHOLD,
        DEFAULT_MASK_THRESHOLD,
    )
except ImportError:
    print("Error: Could not import from app.py. Make sure this script is in the same directory.")
    sys.exit(1)

logging.basicConfig(level=logging.INFO)
logger = logging.getLogger(__name__)

# ---------------------------------------------------------------------------
# Configuration
# ---------------------------------------------------------------------------
GEMINI_API_KEY = os.getenv("GEMINI_API_KEY")
GEMINI_MODEL = "gemini-3-flash-preview"
EXPAND_FACTOR = 1.1

CLASS_COLORS = [
    (230, 25, 75),
    (60, 180, 75),
    (0, 130, 200),
    (245, 130, 48),
    (145, 30, 180),
    (70, 240, 240),
    (240, 50, 230),
    (210, 245, 60),
    (250, 190, 212),
    (0, 128, 128),
    (220, 190, 255),
    (170, 110, 40),
    (128, 0, 0),
    (128, 128, 0),
    (0, 0, 128),
]

# ---------------------------------------------------------------------------
# Classification Task Definitions
# ---------------------------------------------------------------------------

CLASSIFICATION_TASKS: Dict[str, Dict[str, Any]] = {
    "inert": {
        "name": "Inert Classification Detection",
        "description": (
            "Classify construction and demolition waste as either inert or "
            "non-inert. Inert waste does not undergo significant physical, "
            "chemical, or biological transformations. Non-inert waste may "
            "undergo transformations or contain hazardous properties."
        ),
        "main_classes": {
            "inert": {
                "description": "Inert waste that does not transform.",
                "subclasses": [
                    "unreinforced_concrete",
                    "bricks",
                    "roof_tiles",
                    "clinkers",
                    "tiles",
                ],
            },
            "non_inert": {
                "description": "Non-inert waste that may transform or is hazardous.",
                "subclasses": [
                    "gypsum",
                    "aerated_concrete",
                    "fiberglass_cement",
                    "asbestos",
                    "tar_wood",
                    "roofing_felt",
                    "ceramics_and_porcelain",
                    "railway_ballast",
                    "fly_ash",
                    "bottom_ash",
                    "metal_slag",
                    "non_ferrous_slag",
                    "incineration_slag",
                    "screening_sand",
                    "screening_rubble",
                    "other",
                ],
            },
        },
    },
    "mixed": {
        "name": "Mixed Waste Classification",
        "description": (
            "Classify mixed construction and demolition waste into material "
            "categories. Some categories have specific subclasses; others do not."
        ),
        "main_classes": {
            "finishing_coating": {
                "description": "Finishing and coating materials.",
                "subclasses": [],
            },
            "hazardous_waste": {
                "description": "Hazardous waste requiring special handling.",
                "subclasses": [],
            },
            "packaging": {
                "description": "Packaging materials.",
                "subclasses": [],
            },
            "polyolefins": {
                "description": "Polyolefin plastic materials.",
                "subclasses": [
                    "rigid_polyolefins",
                    "rigid_polypropylene",
                    "non_rigid_polyolefins",
                ],
            },
            "polyvinyl_chloride_pvc": {
                "description": "Polyvinyl chloride (PVC) materials.",
                "subclasses": [
                    "rigid_pvc_joinery",
                    "rigid_pvc_other",
                ],
            },
            "residual_waste": {
                "description": "Residual waste not fitting other categories.",
                "subclasses": [],
            },
            "synthetic_insulation": {
                "description": "Synthetic insulation materials.",
                "subclasses": [
                    "expanded_polystyrene_eps",
                    "polyisocyanurate_pir",
                    "polyurethane_pur_sprayed",
                    "polyurethane_pur_board",
                    "phenolic_foam",
                    "extruded_polystyrene_xps",
                ],
            },
        },
    },
}

CLASSIFICATION_JSON_SCHEMA = {
    "type": "object",
    "properties": {
        "main_class": {"type": "string"},
        "subclass": {"type": "string"},
        "reasoning": {"type": "string"},
    },
    "required": ["main_class", "subclass", "reasoning"],
}


# ---------------------------------------------------------------------------
# Task Selection
# ---------------------------------------------------------------------------

def choose_task() -> Tuple[str, Dict[str, Any]]:
    """Ask the user which classification task to run."""
    print("\nAvailable classification tasks:")
    task_keys = list(CLASSIFICATION_TASKS.keys())
    for i, key in enumerate(task_keys, 1):
        task = CLASSIFICATION_TASKS[key]
        n_main = len(task["main_classes"])
        n_sub = sum(len(v["subclasses"]) for v in task["main_classes"].values())
        print(f"  {i}. {task['name']}  ({n_main} main classes, {n_sub} subclasses)")

    while True:
        choice = input("Which task? (enter number)\n> ").strip()
        if choice.isdigit():
            idx = int(choice) - 1
            if 0 <= idx < len(task_keys):
                key = task_keys[idx]
                print(f"  -> Selected: {CLASSIFICATION_TASKS[key]['name']}")
                return key, CLASSIFICATION_TASKS[key]
        print("Invalid choice, please enter a valid number.")


# ---------------------------------------------------------------------------
# Bbox / Crop helpers
# ---------------------------------------------------------------------------

def get_bbox_from_mask(mask: torch.Tensor) -> Optional[Tuple[int, int, int, int]]:
    """Extract bounding box from mask, returning (xmin, ymin, xmax, ymax) in exclusive coordinates."""
    if mask.dtype.is_floating_point:
        mask = mask > 0.5
    ys, xs = torch.where(mask)
    if len(xs) == 0 or len(ys) == 0:
        return None
    # Return exclusive coordinates (xmax, ymax are +1 from max pixel index) for PIL crop compatibility
    return int(xs.min()), int(ys.min()), int(xs.max()) + 1, int(ys.max()) + 1


def expand_bbox(
    bbox: Tuple[int, int, int, int],
    image_size: Tuple[int, int],
    factor: float = 1.1,
) -> Tuple[int, int, int, int]:
    """Expand bbox while maintaining exclusive coordinate convention.
    
    Args:
        bbox: (xmin, ymin, xmax, ymax) in exclusive coordinates
        image_size: (width, height) of image
        factor: expansion factor
    
    Returns:
        Expanded bbox in exclusive coordinates, clamped to image bounds
    """
    xmin, ymin, xmax, ymax = bbox
    width, height = image_size
    w = xmax - xmin
    h = ymax - ymin
    cx = xmin + w / 2
    cy = ymin + h / 2
    nw = w * factor
    nh = h * factor
    return (
        max(0, int(cx - nw / 2)),
        max(0, int(cy - nh / 2)),
        min(width, max(1, int(cx + nw / 2))),  # Ensure at least 1 pixel width
        min(height, max(1, int(cy + nh / 2))),  # Ensure at least 1 pixel height
    )


def crop_image(image: Image.Image, bbox: Tuple[int, int, int, int]) -> Image.Image:
    w, h = image.size
    x1 = max(0, min(int(bbox[0]), w - 1))
    y1 = max(0, min(int(bbox[1]), h - 1))
    x2 = max(1, min(int(bbox[2]), w))
    y2 = max(1, min(int(bbox[3]), h))

    # PIL fails on zero/negative-size crops; enforce at least 1x1.
    if x2 <= x1:
        x2 = min(w, x1 + 1)
        x1 = max(0, x2 - 1)
    if y2 <= y1:
        y2 = min(h, y1 + 1)
        y1 = max(0, y2 - 1)

    return image.crop((x1, y1, x2, y2))


def _get_font(size: int) -> ImageFont.FreeTypeFont | ImageFont.ImageFont:
    try:
        return ImageFont.truetype("arial.ttf", size)
    except Exception:
        try:
            return ImageFont.truetype("DejaVuSans.ttf", size)
        except Exception:
            return ImageFont.load_default()


def _build_class_color_map(task_spec: Dict[str, Any]) -> Dict[str, Tuple[int, int, int]]:
    """Assign a distinct color to each main class in the task."""
    main_classes = list(task_spec["main_classes"].keys())
    return {
        cls: CLASS_COLORS[i % len(CLASS_COLORS)]
        for i, cls in enumerate(main_classes)
    }


def draw_result_image(
    image: Image.Image,
    objects: List[Dict[str, Any]],
    class_color_map: Dict[str, Tuple[int, int, int]],
) -> Image.Image:
    """Draw colored bounding boxes, subclass labels, and a legend onto the image."""
    font_size = max(16, image.height // 40)
    font = _get_font(font_size)
    legend_font = _get_font(max(14, font_size - 2))

    # Build legend strip
    legend_items = list(class_color_map.items())
    swatch_size = max(14, font_size)
    legend_line_height = swatch_size + 8
    legend_padding = 12
    header_line_count = 1  # "Legend (main class):" header
    legend_height = legend_padding * 2 + (len(legend_items) + header_line_count) * legend_line_height

    # Measure widest legend label
    dummy_draw = ImageDraw.Draw(image)
    max_label_w = 0
    for cls_name, _ in legend_items:
        bbox = dummy_draw.textbbox((0, 0), cls_name, font=legend_font)
        max_label_w = max(max_label_w, bbox[2] - bbox[0])
    legend_width = legend_padding * 3 + swatch_size + max_label_w + legend_padding

    # Create output canvas with extra space at the bottom for the legend
    out_width = max(image.width, legend_width)
    out_height = image.height + legend_height
    out = Image.new("RGB", (out_width, out_height), (255, 255, 255))
    out.paste(image, (0, 0))
    draw = ImageDraw.Draw(out)

    # Draw bounding boxes and labels on the image area
    for obj in objects:
        main_cls = obj["classification"].get("main_class", "unknown")
        sub_cls = obj["classification"].get("subclass", "none")
        bbox = tuple(obj["bbox_expanded"])
        color = class_color_map.get(main_cls, (200, 200, 200))

        draw.rectangle(bbox, outline=color, width=3)

        label = sub_cls if sub_cls and sub_cls != "none" else main_cls
        label_text = f"{obj['id']}: {label}"
        text_bbox = draw.textbbox((0, 0), label_text, font=font)
        tw = text_bbox[2] - text_bbox[0]
        th = text_bbox[3] - text_bbox[1]
        tx = bbox[0]
        ty = max(0, bbox[1] - th - 6)
        draw.rectangle([tx, ty, tx + tw + 8, ty + th + 4], fill=color)
        draw.text((tx + 4, ty + 2), label_text, fill=(255, 255, 255), font=font)

    # Draw legend below the image
    legend_y0 = image.height
    draw.rectangle([0, legend_y0, out_width, out_height], fill=(40, 40, 40))
    draw.text(
        (legend_padding, legend_y0 + 4),
        "Legend (main class):",
        fill=(255, 255, 255),
        font=legend_font,
    )
    for i, (cls_name, color) in enumerate(legend_items):
        # Start after header row (header_line_count = 1)
        y = legend_y0 + legend_padding + header_line_count * legend_line_height + i * legend_line_height
        draw.rectangle(
            [legend_padding, y, legend_padding + swatch_size, y + swatch_size],
            fill=color,
            outline=(255, 255, 255),
        )
        draw.text(
            (legend_padding + swatch_size + 8, y),
            cls_name,
            fill=(255, 255, 255),
            font=legend_font,
        )

    return out


def draw_bboxes_debug(
    image: Image.Image,
    bboxes: List[Tuple[int, int, int, int]],
    labels: List[str],
) -> Image.Image:
    out = image.copy()
    draw = ImageDraw.Draw(out)
    for bbox, label in zip(bboxes, labels):
        draw.rectangle(bbox, outline="red", width=3)
        draw.text((bbox[0], bbox[1]), label, fill="red")
    return out


# ---------------------------------------------------------------------------
# Gemini Integration (new google-genai client)
# ---------------------------------------------------------------------------

_gemini_client: Optional[genai.Client] = None


def setup_gemini() -> bool:
    """Initialise the Gemini client. Returns True if ready."""
    global _gemini_client
    if not GEMINI_API_KEY:
        logger.warning("GEMINI_API_KEY not set. Classification will be skipped.")
        return False
    _gemini_client = genai.Client(api_key=GEMINI_API_KEY)
    return True


def _build_classification_prompt(task_spec: Dict[str, Any]) -> str:
    """Build a detailed classification prompt from a task spec."""
    lines = [
        "You are an expert waste classification assistant.",
        f"Task: {task_spec['description']}",
        "",
        "Allowed classes and their subclasses:",
    ]
    for cls_name, cls_info in task_spec["main_classes"].items():
        subs = cls_info["subclasses"]
        if subs:
            sub_list = ", ".join(subs)
            lines.append(f"  - {cls_name}: {cls_info['description']}  Subclasses: [{sub_list}]")
        else:
            lines.append(f"  - {cls_name}: {cls_info['description']}  (no subclasses)")
    lines += [
        "",
        "Instructions:",
        "- Examine the image and classify the object.",
        "- Pick exactly one main_class from the list above.",
        "- If the chosen main_class has subclasses, pick exactly one subclass. "
        "If it has no subclasses, set subclass to \"none\".",
        "- Provide a single-sentence reasoning that explains your choice.",
        "- Return valid JSON with keys: main_class, subclass, reasoning.",
    ]
    return "\n".join(lines)


def _validate_classification_output(
    task_spec: Dict[str, Any],
    main_class: str,
    subclass: str,
) -> Tuple[bool, Optional[str], str]:
    """Validate Gemini output against the selected task taxonomy."""
    main_classes = task_spec["main_classes"]
    normalized_subclass = (subclass or "none").strip() or "none"

    if main_class not in main_classes:
        return False, f"Invalid main_class: '{main_class}'", normalized_subclass

    allowed_subclasses = main_classes[main_class]["subclasses"]
    if allowed_subclasses:
        if normalized_subclass not in allowed_subclasses:
            return (
                False,
                (
                    f"Invalid subclass '{normalized_subclass}' for main_class '{main_class}'. "
                    f"Allowed: {allowed_subclasses}"
                ),
                normalized_subclass,
            )
    else:
        if normalized_subclass != "none":
            return (
                False,
                (
                    f"Main class '{main_class}' has no subclasses, "
                    f"but subclass='{normalized_subclass}' was returned."
                ),
                normalized_subclass,
            )

    return True, None, normalized_subclass


def classify_crop(
    crop_img: Image.Image,
    task_spec: Dict[str, Any],
    object_id: int,
) -> Dict[str, Any]:
    """Send a crop to Gemini and return structured classification result."""
    if _gemini_client is None:
        return {"status": "skipped", "error": "No API key configured"}

    prompt_text = _build_classification_prompt(task_spec)

    try:
        response = _gemini_client.models.generate_content(
            model=GEMINI_MODEL,
            contents=[prompt_text, crop_img],
            config=types.GenerateContentConfig(
                thinking_config=types.ThinkingConfig(thinking_level="MEDIUM"),
                response_mime_type="application/json",
                response_json_schema=CLASSIFICATION_JSON_SCHEMA,
            ),
        )

        raw_text = response.text
        clean = raw_text.replace("```json", "").replace("```", "").strip()
        data = json.loads(clean)

        main_class = str(data.get("main_class", "unknown")).strip()
        subclass = str(data.get("subclass", "none")).strip()
        reasoning = str(data.get("reasoning", "")).strip()

        is_valid, validation_error, normalized_subclass = _validate_classification_output(
            task_spec,
            main_class,
            subclass,
        )
        status = "success" if is_valid else "invalid_label"

        result = {
            "status": status,
            "main_class": main_class,
            "subclass": normalized_subclass,
            "reasoning": reasoning,
            "raw_response": raw_text,
        }
        if validation_error:
            result["error"] = validation_error
        return result

    except json.JSONDecodeError:
        logger.warning("Object %d: Gemini returned non-JSON text.", object_id)
        return {
            "status": "parsing_error",
            "main_class": "error",
            "subclass": "error",
            "reasoning": "",
            "raw_response": raw_text,
            "error": "Failed to parse JSON from Gemini response",
        }
    except Exception as exc:
        logger.error("Object %d: Gemini API error: %s", object_id, exc)
        return {
            "status": "api_error",
            "main_class": "error",
            "subclass": "error",
            "reasoning": "",
            "error": str(exc),
        }


# ---------------------------------------------------------------------------
# Main Pipeline
# ---------------------------------------------------------------------------

def run_pipeline(
    prompt: str,
    image_path: Path,
    processor: Any,
    sam_model: Any,
    device_str: str,
    task_dir: Path,
    task_key: str,
    task_spec: Dict[str, Any],
    threshold: float = DEFAULT_THRESHOLD,
    mask_threshold: float = DEFAULT_MASK_THRESHOLD,
) -> None:

    logger.info("Processing %s  [task=%s] ...", image_path.name, task_key)

    # 1. SAM3 Segmentation
    try:
        results = run_sam3_local(
            prompt=prompt,
            image_path=image_path,
            processor=processor,
            model=sam_model,
            device_str=device_str,
            threshold=threshold,
            mask_threshold=mask_threshold,
        )
    except Exception as exc:
        logger.error("Segmentation failed: %s", exc)
        return

    # 2. Standard SAM overlay (saved in task subfolder)
    overlay = overlay_masks_on_image(image_path, results)
    save_output(
        image_path=image_path,
        overlay_image=overlay,
        prompt=prompt,
        output_dir=task_dir,
        threshold=threshold,
        mask_threshold=mask_threshold,
    )

    # 3. Prepare diagnostics dirs (only create crop dir if Gemini enabled)
    diagnostics_dir = task_dir / "diagnostics"
    diagnostics_dir.mkdir(exist_ok=True)

    gemini_ready = setup_gemini()
    gemini_inputs_dir: Optional[Path] = None
    if gemini_ready:
        gemini_inputs_dir = diagnostics_dir / "gemini_inputs"
        gemini_inputs_dir.mkdir(exist_ok=True)

    # Load image once using context manager
    with Image.open(image_path) as img_src:
        original_image = img_src.convert("RGB")
    masks = results.get("masks", [])
    scores = results.get("scores", [])

    processed_objects: List[Dict[str, Any]] = []
    debug_bboxes: List[Tuple[int, int, int, int]] = []
    debug_labels: List[str] = []

    logger.info("Found %d objects. Starting classification...", len(masks))

    # 4. Per-object: bbox -> crop -> classify
    for idx, mask in enumerate(masks):
        obj_id = idx + 1

        if isinstance(mask, torch.Tensor):
            mask = mask.cpu()

        raw_bbox = get_bbox_from_mask(mask)
        if raw_bbox is None:
            logger.warning("Object %d: Empty mask, skipping.", obj_id)
            continue

        expanded_bbox = expand_bbox(raw_bbox, original_image.size, factor=EXPAND_FACTOR)
        crop = crop_image(original_image, expanded_bbox)

        # Only save crop images when Gemini is enabled (avoid unnecessary I/O)
        crop_path: Optional[Path] = None
        if gemini_inputs_dir is not None:
            crop_filename = f"obj_{obj_id:03d}_crop.png"
            crop_path = gemini_inputs_dir / crop_filename
            crop.save(crop_path)

        classification: Dict[str, Any] = {
            "status": "skipped",
            "main_class": "no_api_key",
            "subclass": "none",
            "reasoning": "",
        }
        if gemini_ready:
            print(f"  Classifying object {obj_id}/{len(masks)}...", end="\r")
            classification = classify_crop(crop, task_spec, obj_id)

        obj_data: Dict[str, Any] = {
            "id": obj_id,
            "task": task_key,
            "mask_score": float(scores[idx]) if idx < len(scores) else None,
            "bbox_raw": list(raw_bbox),
            "bbox_expanded": list(expanded_bbox),
            "classification": classification,
        }
        if crop_path is not None:
            obj_data["crop_path"] = str(crop_path.relative_to(task_dir))
        processed_objects.append(obj_data)

        label_text = classification.get("main_class", "?")
        sub = classification.get("subclass", "none")
        if sub and sub != "none":
            label_text += f"/{sub}"
        debug_bboxes.append(expanded_bbox)
        debug_labels.append(f"{obj_id}: {label_text}")

    print("")

    # 5. Save diagnostics artifacts
    bbox_debug_img = draw_bboxes_debug(original_image, debug_bboxes, debug_labels)
    bbox_debug_img.save(diagnostics_dir / "bboxes_overlay.png")

    jsonl_path = diagnostics_dir / "objects_log.jsonl"
    with open(jsonl_path, "w", encoding="utf-8") as fh:
        for obj in processed_objects:
            fh.write(json.dumps(obj, ensure_ascii=False) + "\n")

    # 6. Main result image: colored bboxes + subclass labels + legend
    class_color_map = _build_class_color_map(task_spec)
    result_img = draw_result_image(original_image, processed_objects, class_color_map)
    result_path = task_dir / "result.png"
    result_img.save(result_path)
    logger.info("Main result image saved to %s", result_path)

    # 7. Classification results JSON
    all_main = list(task_spec["main_classes"].keys())
    all_sub = {
        k: v["subclasses"] for k, v in task_spec["main_classes"].items()
    }

    successes = sum(1 for o in processed_objects if o["classification"]["status"] == "success")
    failures = len(processed_objects) - successes

    manifest = {
        "timestamp": datetime.now().isoformat(),
        "image_path": str(image_path),
        "prompt": prompt,
        "gemini_model": GEMINI_MODEL,
        "task_key": task_key,
        "task_name": task_spec["name"],
        "allowed_main_classes": all_main,
        "allowed_subclasses": all_sub,
        "class_colors": {k: list(v) for k, v in class_color_map.items()},
        "total_masks": len(masks),
        "processed_objects": len(processed_objects),
        "classification_successes": successes,
        "classification_failures": failures,
        "gemini_status": "enabled" if gemini_ready else "disabled",
        "objects": [
            {
                "id": o["id"],
                "main_class": o["classification"].get("main_class"),
                "subclass": o["classification"].get("subclass"),
                "reasoning": o["classification"].get("reasoning", ""),
                "status": o["classification"].get("status"),
            }
            for o in processed_objects
        ],
    }

    manifest_path = task_dir / "classification_results.json"
    with open(manifest_path, "w", encoding="utf-8") as fh:
        json.dump(manifest, fh, indent=2, ensure_ascii=False)

    logger.info("Pipeline complete. Results saved to %s", task_dir)
    logger.info("  - Main result image      : %s", result_path)
    logger.info("  - Classification results : %s", manifest_path)
    logger.info("  - Diagnostics            : %s", diagnostics_dir)
    logger.info("  - Successes: %d / Failures: %d", successes, failures)


# ---------------------------------------------------------------------------
# CLI Entrypoint
# ---------------------------------------------------------------------------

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

    print("\n--- SAM3 + Gemini Classification Pipeline ---")
    print(f"    Gemini model : {GEMINI_MODEL}")
    print(f"    Thinking     : medium")

    print(f"\nLoading SAM3 from '{LOCAL_MODEL_DIR}' ...")
    try:
        processor, sam_model, device_str = load_local_sam3()
    except Exception as err:
        print(f"Model loading failed: {err}")
        sys.exit(1)

    run_dir = _create_run_dir(OUTPUT_DIR)
    summary_path = _write_run_summary_header(run_dir, device_str)
    print(f"Session folder: {run_dir.resolve()}")

    iteration = 0

    while True:
        iteration += 1

        # 1. Choose classification task
        task_key, task_spec = choose_task()

        # 2. SAM3 prompt
        prompt = input("\nWhich prompt do you want to give to SAM3? (e.g. 'waste')\n> ").strip()
        if not prompt:
            print("Prompt cannot be empty.")
            continue

        # 3. Image selection
        try:
            images = list_images(DATA_DIR)
            image_path = choose_image(images)
        except Exception as err:
            print(f"Image selection error: {err}")
            continue

        # 4. Create a subfolder for this iteration
        safe_prompt = _safe_prompt_for_filename(prompt, max_len=30)
        task_dir = run_dir / f"{iteration:03d}_{image_path.stem}_{task_key}_{safe_prompt}"
        task_dir.mkdir(parents=True, exist_ok=True)
        print(f"\nOutputs for this task: {task_dir.resolve()}")

        # 5. Run full pipeline into the subfolder
        try:
            run_pipeline(
                prompt=prompt,
                image_path=image_path,
                processor=processor,
                sam_model=sam_model,
                device_str=device_str,
                task_dir=task_dir,
                task_key=task_key,
                task_spec=task_spec,
            )
            _append_run_event(
                summary_path,
                prompt=prompt,
                image_name=image_path.name,
                mode=f"gemini_pipeline_{task_key}",
                output_path=task_dir,
                notes=f"task={task_key}",
            )
        except Exception as exc:
            logger.error("Pipeline failed: %s", exc)
            _append_run_event(
                summary_path,
                prompt=prompt,
                image_name=image_path.name,
                mode=f"gemini_pipeline_{task_key}_error",
                output_path=task_dir,
                notes=f"error={exc}",
            )

        answer = input("\nDo you want to process another image? (yes/no)\n> ").strip().lower()
        if answer not in {"yes", "y"}:
            break


if __name__ == "__main__":
    main()
