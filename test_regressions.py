"""Regression tests for SAM3 improvements.

Lightweight assertions - no pytest required. Run with:
    .venv\\Scripts\\python.exe test_regressions.py
"""
import sys
import os
import json
import subprocess
import warnings
from pathlib import Path

# Suppress warnings during tests
warnings.filterwarnings("ignore")

# Add parent to path for imports
sys.path.insert(0, str(Path(__file__).parent))


def test_single_pixel_mask():
    """BBox for single-pixel mask should be 1x1 in exclusive coordinates."""
    import torch
    from sam_gemini_pipeline import get_bbox_from_mask

    mask = torch.zeros((100, 100), dtype=torch.bool)
    mask[50, 50] = True

    bbox = get_bbox_from_mask(mask)
    assert bbox is not None, "bbox should not be None"
    xmin, ymin, xmax, ymax = bbox

    width = xmax - xmin
    height = ymax - ymin

    assert width == 1, f"Expected width 1, got {width} (bbox: {bbox})"
    assert height == 1, f"Expected height 1, got {height} (bbox: {bbox})"
    print("PASS: Single-pixel mask produces 1x1 bbox")


def test_border_touching_mask():
    """BBox for mask touching borders should include all pixels (exclusive coords)."""
    import torch
    from sam_gemini_pipeline import get_bbox_from_mask

    mask = torch.zeros((100, 100), dtype=torch.bool)
    mask[0, 0] = True  # Top-left corner
    mask[99, 99] = True  # Bottom-right corner

    bbox = get_bbox_from_mask(mask)
    assert bbox is not None, "bbox should not be None"
    xmin, ymin, xmax, ymax = bbox

    # Exclusive coordinates: xmax/ymax are +1 from max pixel index
    assert xmin == 0, f"Expected xmin 0, got {xmin}"
    assert ymin == 0, f"Expected ymin 0, got {ymin}"
    assert xmax == 100, f"Expected xmax 100 (exclusive), got {xmax}"
    assert ymax == 100, f"Expected ymax 100 (exclusive), got {ymax}"
    print("PASS: Border-touching mask bbox correct")


def test_expand_bbox_minimum_size():
    """Expanded bbox should maintain minimum dimensions."""
    from sam_gemini_pipeline import expand_bbox

    # 1x1 bbox in exclusive coordinates
    bbox = (50, 50, 51, 51)
    image_size = (200, 200)

    expanded = expand_bbox(bbox, image_size, factor=1.1)
    xmin, ymin, xmax, ymax = expanded

    width = xmax - xmin
    height = ymax - ymin

    assert width >= 1, f"Expanded bbox must have positive width, got {width}"
    assert height >= 1, f"Expanded bbox must have positive height, got {height}"
    print("PASS: Expanded bbox maintains minimum size")


def test_expand_bbox_respects_bounds():
    """Expanded bbox should not exceed image bounds."""
    from sam_gemini_pipeline import expand_bbox

    # Bbox near top-left corner
    bbox = (0, 0, 10, 10)
    image_size = (100, 100)

    expanded = expand_bbox(bbox, image_size, factor=2.0)
    xmin, ymin, xmax, ymax = expanded

    assert xmin >= 0, f"xmin should be >= 0, got {xmin}"
    assert ymin >= 0, f"ymin should be >= 0, got {ymin}"
    assert xmax <= image_size[0], f"xmax should be <= {image_size[0]}, got {xmax}"
    assert ymax <= image_size[1], f"ymax should be <= {image_size[1]}, got {ymax}"
    print("PASS: Expanded bbox respects image bounds")


def test_crop_image_minimum_size():
    """crop_image should return at least 1x1 even for degenerate bboxes."""
    from PIL import Image
    from sam_gemini_pipeline import crop_image

    img = Image.new("RGB", (100, 100), color=(255, 0, 0))

    # Degenerate bbox (would be 0x0 without fix)
    bbox = (50, 50, 50, 50)

    crop = crop_image(img, bbox)
    w, h = crop.size

    assert w >= 1, f"Crop width should be >= 1, got {w}"
    assert h >= 1, f"Crop height should be >= 1, got {h}"
    print("PASS: crop_image returns minimum 1x1 crop")


def test_runtime_config_thread_count():
    """Thread count should respect SAM3_RESERVE_CORES in a fresh process."""
    env = os.environ.copy()
    env["SAM3_RESERVE_CORES"] = "3"
    for key in ("OMP_NUM_THREADS", "MKL_NUM_THREADS", "OPENBLAS_NUM_THREADS", "NUMEXPR_NUM_THREADS"):
        env.pop(key, None)

    code = (
        "import json, os, runtime_config; "
        "print(json.dumps({"
        "'reserve': runtime_config.RESERVE_CORES, "
        "'cpu_count': runtime_config.CPU_COUNT, "
        "'threads': runtime_config.CPU_THREADS, "
        "'omp': os.environ.get('OMP_NUM_THREADS'), "
        "'mkl': os.environ.get('MKL_NUM_THREADS')"
        "}))"
    )
    completed = subprocess.run(
        [sys.executable, "-c", code],
        cwd=Path(__file__).parent,
        env=env,
        capture_output=True,
        text=True,
        check=True,
    )
    cfg = json.loads(completed.stdout.strip())
    expected_threads = max(1, cfg["cpu_count"] - 3)

    assert cfg["reserve"] == 3, f"Expected reserve=3, got {cfg['reserve']}"
    assert cfg["threads"] == expected_threads, (
        f"Expected {expected_threads} threads with reserve=3, got {cfg['threads']}"
    )
    assert cfg["omp"] == str(expected_threads), "OMP_NUM_THREADS did not follow reserve setting"
    assert cfg["mkl"] == str(expected_threads), "MKL_NUM_THREADS did not follow reserve setting"
    print(f"PASS: Thread env configurability works (reserve=3, using={cfg['threads']}/{cfg['cpu_count']})")


def test_runtime_config_check_ram():
    """check_available_ram should return positive float and warn on low threshold."""
    import io
    import logging

    # Import runtime_config at test start
    import runtime_config

    # Test normal call (should return positive)
    available = runtime_config.check_available_ram(min_gb=0.001)  # Very low threshold
    assert available > 0, f"Available RAM should be positive, got {available}"
    print(f"PASS: Available RAM check returns positive ({available:.2f} GB)")

    # Test with impossibly high threshold to trigger warning
    # Capture log output
    log_capture = io.StringIO()
    handler = logging.StreamHandler(log_capture)
    handler.setLevel(logging.WARNING)
    runtime_config.logger.addHandler(handler)

    try:
        # Set threshold to 1 million GB (impossible)
        available = runtime_config.check_available_ram(min_gb=1000000.0)
        assert available > 0

        # Check that a warning was logged
        log_output = log_capture.getvalue()
        assert "Low available RAM" in log_output or "WARNING" in log_output, \
            "Expected RAM warning for absurdly high threshold"
        print("PASS: RAM check warns when below threshold")

    finally:
        runtime_config.logger.removeHandler(handler)


def test_runtime_config_abort_on_low_ram():
    """check_available_ram should raise when abort_on_low_ram is enabled."""
    import runtime_config

    try:
        runtime_config.check_available_ram(min_gb=1000000.0, abort_on_low_ram=True)
    except RuntimeError as exc:
        assert "Low available RAM" in str(exc)
        print("PASS: RAM check aborts when configured")
        return

    raise AssertionError("Expected RuntimeError when abort_on_low_ram=True")


def test_runtime_config_get_thread_config():
    """get_thread_config should return valid configuration dict."""
    # Import runtime_config at test start
    import runtime_config

    cfg = runtime_config.get_thread_config()

    assert "reserve_cores" in cfg
    assert "total_cores" in cfg
    assert "using_threads" in cfg
    assert "env_vars" in cfg

    assert cfg["using_threads"] >= 1
    assert cfg["total_cores"] >= 1
    assert cfg["using_threads"] <= cfg["total_cores"]

    print(f"PASS: Thread config valid (using={cfg['using_threads']}/{cfg['total_cores']})")


def main():
    """Run all regression tests."""
    print("=" * 60)
    print("Running SAM3 Regression Tests")
    print("=" * 60)
    print()

    tests = [
        ("BBox/Crop: Single-pixel mask", test_single_pixel_mask),
        ("BBox/Crop: Border-touching mask", test_border_touching_mask),
        ("BBox/Crop: expand_bbox minimum size", test_expand_bbox_minimum_size),
        ("BBox/Crop: expand_bbox respects bounds", test_expand_bbox_respects_bounds),
        ("BBox/Crop: crop_image minimum size", test_crop_image_minimum_size),
        ("Runtime: Thread count respects env", test_runtime_config_thread_count),
        ("Runtime: RAM check returns positive", test_runtime_config_check_ram),
        ("Runtime: RAM check aborts when configured", test_runtime_config_abort_on_low_ram),
        ("Runtime: Thread config valid", test_runtime_config_get_thread_config),
    ]

    passed = 0
    failed = 0

    for name, test_fn in tests:
        try:
            test_fn()
            passed += 1
        except Exception as e:
            failed += 1
            print(f"FAIL: {name}")
            print(f"      {type(e).__name__}: {e}")
        print()

    print("=" * 60)
    print(f"Results: {passed} passed, {failed} failed")
    print("=" * 60)

    return 0 if failed == 0 else 1


if __name__ == "__main__":
    sys.exit(main())
