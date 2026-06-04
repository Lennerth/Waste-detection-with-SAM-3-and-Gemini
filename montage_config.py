"""Shared configuration and utilities for montage generation scripts."""

import os
from pathlib import Path
from typing import List, Tuple

# Default grid search parameters (mask_threshold values for columns)
DEFAULT_MASK_VALS: List[float] = [0.55, 0.60, 0.65, 0.70, 0.75, 0.80, 0.85, 0.90]

# Default score threshold values for rows
DEFAULT_SCORE_VALS: List[float] = [0.20, 0.30, 0.40, 0.50, 0.60, 0.70, 0.80]

# Default output folder pattern
DEFAULT_FOLDER_PATTERN = "outputs/run_{run_id}/SAM3_grid"


def build_filename(score: float, mask: float) -> str:
    """Build filename for a grid cell based on score and mask thresholds.

    Format: threshold_{score:.2f}_mask_{mask:.2f}.png
    """
    return f"threshold_{score:.2f}_mask_{mask:.2f}.png"


def build_full_path(folder: str, score: float, mask: float) -> str:
    """Build full path for a grid cell image."""
    return os.path.join(folder, build_filename(score, mask))


def get_default_grid_params() -> Tuple[List[float], List[float]]:
    """Get default mask and score value lists for grid generation."""
    return DEFAULT_MASK_VALS.copy(), DEFAULT_SCORE_VALS.copy()


def resolve_grid_folder(run_id: str = "004") -> Path:
    """Resolve the default grid folder path for a given run ID."""
    folder_str = DEFAULT_FOLDER_PATTERN.format(run_id=run_id)
    return Path(folder_str)
