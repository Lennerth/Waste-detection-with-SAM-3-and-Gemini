"""Runtime configuration for SAM3: CPU throttling and RAM checks.

Import this module BEFORE importing numpy or torch to ensure thread limits take effect.
Environment variables:
- SAM3_RESERVE_CORES: Number of cores to leave free (default: 2)
- SAM3_MIN_FREE_RAM_GB: Minimum free RAM threshold in GB for warning (default: 6.0)
- SAM3_ABORT_ON_LOW_RAM: Set to 1/true/yes to stop when free RAM is below threshold
"""
import os
import logging
from typing import Optional

logger = logging.getLogger(__name__)

# Calculate number of threads to use (leave reserve cores free)
RESERVE_CORES = int(os.getenv("SAM3_RESERVE_CORES", "2"))
CPU_COUNT = os.cpu_count() or 1
CPU_THREADS = max(1, CPU_COUNT - RESERVE_CORES)

# Set environment variables for BLAS/LAPACK libraries BEFORE importing numpy/torch
# Use setdefault to respect user-set values
os.environ.setdefault("OMP_NUM_THREADS", str(CPU_THREADS))
os.environ.setdefault("MKL_NUM_THREADS", str(CPU_THREADS))
os.environ.setdefault("OPENBLAS_NUM_THREADS", str(CPU_THREADS))
os.environ.setdefault("NUMEXPR_NUM_THREADS", str(CPU_THREADS))

logger.debug("Runtime config: reserve_cores=%d, total_cores=%d, using_threads=%d", RESERVE_CORES, CPU_COUNT, CPU_THREADS)


def apply_torch_thread_limit() -> None:
    """Apply thread limits to PyTorch after it has been imported.

    Call this AFTER importing torch. Sets both intra-op and inter-op thread pools.
    """
    import torch

    torch.set_num_threads(CPU_THREADS)
    logger.info("Set torch intra-op threads to %d", CPU_THREADS)

    # Inter-op threads (for parallel ops) can only be set once, so guard it
    try:
        torch.set_num_interop_threads(min(2, CPU_THREADS))
        logger.info("Set torch inter-op threads to %d", min(2, CPU_THREADS))
    except RuntimeError as e:
        logger.debug("Could not set torch inter-op threads (may already be set): %s", e)


def check_available_ram(min_gb: Optional[float] = None, abort_on_low_ram: Optional[bool] = None) -> float:
    """Check available system RAM and warn if below threshold.

    Args:
        min_gb: Minimum free RAM in GB to trigger warning. If None, uses
                SAM3_MIN_FREE_RAM_GB env var (default 6.0).
        abort_on_low_ram: If True, raise RuntimeError when available RAM is
                          below the threshold. If None, reads
                          SAM3_ABORT_ON_LOW_RAM (default false).

    Returns:
        Available RAM in GB.

    Note:
        By default this is a warning-only check. Set SAM3_ABORT_ON_LOW_RAM=1
        for a hard stop before model loading.
    """
    try:
        import psutil
    except ImportError:
        logger.warning("psutil not installed. Cannot check available RAM. Consider: pip install psutil")
        return -1.0

    if min_gb is None:
        min_gb = float(os.getenv("SAM3_MIN_FREE_RAM_GB", "6.0"))
    if abort_on_low_ram is None:
        abort_on_low_ram = os.getenv("SAM3_ABORT_ON_LOW_RAM", "").lower() in {"1", "true", "yes", "y"}

    mem = psutil.virtual_memory()
    available_gb = mem.available / (1024 ** 3)

    logger.info("System RAM: %.1f GB total, %.1f GB available", mem.total / (1024 ** 3), available_gb)

    if available_gb < min_gb:
        msg = (
            f"WARNING: Low available RAM ({available_gb:.1f} GB). "
            "SAM3 may cause system slowdown or swap thrashing. "
            "Consider closing other applications or setting SAM3_MIN_FREE_RAM_GB "
            "to a lower threshold."
        )
        logger.warning(msg)
        print(f"\n{'='*60}")
        print(msg)
        print(f"{'='*60}\n")
        if abort_on_low_ram:
            raise RuntimeError(msg)

    return available_gb


def get_thread_config() -> dict:
    """Return current thread configuration for logging/debugging."""
    return {
        "reserve_cores": RESERVE_CORES,
        "total_cores": CPU_COUNT,
        "using_threads": CPU_THREADS,
        "env_vars": {
            "OMP_NUM_THREADS": os.environ.get("OMP_NUM_THREADS"),
            "MKL_NUM_THREADS": os.environ.get("MKL_NUM_THREADS"),
            "OPENBLAS_NUM_THREADS": os.environ.get("OPENBLAS_NUM_THREADS"),
            "NUMEXPR_NUM_THREADS": os.environ.get("NUMEXPR_NUM_THREADS"),
        },
    }
