"""DPO coordination API package."""

import os

__version__ = "1.0.0"


def _cgroup_cpu_quota() -> int | None:
    """Return the effective CPU quota in whole cores (ceil), or None."""
    try:
        with open("/sys/fs/cgroup/cpu.max", "r", encoding="ascii") as f:
            parts = f.read().split()
        if len(parts) == 2 and parts[0] != "max":
            quota, period = int(parts[0]), int(parts[1])
            if quota > 0 and period > 0:
                return max(1, -(-quota // period))  # ceil
    except (OSError, ValueError):
        pass
    try:
        with open("/sys/fs/cgroup/cpu/cpu.cfs_quota_us", "r", encoding="ascii") as f:
            quota = int(f.read().strip())
        with open("/sys/fs/cgroup/cpu/cpu.cfs_period_us", "r", encoding="ascii") as f:
            period = int(f.read().strip())
        if quota > 0 and period > 0:
            return max(1, -(-quota // period))
    except (OSError, ValueError):
        pass
    return None


def _configure_blas_threads() -> None:
    # Must run before NumPy/OpenBLAS is imported.  Under a cgroup CPU quota
    # (e.g. 2 cores while affinity shows 8) default thread counts cause CFS
    # throttling; match the quota and cap to avoid over-subscription.
    forced = os.environ.get("DPO_BLAS_THREADS")
    if forced and forced.isdigit() and int(forced) > 0:
        n = int(forced)
    else:
        quota = _cgroup_cpu_quota()
        n = quota if quota is not None else min(os.cpu_count() or 1, 8)
        n = max(1, min(n, 8))
    for var in (
        "OPENBLAS_NUM_THREADS",
        "OMP_NUM_THREADS",
        "MKL_NUM_THREADS",
        "NUMEXPR_NUM_THREADS",
        "VECLIB_MAXIMUM_THREADS",
    ):
        os.environ.setdefault(var, str(n))


_configure_blas_threads()
