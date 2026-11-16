"""Optional FRAX workflow for any4hdmi."""
from any4hdmi.core.motion_config import MotionCheckConfig as Config


def repair(source, output, config=Config(), *, workers=1):
    """Repair existing G1 motions with FRAX differential IK."""
    from any4hdmi.core.repair.trajectory import run_dataset
    from .window_ik import solve_window
    from threadpoolctl import threadpool_limits

    if type(workers) is not int or workers < 1:
        raise ValueError("workers must be a positive integer")
    # These small dense IK systems run faster with single-threaded BLAS.
    with threadpool_limits(limits=1, user_api="blas"):
        return run_dataset(source, output, config=config, solve_window=solve_window, workers=workers)


__all__ = ["Config", "repair"]
