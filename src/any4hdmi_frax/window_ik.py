"""Repair one motion window by blending short IK solves, then refining residual violations."""
import mujoco
import numpy as np
from scipy.interpolate import CubicSpline
from scipy.ndimage import gaussian_filter1d

from any4hdmi.core.repair.g1 import (
    TOL, affected_frames, check_times, near_rows, pose_change_bounds, sample_poses, sample_slice, scan_target, violations,
)
from any4hdmi.core.repair.motion import correction_violations, differences, support_errors, support_rows
from .block_qp import block_step


def _linearize(geometry, q, limits, anchors, offset, times):
    """Contact and joint inequalities plus least-squares support targets."""
    constraints, support, contacts = [], [], []
    joint_rows = np.zeros((len(limits.linear_rows), geometry.model.nv))
    joint_rows[:, limits.dofs] = limits.linear_rows
    deficits = limits.linear_bounds - q[:, limits.cols] @ limits.linear_rows.T
    for time, pose in zip(times, sample_poses(q, times)):
        frame = int(time)
        rows, pairs = near_rows(geometry, pose)
        contacts.append(pairs)
        if time == frame:
            deficit = deficits[frame]
            rows.extend((joint_rows[k], deficit[k]) for k in np.flatnonzero(deficit > -.03))
            support.append(list(support_rows(geometry, anchors, offset + frame)))
        constraints.append(rows)
    return constraints, support, contacts


def _refinement_blocks(mask, q, start, stop, source_length, dt, limits, iteration, pad):
    """Stagger seams so a frame frozen in one iteration can move in the next."""
    active = np.flatnonzero(mask)
    width = 3 * pad
    for group in np.split(active, np.flatnonzero(np.diff(active) > 2*pad) + 1):
        lo, hi = max(0, group[0] - pad), min(len(q), group[-1] + pad + 1)
        first = lo + (width // 2 if iteration % 2 else width)
        seams = [lo, *range(first, hi, width), hi]
        for begin, end in zip(seams, seams[1:]):
            if not mask[begin:end].any():
                continue
            angles = q[begin:end, limits.cols]
            sharp = any((abs(np.diff(angles, n=order, axis=0)) > bound).any()
                        for order, bound in enumerate(limits.motion_bounds(dt), 1))
            n = end - begin
            if sharp or n <= 6:
                basis = np.eye(n)  # A sparse spline cannot follow a sharp turn.
            else:
                knots = np.unique(np.r_[np.arange(0, n, max(2, round((1/15) / dt))), n - 1])
                basis = CubicSpline(knots, np.eye(len(knots)))(np.arange(n))
            # Two fixed frames preserve the seam velocity as well as its position.
            if begin or start:
                basis[:2] = 0.
            if end < len(q) or stop < source_length:
                basis[-2:] = 0.
            if basis.any():
                yield begin, end, basis[:, basis.any(axis=0)], sharp


def solve_window(geometry, source, start, stop, dt, limits, anchors, *, previous=None, targeted=False, times=None):
    """Seed from the source or a previous repair, then rescan only neighborhoods that moved."""
    model, settings = geometry.model, geometry.settings
    reference = source[start:stop]
    if times is None:
        times = check_times(len(source), dt, settings.verification_fps)[0]
        times = times[sample_slice(times, start, stop)] - start
    q = (previous if targeted else reference).astype(float)
    smooth = .12 if previous is None else .24
    if previous is not None and not targeted:
        seed = gaussian_filter1d(differences(model, reference, previous), .12 / dt, axis=0)
        for pose, correction in zip(q, seed):
            mujoco.mj_integratePos(model, pose, correction, 1.)
    delta = differences(model, reference, q)
    step = np.zeros_like(delta)
    if not targeted:
        base_times = np.arange(2 * len(q) - 1) / 2
        constraints, support, contacts = _linearize(geometry, q, limits, anchors, start, base_times)
        hop = max(2, round(settings.ik_block_stride_seconds / dt))
        # Blend the overlapping solves before checking the repaired frames and midpoints.
        for center in range(0, len(q) + hop - 1, hop):
            lo, hi = max(0, center - hop + 1), min(len(q), center + hop)
            local = block_step(constraints[2*lo:2*hi-1], support[lo:hi], delta[lo:hi], q[lo:hi],
                               limits, dt, smooth, times=base_times[2*lo:2*hi-1] - lo,
                               contacts=contacts[2*lo:2*hi-1], follow_source=previous is None)
            weights = .5 + .5 * np.cos(np.pi * (np.arange(lo, hi) - center) / hop)
            step[lo:hi] += weights[:, None] * local
    bad = np.ones(len(times), dtype=bool)
    gaps = np.empty((len(times), 2))
    clearance = np.array([settings.clearance, settings.self_clearance])
    regions = [(0, len(q))]
    support_bad = np.zeros(len(q), dtype=bool)
    max_iterations = min(settings.iterations, 8)
    bounds = tuple(limits.correction_bounds(reference, dt, settings)) if previous is not None else ()
    change = pose_change_bounds(settings, model.nv) + 1e-5
    pad = max(4, round(settings.refinement_padding_seconds / dt))
    for iteration in range(max_iterations):
        if start:
            step[0] = -delta[0]
        if stop < len(source):
            step[-1] = -delta[-1]
        step *= np.minimum(1., .15 / np.maximum(np.abs(step).max(axis=1), 1e-12))[:, None]
        for lo, hi in regions:
            left, right = max(0, lo - 1), min(len(q), hi + 1)
            section = sample_slice(times, left, right)
            local_times = times[section] - left
            previous_q = q[lo:hi].copy()
            # Backtrack a refinement that increases the worst clearance deficit.
            worst = (clearance - gaps[section]).max() if iteration else np.inf
            for scale in (1., .5, .25, .125):
                q[lo:hi] = previous_q
                for pose, correction in zip(q[lo:hi], step[lo:hi]):
                    mujoco.mj_integratePos(model, pose, correction, scale)
                checked = scan_target(geometry, q[left:right], local_times)
                if (clearance - checked[:, :2]).max() <= worst + TOL:
                    gaps[section] = checked[:, :2]
                    bad[section] = violations(checked, settings)
                    break
            else:
                q[lo:hi] = previous_q
            drift = support_errors(geometry, q[lo:hi], anchors, None, start + lo)
            support_bad[lo:hi] = drift > settings.max_support_drift
        delta = differences(model, reference, q)
        needs_refinement = affected_frames(bad, times) | support_bad | limits.violations(q, dt)
        needs_refinement |= correction_violations(delta, bounds)
        if targeted:
            needs_refinement |= (abs(delta) > change).any(axis=1)
        if not needs_refinement.any() or iteration + 1 == max_iterations:
            break
        regions = []
        step.fill(0.)
        for lo, hi, basis, sharp in _refinement_blocks(needs_refinement, q, start, stop, len(source), dt, limits, iteration, pad):
            # Add off-grid cuts only where the denser scan found a violation.
            section = sample_slice(times, lo, hi)
            local = times[section] - lo
            selected = local[(local % .5 == 0) | bad[section]]
            con, sup, pairs = _linearize(geometry, q[lo:hi], limits, anchors, start + lo, selected)
            step[lo:hi] = block_step(con, sup, delta[lo:hi], q[lo:hi], limits, dt, smooth,
                                     times=selected, contacts=pairs, follow_source=sharp, frame_basis=basis, settings=settings,
                                     reference=reference[lo:hi], targeted=targeted)
            regions.append((lo, hi))
    return q, iteration + 1
