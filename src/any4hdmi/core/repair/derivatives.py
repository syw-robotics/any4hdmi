"""Constrained temporal smoothing of residual spikes after windowed IK."""
import mujoco
import numpy as np
from scipy import sparse
from scipy.optimize import linprog

from .g1 import TOL, affected_frames, pose_change_bounds, sample_poses, sample_slice, scan_target, violations
from .motion import correction_violations, differences, support_errors


def _spatial_cuts(geometry, trial, dofs, step, clearance, support_limit, anchors, start, times):
    """Linearize only clearance and support constraints violated by this trial."""
    rows, rhs = [], []

    def add(time, direction, deficit):
        row = np.zeros_like(step)
        frame = int(time)
        alpha = time - frame
        row[frame] = -(1 - alpha) * direction[dofs]
        if alpha:
            row[frame + 1] = -alpha * direction[dofs]
        rows.append(sparse.csr_matrix(row.reshape(1, -1)))
        rhs.append(np.sum(row * step) - deficit)

    gaps = scan_target(geometry, trial, times)[:, :2]
    indices, kinds = np.nonzero(gaps < clearance - TOL)
    poses = sample_poses(trial, times[indices]) if len(indices) else ()
    for i, kind, pose in zip(indices, kinds, poses):
        geometry.forward(pose, collision=bool(kind))
        target = clearance[i, kind]
        contacts = geometry.collision_rows if kind else geometry.ground_rows
        for dist, jac in contacts(target):
            if dist < target:
                add(times[i], jac, target - dist + TOL)

    for i in np.flatnonzero(support_errors(geometry, trial, anchors, None, start) > support_limit):
        geometry.forward(trial[i], collision=False)
        for body, point, target, mask in anchors:
            if mask[start + i]:
                world = geometry.data.xpos[body] + geometry.data.xmat[body].reshape(3, 3) @ point
                offset = target[start + i] - world
                length = np.linalg.norm(offset)
                if length > support_limit[i]:
                    direction = (offset / length) @ geometry.point_jacobian(world, body)
                    add(i, direction, length - support_limit[i] + TOL)
    return rows, rhs


def _smooth_region(geometry, ref, original, delta, dt, limits, anchors, start, dofs, bounds, fixed, *, times=None):
    settings = geometry.settings
    n, k = len(ref), len(dofs)
    restore = times is not None
    if not restore:
        times = np.arange(2*n-1) / 2
    size = n * k
    base = delta[:, dofs]
    angles = original[:, limits.cols].astype(float)
    hinge = (limits.dofs[:, None] == dofs).astype(float)
    eye = sparse.eye(n, format='csr')
    identity = sparse.eye(size, format='csr')

    # x is the change to IK. The last variable measures excess over the solver budgets.
    matrices, rhs, slack = [], [], []

    def constraint(matrix, upper, allowance=0.):
        matrices.append(matrix)
        rhs.append(np.ravel(upper))
        slack.append(np.full(matrix.shape[0], -allowance))

    op = eye
    budgets = (settings.max_correction_speed, settings.max_correction_acceleration)
    scales = (settings.correction_acceptance_scale, settings.correction_acceleration_acceptance_scale)
    for order, ((lo, hi), physical, budget, scale) in enumerate(zip(bounds, limits.motion_bounds(dt), budgets, scales), 1):
        if n <= order:
            break
        op = op[1:] - op[:-1]
        matrix = sparse.kron(op, sparse.eye(k), format='csr')
        diff = np.diff(base, n=order, axis=0)
        cap = budget * dt**order
        upper, lower = hi[start:start+n-order, dofs] - diff, diff - lo[start:start+n-order, dofs]
        # Minimize the fraction of the acceptance headroom needed if the base budgets conflict.
        headroom = cap * (scale - 1.)
        excess = np.maximum(headroom - TOL, -np.minimum(upper, lower).min(axis=0))
        for row, room in ((matrix, upper), (-matrix, lower)):
            if restore:
                # Leave float32 rounding room on moving frames.
                constraint(row, room - np.minimum(TOL, np.maximum(room, 0.)))
            else:
                constraint(row, room, headroom if headroom > 0 else cap)
                constraint(row, room + excess)
        motion = sparse.kron(op, hinge, format='csr')
        actual = np.diff(angles, n=order, axis=0)
        constraint(motion, physical - actual)
        constraint(-motion, physical + actual)
    joint_rows = limits.linear_rows @ hinge
    moving = joint_rows.any(axis=1)
    gap = angles @ limits.linear_rows[moving].T - limits.linear_bounds[moving]
    constraint(sparse.kron(eye, -joint_rows[moving], format='csr'), gap if restore else np.maximum(gap, 0.))

    cap = pose_change_bounds(settings, geometry.model.nv)[dofs]
    lower, upper = -cap - base, cap - base
    if not restore:
        lower, upper = np.minimum(lower, 0.), np.maximum(upper, 0.)
    lower[fixed] = upper[fixed] = 0.
    variable_bounds = np.vstack((np.c_[lower.ravel(), upper.ravel()], np.tile([0., np.inf], (size + 1, 1))))
    if restore:
        clearance = np.broadcast_to([settings.clearance, settings.self_clearance], (len(times), 2))
        support_limit = np.full(n, settings.max_support_drift)
    else:
        clearance = scan_target(geometry, original)[:, :2]
        support_limit = np.maximum(settings.max_support_drift, support_errors(geometry, original, anchors, None, start))
    for _ in range(settings.iterations):
        A = sparse.bmat([[sparse.vstack(matrices), None, sparse.csr_matrix(np.concatenate(slack)[:, None])],
                         [identity, -identity, None], [-identity, -identity, None]], format='csr')
        b = np.r_[np.concatenate(rhs), np.zeros(2 * size)]
        if not restore:
            variable_bounds[-1, 1] = np.inf
            peak = linprog(np.r_[np.zeros(2 * size), 1.], A_ub=A, b_ub=b, bounds=variable_bounds)
            if not peak.success:
                return
            variable_bounds[-1, 1] = peak.x[-1] + TOL
        fit = linprog(np.r_[np.zeros(size), np.ones(size), 0.], A_ub=A, b_ub=b, bounds=variable_bounds)
        if not fit.success:
            return
        step = fit.x[:size].reshape(n, k)
        trial = original.copy()
        rotational = (dofs >= 3) & (dofs < 6)
        linear = dofs[~rotational]
        cols = np.where(linear < 3, linear, linear + 1)
        trial[:, cols] = original[:, cols].astype(float) + step[:, ~rotational]
        for i in np.flatnonzero(step[:, rotational].any(axis=1)):
            rotation = delta[i, 3:6].copy()
            rotation[dofs[rotational] - 3] += step[i, rotational]
            quat = ref[i, 3:7].astype(float)
            mujoco.mju_quatIntegrate(quat, rotation, 1.)
            trial[i, 3:7] = -quat if quat @ original[i, 3:7] < 0 else quat
        cuts, deficits = _spatial_cuts(geometry, trial, dofs, step, clearance, support_limit, anchors, start, times)
        if not cuts:
            original[:] = trial
            return
        constraint(sparse.vstack(cuts), deficits)


def _regions(active, dt, settings, *, seed_search=False):
    frames = np.flatnonzero(active)
    if not frames.size:
        return
    # A large collision seed needs time to move around the obstacle and settle.
    padding = settings.transition_seconds * (2 if seed_search else 1)
    radius = max(2, int(np.ceil(padding / dt)))
    for group in np.split(frames, np.flatnonzero(np.diff(frames) > 2 * radius + 1) + 1):
        start, stop = max(0, group[0] - radius), min(len(active), group[-1] + radius + 1)
        fixed = np.zeros(stop - start, dtype=bool)
        if start:
            fixed[:2] = True
        if stop < len(active):
            fixed[-2:] = True
        yield group, start, stop, fixed


def smooth_derivatives(geometry, source, q, dt, limits, anchors):
    """Optimize assembled motion, including differences spanning an IK window seam."""
    settings = geometry.settings
    delta = differences(geometry.model, source, q)
    bounds = tuple(limits.correction_bounds(source, dt, settings))
    active = np.zeros_like(delta, dtype=bool)
    angles = q[:, limits.cols].astype(float)
    for order, ((lo, hi), physical) in enumerate(zip(bounds, limits.motion_bounds(dt)), 1):
        diff = np.diff(delta, n=order, axis=0)
        bad = (diff < lo - TOL) | (diff > hi + TOL)
        bad[:, limits.dofs] |= abs(np.diff(angles, n=order, axis=0)) > physical + TOL
        for shift in range(order + 1):
            active[shift:shift + len(bad)] |= bad

    for group, start, stop, fixed in _regions(active.any(axis=1), dt, settings):
        dofs = np.flatnonzero(active[group].any(axis=0))
        _smooth_region(geometry, source[start:stop], q[start:stop], delta[start:stop], dt, limits,
                       anchors, start, dofs, bounds, fixed)


def _contact_seeds(geometry, reference, original, dt, limits, fixed, rows, times=None):
    """Try the existing pose first, then search both sides of penetrating contacts."""
    yield original
    settings = geometry.settings
    bad = np.flatnonzero(rows[:, 1] < settings.self_clearance - TOL)
    if not len(bad) or not settings.collision_seed_levels:
        return
    affected = np.zeros(len(limits.dofs), dtype=bool)
    if times is None:
        times = np.arange(len(rows)) / 2
    for pose in sample_poses(original, times[bad]):
        geometry.forward(pose)
        for _, jac in geometry.collision_rows(settings.self_clearance):
            affected |= abs(jac[limits.dofs]) > TOL

    # Fade a coherent joint offset to zero at the edge of the repair interval.
    from scipy.ndimage import distance_transform_edt
    adjacent = np.zeros(len(original), dtype=bool)
    adjacent[times[bad].astype(int)] = adjacent[np.ceil(times[bad]).astype(int)] = True
    radius = max(2, int(np.ceil(2 * settings.transition_seconds / dt)))
    distance = distance_transform_edt(~adjacent)
    weight = .5 + .5 * np.cos(np.pi * np.minimum(1., distance / (radius - 1)))
    weight[fixed] = 0.
    levels = settings.max_joint_change * np.exp2(-np.arange(settings.collision_seed_levels, dtype=float))
    offsets = np.r_[-levels, levels[::-1]]

    def penetration(q, cutoff):
        gaps = []
        for pose in sample_poses(q, times):
            geometry.forward(pose)
            deficit = settings.self_clearance - geometry.self_gap(settings.self_clearance)
            # max + mean of nonnegative deficits cannot beat this lower bound.
            if deficit >= cutoff:
                return deficit
            gaps.append(deficit)
        return max(gaps) + np.mean(gaps)

    current = original
    best = penetration(current, np.inf)
    for _ in range(settings.iterations):
        chosen = None
        for j in np.flatnonzero(affected):
            col = limits.cols[j]
            lower = np.maximum(limits.lower[j], reference[:, col] - settings.max_joint_change)
            upper = np.minimum(limits.upper[j], reference[:, col] + settings.max_joint_change)
            for offset in offsets:
                trial = current.copy()
                trial[:, col] = np.clip(current[:, col] + weight * offset, lower, upper)
                trial[fixed] = original[fixed]
                score = penetration(trial, best - TOL)
                if score < best - TOL:
                    best, chosen = score, trial
                    if best == 0.:
                        break
            if best == 0.:
                break
        if chosen is None:
            return
        current = chosen
        yield current
        if best == 0.:
            return


def restore_clearance(geometry, source, q, dt, limits, anchors, rows, times=None):
    """Resolve residual contacts in isolated neighborhoods using all movable coordinates."""
    settings = geometry.settings
    if times is None:
        times = np.arange(len(rows)) / 2
    bad = violations(rows, settings)
    active = limits.violations(q, dt) | affected_frames(bad, times)
    if not active.any():
        return
    delta = differences(geometry.model, source, q)
    change = pose_change_bounds(settings, geometry.model.nv)
    active |= (abs(delta) > change + 1e-5).any(axis=1)
    active |= support_errors(geometry, q, anchors, None) > settings.max_support_drift
    accepted = tuple(limits.correction_bounds(source, dt, settings, scale=settings.correction_acceptance_scale,
                                             acceleration_scale=settings.correction_acceleration_acceptance_scale))
    search = settings.collision_seed_levels and (rows[:, 1] < settings.self_clearance - TOL).any()
    for _, start, stop, fixed in _regions(active, dt, settings, seed_search=search):
        ref = source[start:stop]
        section = sample_slice(times, start, stop)
        local_rows = rows[section]
        local_times = times[section] - start
        for seed in _contact_seeds(geometry, ref, q[start:stop], dt, limits, fixed, local_rows, local_times):
            trial = seed.copy()
            _smooth_region(geometry, ref, trial, differences(geometry.model, ref, seed), dt, limits, anchors, start,
                           np.arange(geometry.model.nv), accepted, fixed, times=local_times)
            if np.array_equal(q[start:stop], trial):
                continue
            trial_rows = scan_target(geometry, trial, local_times)
            correction = differences(geometry.model, source[start:stop], trial)
            local = [(lo[start:stop-order], hi[start:stop-order]) for order, (lo, hi) in enumerate(accepted, 1)]
            if (not violations(trial_rows, settings).any() and not limits.violations(trial, dt).any()
                    and not correction_violations(correction, local).any() and (abs(correction) <= change + 1e-5).all()
                    and (support_errors(geometry, trial, anchors, None, start) <= settings.max_support_drift).all()):
                q[start:stop] = trial
                local_rows[:] = trial_rows
                break
