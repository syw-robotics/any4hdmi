"""Fit one temporal block of pose corrections with ElastiQP."""
import elastiqp
import numpy as np

from any4hdmi.core.repair.g1 import pose_change_bounds


def _project(basis, samples, nv, components=1):
    """Map frame-space Jacobians into the shared temporal coefficients."""
    nvar = basis.shape[1] * nv
    count = components * sum(len(entries) for entries in samples)
    rows = np.empty((count, nvar))
    targets = np.empty(count)
    offset = 0
    for weights, entries in zip(basis, samples):
        if entries:
            jac, rhs = zip(*entries)
            end = offset + components * len(entries)
            np.multiply(weights[None, :, None], np.asarray(jac).reshape(-1, 1, nv),
                        out=rows[offset:end].reshape(-1, len(weights), nv))
            targets[offset:end] = np.ravel(rhs)
            offset = end
    return rows, targets


def _axis_rows(basis_diff, edges, axes, nv):
    """One row per active (frame difference, degree of freedom)."""
    rows = np.zeros((len(edges), basis_diff.shape[1], nv))
    rows[np.arange(len(edges)), :, axes] = basis_diff[edges]
    return rows.reshape(len(edges), basis_diff.shape[1] * nv)


def _reduced_step(hess, grad, matrix, upper, nv):
    """Solve an independent subset of axes, accepting only a full-problem optimum."""
    # The curvature cost is per axis. Include all axes driven by the objective
    # or a violated inequality, with every time coefficient for each such axis.
    # Slicing and rechecking a nearly full matrix costs more than it saves.
    active = grad.reshape(-1, nv).any(axis=0)
    if 2 * active.sum() >= nv:
        return None
    active |= matrix[upper < 0].reshape(-1, nv).any(axis=0)
    if 2 * active.sum() >= nv:
        return None
    keep = np.tile(active, len(grad) // nv)
    # Stance targets can couple different axes through the Hessian.
    if hess[np.ix_(keep, ~keep)].any():
        return None
    # Drop rows involving inactive axes. If they are satisfied afterwards,
    # adding them back costs no slack and cannot improve the relaxed optimum.
    included = ~matrix[:, ~keep].any(axis=1)
    result = elastiqp.solve(hess[np.ix_(keep, keep)], grad[keep], matrix[np.ix_(included, keep)],
                            upper[included], 1e4, max_iter=512)
    if not result.converged or not np.isfinite(result.x).all():
        return None
    step = np.zeros_like(grad)
    step[keep] = result.x
    if ((matrix @ step > upper) & ~included).any():
        return None
    return step


def block_step(constraints, support, delta, q, limits, dt, smooth_seconds, *, times, contacts,
               follow_source=False, frame_basis=None, settings=None, reference=None, targeted=False):
    """Fit basis coefficients and return a tangent-space update for each stored pose."""
    frames, nv = delta.shape
    if frame_basis is None:
        t = np.linspace(0., 1., frames)
        frame_basis = np.column_stack(((1-t)**2, 2*t*(1-t), t*t)) if frames > 2 else np.eye(frames)
    nvar = frame_basis.shape[1] * nv
    left = times.astype(int)
    alpha = (times - left)[:, None]
    samples = (1 - alpha) * frame_basis[left] + alpha * frame_basis[np.ceil(times).astype(int)]
    rows, lower = _project(samples, constraints, nv)
    support_jac, goal = _project(frame_basis, support, nv, components=3)

    # Penalize pose change and curvature. Stance anchors pull the sole toward its source position.
    weights = np.ones(nv)
    weights[:6] = 4.
    curvature = np.diff(frame_basis, n=2, axis=0)
    penalty = (smooth_seconds / dt)**4
    hess = np.kron(frame_basis.T @ frame_basis + penalty * curvature.T @ curvature, np.diag(weights))
    grad = penalty * curvature.T @ np.diff(delta, n=2, axis=0)
    if follow_source:
        grad += frame_basis.T @ delta
    grad = (grad * weights).ravel()
    # Linearize normal approach speed plus 30 times the remaining clearance.
    # A rigid root motion cancels from a self pair's relative normal velocity.
    activity = np.zeros_like(delta)
    approach, rhs = [], []
    for i, pairs in enumerate(contacts):
        t = left[i]
        for jac, gap in pairs:
            strength = min(1., 1 - gap / .010) * (abs(jac) > 1e-6)
            end = int(np.ceil(times[i])) + 1
            activity[t:end] = np.maximum(activity[t:end], strength)
            if gap < 0 or t + 1 >= frames:
                continue
            closing = jac[limits.dofs] @ (q[t + 1, limits.cols] - q[t, limits.cols])
            gain = 30 * dt
            direction = frame_basis[t + 1] - frame_basis[t] + gain * samples[i]
            approach.append(np.outer(direction, jac).ravel())
            rhs.append(-gain * gap - closing)
    if approach:
        rows = np.vstack((rows, approach))
        lower = np.r_[lower, rhs]
    # Increase correction curvature cost only along the chains moving a close pair.
    if activity.any():
        local = activity[1:-1] * penalty * weights
        axes = np.arange(nv)
        blocks = hess.reshape(len(grad) // nv, nv, -1, nv)
        blocks[:, axes, :, axes] += np.einsum("ti,tj,tk->kij", curvature, curvature, local)
        grad += (curvature.T @ (local * np.diff(delta, n=2, axis=0))).ravel()
    if goal.size:
        hess += 1e4 * (support_jac.T @ support_jac)
        grad -= 1e4 * (support_jac.T @ goal)

    # First and second differences constrain physical joint speed and acceleration.
    for order, bound in enumerate(limits.motion_bounds(dt), 1):
        motion = np.diff(q[:, limits.cols], n=order, axis=0)
        edge, hinge = np.nonzero(abs(motion) > np.maximum(.9 * bound, bound - .1))
        if not edge.size:
            continue
        jac = 30. * _axis_rows(np.diff(frame_basis, n=order, axis=0), edge, limits.dofs[hinge], nv)
        value, limit = motion[edge, hinge], .995 * bound[hinge]
        rows = np.vstack((rows, jac, -jac))
        lower = np.r_[lower, 30. * np.r_[-limit - value, value - limit]]
    movable = rows.any(axis=1)
    if not movable.all():
        rows, lower = rows[movable], lower[movable]
    bounds = list(limits.correction_bounds(reference, dt, settings, scale=.95)) if settings else []
    if targeted and settings:
        change = np.broadcast_to(pose_change_bounds(settings, nv), delta.shape)
        bounds.insert(0, (-change, change))

    step = np.zeros_like(delta)
    coefficients = np.zeros(nvar)
    # The native solver accepts column-major matrices. Reuse them across retries.
    hess = np.asfortranarray(hess)
    matrix, upper = np.negative(rows, order="F"), -lower
    del rows
    for attempt in range(6):
        if grad.any() or (upper < 0).any():
            reduced = _reduced_step(hess, grad, matrix, upper, nv) if settings else None
            if reduced is not None:
                coefficients = reduced
            else:
                result = elastiqp.solve(hess, grad, matrix, upper, 1e4, max_iter=512)
                if not attempt and not (result.converged and np.isfinite(result.x).all()):
                    result = elastiqp.solve(hess, grad, matrix, upper, 1e4, eps_abs=1e-5, max_iter=256)
                if not result.converged or not np.isfinite(result.x).all():
                    break  # Keep the last converged step; the caller will rescan its geometry.
                coefficients = result.x
            step = frame_basis @ coefficients.reshape(-1, nv)
        if settings is None or attempt == 5:
            break

        # Add only the correction and support inequalities violated by this proposal.
        extra, rhs = [], []
        for order, (lo, hi) in enumerate(bounds, 0 if targeted else 1):
            proposed = np.diff(delta + step, n=order, axis=0)
            edge, axis = np.nonzero((proposed < lo - 1e-6) | (proposed > hi + 1e-6))
            if not edge.size:
                continue
            below = proposed[edge, axis] < lo[edge, axis]
            sign = np.where(below, 1., -1.)
            jac = _axis_rows(np.diff(frame_basis, n=order, axis=0), edge, axis, nv)
            extra.append(sign[:, None] * jac)
            limit = np.where(below, lo[edge, axis], hi[edge, axis])
            rhs.append(sign * (limit - np.diff(delta, n=order, axis=0)[edge, axis]))
        error = (support_jac @ coefficients - goal).reshape(-1, 3)
        lengths = np.linalg.norm(error, axis=1)
        for k in np.flatnonzero(lengths > .9 * settings.max_support_drift):
            direction = error[k] / lengths[k]
            extra.append((-direction @ support_jac[3*k:3*k + 3])[None])
            rhs.append([-.9 * settings.max_support_drift - direction @ goal[3*k:3*k + 3]])
        if not extra:
            break
        extra = np.concatenate(extra)
        movable = extra.any(axis=1)
        if not movable.any():
            break
        matrix = np.vstack((matrix, np.negative(extra[movable], order="F")))
        upper = np.r_[upper, -np.concatenate(rhs)[movable]]
    return step
