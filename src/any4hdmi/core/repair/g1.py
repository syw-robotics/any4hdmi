"""G1 limits and target-MJCF clearance for motion checking and repair."""
from dataclasses import dataclass

import mujoco
import numpy as np

from any4hdmi.core.model import G1_JOINT_ORDER
from any4hdmi.core.motion_config import MotionCheckConfig
from any4hdmi.core.repair.geometry import RepairGeometry
from any4hdmi.core.repair.motion import RepairSettings

# Joint speeds and mechanical-stop fits from Roto 1f715f3, assets/unitree_g1/g1_retarget.xml.
G1_SPEED = dict(zip(G1_JOINT_ORDER, [32, 20, 32, 20, 37, 37] * 2 + [32, 37, 37]
                    + [37, 37, 37, 37, 37, 22, 22] * 2, strict=True))
SELF_GAP = MotionCheckConfig.self_margin_mm / 1000
FLOOR_GAP = .0003
TOL = 1e-6
NEAR = .03  # Roto's 3 cm linearization band keeps cleared pairs in the next QP.


@dataclass(frozen=True)
class G1RepairSettings(RepairSettings):
    verification_fps: float = MotionCheckConfig.verification_fps
    transition_seconds: float = MotionCheckConfig.transition_seconds
    ik_block_stride_seconds: float = MotionCheckConfig.ik_block_stride_seconds
    refinement_padding_seconds: float = MotionCheckConfig.refinement_padding_seconds
    collision_seed_levels: int = MotionCheckConfig.collision_seed_levels
    clearance: float = FLOOR_GAP
    self_clearance: float = SELF_GAP
    correction_acceptance_scale: float = MotionCheckConfig.correction_acceptance_scale
    correction_acceleration_acceptance_scale: float = MotionCheckConfig.correction_acceptance_scale


class JointLimits:
    def __init__(self, model, *, margin, max_speed, max_acceleration):
        self.nv = model.nv
        self.margin = margin
        joints = np.flatnonzero(model.jnt_type == mujoco.mjtJoint.mjJNT_HINGE)
        self.dofs, self.cols = model.jnt_dofadr[joints], model.jnt_qposadr[joints]
        self.speed = np.array([G1_SPEED[model.joint(int(j)).name] for j in joints], dtype=float)
        for i, j in enumerate(joints):
            try:
                limit = model.numeric("velocity_limit/" + model.joint(int(j)).name).data[0]
            except KeyError:
                continue
            self.speed[i] = min(self.speed[i], limit)
        if max_speed is not None:
            np.minimum(self.speed, max_speed, out=self.speed)
        self.acceleration = np.full(len(joints), max_acceleration)
        rows, bounds = [], []
        for tendon in np.flatnonzero(model.tendon_limited):
            row = np.zeros(model.nv)
            for wrap in range(model.tendon_adr[tendon], model.tendon_adr[tendon] + model.tendon_num[tendon]):
                joint = model.wrap_objid[wrap]
                if (model.wrap_type[wrap] != mujoco.mjtWrap.mjWRAP_JOINT
                        or model.jnt_type[joint] != mujoco.mjtJoint.mjJNT_HINGE):
                    raise ValueError("G1 repair only supports limited fixed tendons over hinge joints")
                row[model.jnt_dofadr[joint]] += model.wrap_prm[wrap]
            lo, hi = model.tendon_range[tendon]
            rows.extend((row, -row))
            bounds.extend((lo, -hi))
        for side in ("left", "right"):
            pitch, roll = (model.joint(f"{side}_ankle_{axis}_joint") for axis in ("pitch", "roll"))
            if not (np.allclose(pitch.axis, [0, 1, 0]) and np.allclose(roll.axis, [1, 0, 0])
                    and np.allclose(model.qpos0[[pitch.qposadr[0], roll.qposadr[0]]], 0)):
                raise ValueError("G1 ankle axes or zero pose differ from the coupled-limit profile")
            for p, r, upper in ((.2618, .2618, .13708), (-.2618, .14967, .22846)):
                for sign in (-1, 1):
                    row = np.zeros(model.nv)
                    row[pitch.dofadr[0]], row[roll.dofadr[0]] = -p, sign * r
                    rows.append(row)
                    bounds.append(-upper)
        self.rows = np.array(rows)[:, self.dofs]
        self.row_norms = np.linalg.norm(self.rows, axis=1)
        # Scale the margin to an angular distance from each coupled limit.
        self.bounds = np.array(bounds) + margin * self.row_norms
        self.lower, self.upper = np.full(len(joints), -np.inf), np.full(len(joints), np.inf)
        limited = model.jnt_limited[joints].astype(bool)
        lo, hi = model.jnt_range[joints[limited]].T
        self.lower[limited], self.upper[limited] = lo + margin, hi - margin
        if np.any(self.lower >= self.upper):
            raise ValueError("joint_limit_margin_rad leaves an empty target joint range")
        eye = np.eye(len(joints))
        self.linear_rows = np.vstack((self.rows, eye, -eye))
        self.linear_bounds = np.r_[self.bounds, self.lower, -self.upper]

    def motion_bounds(self, dt):
        """Return limits on first and second angle differences in radians."""
        return self.speed * dt, self.acceleration * dt**2

    def derivative_conflict(self, source, dt, correction_bounds):
        """Find an empty reachable interval for a hinge's next correction velocity."""
        angles = source[:, self.cols].astype(float)
        intervals = []
        for order, ((lo, hi), physical) in enumerate(zip(correction_bounds, self.motion_bounds(dt)), 1):
            difference = np.diff(angles, n=order, axis=0)
            intervals.append((np.maximum(lo[:, self.dofs], -physical - TOL - difference),
                              np.minimum(hi[:, self.dofs], physical + TOL - difference)))
        (speed_lo, speed_hi), (accel_lo, accel_hi) = intervals
        for edge in range(len(speed_lo)):
            if edge:
                speed_lo[edge] = np.maximum(speed_lo[edge], speed_lo[edge-1] + accel_lo[edge-1])
                speed_hi[edge] = np.minimum(speed_hi[edge], speed_hi[edge-1] + accel_hi[edge-1])
            empty = np.flatnonzero(speed_lo[edge] > speed_hi[edge] + TOL)
            if empty.size:
                j = empty[0]
                return edge, self.dofs[j], speed_lo[edge, j] / dt, speed_hi[edge, j] / dt

    def metrics(self, q, dt):
        angles = q[:, self.cols].astype(float, copy=False)
        hinge_clearance = np.minimum(angles - self.lower, self.upper - angles).min()
        coupled = self.row_norms > 0
        coupled_clearance = ((angles @ self.rows[coupled].T - self.bounds[coupled]) /
                             self.row_norms[coupled]).min(initial=np.inf)
        clearance = float(min(hinge_clearance, coupled_clearance)) + self.margin
        return dict(joint_speed_rad_s=float(abs(np.diff(angles, axis=0)).max(initial=0.) / dt),
                    joint_acceleration_rad_s2=float(abs(np.diff(angles, n=2, axis=0)).max(initial=0.) / dt**2),
                    joint_limit_clearance_rad=clearance if np.isfinite(clearance) else None)

    def violations(self, q, dt):
        angles = q[:, self.cols].astype(float, copy=False)
        bad = ((angles < self.lower - TOL) | (angles > self.upper + TOL)).any(axis=1)
        bad |= (angles @ self.rows.T < self.bounds - TOL).any(axis=1)
        for order, bound in enumerate(self.motion_bounds(dt), 1):
            fast = (abs(np.diff(angles, n=order, axis=0)) > bound + TOL).any(axis=1)
            for shift in range(order + 1):
                bad[shift:shift + len(fast)] |= fast
        return bad

    def correction_bounds(self, source, dt, settings, *, scale=1., acceleration_scale=None):
        """Allow the correction needed to bring an outlying source derivative into range."""
        angles = source[:, self.cols].astype(float, copy=False)
        first_diff = np.diff(angles, axis=0)
        second_diff = np.diff(first_diff, axis=0)
        speed_bound, acceleration_bound = self.motion_bounds(dt)
        speed_offset = -np.sign(first_diff) * np.maximum(abs(first_diff) - speed_bound, 0.)
        accel_offset = -np.sign(second_diff) * np.maximum(abs(second_diff) - acceleration_bound, 0.)
        # A sharper turn needs opposite changes to the two adjacent velocities.
        speed_offset[:-1] -= .5 * accel_offset
        speed_offset[1:] += .5 * accel_offset
        if acceleration_scale is None:
            acceleration_scale = scale
        caps = (scale * settings.max_correction_speed, acceleration_scale * settings.max_correction_acceleration)
        for order, (offset, correction) in enumerate(zip((speed_offset, accel_offset), caps), 1):
            joint_offset = np.zeros((len(offset), self.nv))
            joint_offset[:, self.dofs] = offset
            cap = correction * dt**order
            yield np.minimum(joint_offset, 0.) - cap, np.maximum(joint_offset, 0.) + cap


def prepare_g1_checks(model, config):
    if (model.nq != 36 or model.jnt_type[0] != mujoco.mjtJoint.mjJNT_FREE
            or np.any(model.jnt_type[1:] != mujoco.mjtJoint.mjJNT_HINGE)
            or {model.joint(i).name for i in range(1, model.njnt)} != set(G1_JOINT_ORDER)):
        raise ValueError("Expected a floating-base, 29-hinge G1 model for motion checks")
    settings = G1RepairSettings(collision_seed_levels=config.collision_seed_levels, ground=config.ground, self_collision=config.self_collision,
                                verification_fps=config.verification_fps,
                                transition_seconds=config.transition_seconds,
                                ik_block_stride_seconds=config.ik_block_stride_seconds,
                                refinement_padding_seconds=config.refinement_padding_seconds,
                                ground_z=config.ground_z_m, clearance=config.ground_margin_mm / 1000,
                                max_root_change=config.max_root_change_m, max_joint_change=config.max_joint_change_rad,
                                self_clearance=config.self_margin_mm / 1000,
                                max_correction_speed=config.max_correction_speed,
                                max_correction_acceleration=config.max_correction_acceleration,
                                correction_acceptance_scale=config.correction_acceptance_scale,
                                correction_acceleration_acceptance_scale=(config.correction_acceleration_acceptance_scale
                                                                          or config.correction_acceptance_scale),
                                max_support_drift=config.max_support_drift_m)
    geometry = RepairGeometry(model, settings)
    limits = JointLimits(model, margin=config.joint_limit_margin_rad, max_speed=config.max_joint_speed_rad_s,
                         max_acceleration=config.max_joint_acceleration_rad_s2)
    # MuJoCo uses body margins in its broad phase and explicit pair margins.
    near = NEAR + settings.self_clearance
    for margins in (geometry.model.geom_margin, geometry.model.body_margin):
        np.maximum(margins, near / 2, out=margins)
    np.maximum(geometry.model.pair_margin, near, out=geometry.model.pair_margin)
    return geometry, limits


def pose_change_bounds(settings, nv):
    return np.r_[np.full(3, settings.max_root_change), np.full(nv - 3, settings.max_joint_change)]


def check_times(length, dt, fps):
    """Source-frame coordinates, with the same float32 time grid as the FK cache."""
    from any4hdmi.dataset.interpolation import resampled_length

    count = resampled_length(length, source_fps=1 / dt, target_fps=fps)
    training = (np.arange(count, dtype=np.float32) * ((1 / dt) / fps)).clip(0, length - 1)
    quarters = np.arange(4 * (length - 1) + 1) / 4
    return np.union1d(quarters, training), training


def sample_slice(times, start, stop):
    """Samples fully contained in the stored-frame range [start, stop)."""
    return slice(times.searchsorted(start), times.searchsorted(stop - 1, side="right"))


def sample_poses(q, times=None):
    """Interpolate at fractional source frames, using the FK cache rotation convention."""
    if times is None:
        times = np.arange(2 * len(q) - 1) / 2
    left = times.astype(int)
    right = np.ceil(times).astype(int)
    alpha = (times - left).astype(q.dtype)[:, None]
    poses = (1 - alpha) * q[left] + alpha * q[right]
    if q.dtype == np.float32:
        import torch
        from any4hdmi.dataset.interpolation import _packed_slerp_by_indices_torch

        poses[:, 3:7] = _packed_slerp_by_indices_torch(
            torch.from_numpy(q[:, 3:7]), global_left=torch.from_numpy(left),
            global_right=torch.from_numpy(right), alpha=torch.from_numpy(alpha[:, 0])).numpy()
    else:
        from any4hdmi.dataset.interpolation import slerp

        poses[:, 3:7] = slerp(times, np.arange(len(q)), q[:, 3:7])
    stored = left == right
    poses[stored] = q[left[stored]]
    return poses


def scan_target(geometry, q, times=None):
    """Floor gap, self gap and joint violation at each sample."""
    model, settings = geometry.model, geometry.settings
    poses = sample_poses(q, times)
    rows = np.empty((len(poses), 3))
    joints = geometry.limited
    angles = poses[:, model.jnt_qposadr[joints]]
    lo, hi = model.jnt_range[joints].T
    rows[:, 2] = np.maximum(lo - angles, angles - hi).max(axis=1, initial=0.)
    floor_z = settings.ground_z + settings.clearance
    # Geometry depends only on the pose. Reuse the preceding result during holds.
    repeated = np.r_[False, (poses[1:] == poses[:-1]).all(axis=1)]
    for i, pose in enumerate(poses):
        if repeated[i]:
            rows[i, :2] = rows[i - 1, :2]
            continue
        floor, gap = settings.clearance, settings.self_clearance
        if settings.self_collision:
            geometry.forward(pose)
            gap = geometry.self_gap(gap)
        elif settings.ground:
            geometry.kinematics(pose)
        if settings.ground:
            floor = geometry.lowest_height(floor_z) - settings.ground_z
        rows[i, :2] = floor, gap
    return rows


def target_violations(rows, settings):
    return np.column_stack((rows[:, 0] < settings.clearance - TOL,
                            rows[:, 1] < settings.self_clearance - TOL, rows[:, 2] > TOL))


def violations(rows, settings):
    return target_violations(rows, settings).any(axis=1)


def affected_frames(bad_samples, times):
    """Mark both stored poses beside each failing sample."""
    frames = np.zeros((int(times[-1]) + 1, *bad_samples.shape[1:]), dtype=bool)
    np.logical_or.at(frames, times.astype(int), bad_samples)
    np.logical_or.at(frames, np.ceil(times).astype(int), bad_samples)
    return frames


def near_rows(geometry, pose):
    settings = geometry.settings
    geometry.forward(pose, collision=settings.self_collision)
    # Leave rounding and linearization room above the publication margins.
    floor = geometry.ground_rows(settings.clearance + NEAR) if settings.ground else ()
    contacts = geometry.collision_rows(settings.self_clearance + NEAR) if settings.self_collision else ()
    rows = [(jac, margin + .00025 - dist)
            for margin, entries in ((settings.clearance, floor), (settings.self_clearance, contacts))
            for dist, jac in entries if dist < margin + NEAR]
    return rows, [(jac, dist - settings.self_clearance) for dist, jac in contacts
                  if dist < settings.self_clearance + .010]
