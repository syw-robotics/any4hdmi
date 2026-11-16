from __future__ import annotations

import copy

import mujoco
import numpy as np

from any4hdmi.core.grounding import _floating_base_joint, _geom_min_z, _robot_geom_ids


def lowest_point(model, data, geom: int) -> np.ndarray:
    """Support point in world -Z, including visual mesh surfaces."""
    rotation = data.geom_xmat[geom].reshape(3, 3)
    axis = rotation[2]
    size = model.geom_size[geom]
    kind = int(model.geom_type[geom])
    types = mujoco.mjtGeom
    if kind == types.mjGEOM_MESH:
        mesh = model.geom_dataid[geom]
        start, count = model.mesh_vertadr[mesh], model.mesh_vertnum[mesh]
        vertices = model.mesh_vert[start:start + count]
        local = vertices[np.argmin(vertices @ axis)]
    elif kind == types.mjGEOM_BOX:
        local = -np.sign(axis) * size
    elif kind in (types.mjGEOM_SPHERE, types.mjGEOM_CAPSULE):
        local = -size[0] * axis
        if kind == types.mjGEOM_CAPSULE:
            local[2] -= size[1] * np.sign(axis[2])
    elif kind == types.mjGEOM_CYLINDER:
        norm = np.linalg.norm(axis[:2])
        local = np.r_[-size[0] * axis[:2] / max(norm, 1e-12), -size[1] * np.sign(axis[2])]
    elif kind == types.mjGEOM_ELLIPSOID:
        local = -size**2 * axis / np.linalg.norm(size * axis)
    else:
        raise ValueError(f'Unsupported repair geometry type {kind}')
    return data.geom_xpos[geom] + rotation @ local


class RepairGeometry:
    """Independent MuJoCo state; no playback model or MjData is mutated."""

    def __init__(self, model, settings):
        self.model = copy.copy(model)
        self.settings = settings
        self.root_joint = _floating_base_joint(model)
        self.root = int(model.jnt_bodyid[self.root_joint])
        self.groups = _robot_geom_ids(model)
        self.geoms = np.concatenate(self.groups)
        self._aabb = model.geom_aabb[self.geoms]
        self._robot_only = len(self.geoms) == model.ngeom and not model.nflex and not model.npair
        # Reuse double-precision vertices across scans instead of casting each mesh per pose.
        self._mesh = {}
        vertices = model.mesh_vert.astype(float, copy=False)
        for geom in self.geoms[model.geom_type[self.geoms] == mujoco.mjtGeom.mjGEOM_MESH]:
            mesh = model.geom_dataid[geom]
            first, count = model.mesh_vertadr[mesh], model.mesh_vertnum[mesh]
            self._mesh[geom] = vertices[first:first + count]
        # MuJoCo uses geom -1 for flex contacts. Leave that index outside the robot.
        self._robot_body = np.full(model.ngeom + 1, -1, dtype=int)
        self._robot_body[self.geoms] = model.geom_bodyid[self.geoms]
        self.root_qadr = int(model.jnt_qposadr[self.root_joint])
        self.root_dadr = int(model.jnt_dofadr[self.root_joint])
        self.joints = [j for j in range(model.njnt)
                       if model.body_rootid[model.jnt_bodyid[j]] == self.root and j != self.root_joint]
        if any(int(model.jnt_type[j]) not in (mujoco.mjtJoint.mjJNT_HINGE, mujoco.mjtJoint.mjJNT_SLIDE) for j in self.joints):
            raise ValueError('Repair supports a free base with hinge/slide joints')
        self.dofs = np.array(list(range(self.root_dadr, self.root_dadr + 6)) +
                             [int(model.jnt_dofadr[j]) for j in self.joints])
        self.qadrs = np.array([int(model.jnt_qposadr[j]) for j in self.joints], dtype=int)
        self.limited = [j for j in self.joints if model.jnt_limited[j]]
        # Near contacts enter the same collision pipeline, respecting MJCF masks/excludes.
        self.model.geom_margin[:] = np.maximum(self.model.geom_margin, .005)
        self.data = mujoco.MjData(self.model)
        self.jac = np.zeros((3, model.nv))
        self._other_jac = np.empty_like(self.jac)

    def kinematics(self, qpos):
        self.data.qpos[:] = qpos
        mujoco.mj_kinematics(self.model, self.data)

    def forward(self, qpos, *, collision=True):
        self.kinematics(qpos)
        mujoco.mj_comPos(self.model, self.data)
        if collision:
            mujoco.mj_collision(self.model, self.data)

    def point_jacobian(self, point, body):
        mujoco.mj_jac(self.model, self.data, self.jac, None, point, body)
        return self.jac.copy()

    def _floor_bounds(self):
        # The lowest corner of the rotated local AABB bounds every surface point.
        axis = self.data.geom_xmat[self.geoms, 6:9]
        return self.data.geom_xpos[self.geoms, 2] + (
            axis * self._aabb[:, :3] - abs(axis) * self._aabb[:, 3:]).sum(axis=1)

    def lowest_height(self, ceiling):
        """Find the exact minimum height, capped at the clearance being checked."""
        lower = self._floor_bounds()
        nearby = lower < ceiling
        for geom, bound in zip(self.geoms[nearby], lower[nearby]):
            if bound < ceiling:
                vertices = self._mesh.get(geom)
                if vertices is None:
                    height = _geom_min_z(self.model, self.data, geom)
                else:
                    height = self.data.geom_xpos[geom, 2] + (vertices @ self.data.geom_xmat[geom, 6:9]).min()
                ceiling = min(ceiling, height)
        return ceiling

    def ground_rows(self, max_distance=None):
        if max_distance is not None:
            nearby = {}
            lower = self._floor_bounds()
            mask = lower <= self.settings.ground_z + max_distance
            for geom in self.geoms[mask]:
                body = self._robot_body[geom]
                vertices = self._mesh.get(geom)
                if vertices is None:
                    point = lowest_point(self.model, self.data, geom)
                else:
                    rotation = self.data.geom_xmat[geom].reshape(3, 3)
                    heights = vertices @ rotation[2]
                    if self.model.body_geomnum[body] == 1:
                        lowest = np.argpartition(heights, min(len(vertices) - 1, 3))[:4]
                        points = vertices[lowest] @ rotation.T + self.data.geom_xpos[geom]
                        nearby[body] = points[points[:, 2] <= self.settings.ground_z + max_distance]
                        continue
                    point = self.data.geom_xpos[geom] + rotation @ vertices[heights.argmin()]
                if point[2] <= self.settings.ground_z + max_distance:
                    nearby.setdefault(body, []).append(point)
            return [(float(point[2] - self.settings.ground_z), self.point_jacobian(point, int(body))[2])
                    for body, points in nearby.items() for point in sorted(points, key=lambda p: p[2])[:4]]
        rows = []
        for geoms in self.groups:
            points = [lowest_point(self.model, self.data, g) for g in geoms]
            index = min(range(len(points)), key=lambda i: points[i][2])
            point, geom = points[index], geoms[index]
            jac = self.point_jacobian(point, int(self.model.geom_bodyid[geom]))[2]
            rows.append((float(point[2] - self.settings.ground_z), jac))
        return rows

    def self_contact_mask(self):
        bodies = self._robot_body[self.data.contact.geom]
        a, b = bodies.T
        return (a >= 0) & (b >= 0) & (a != b)

    def self_gap(self, ceiling):
        distances = self.data.contact.dist
        if not self._robot_only:
            distances = distances[self.self_contact_mask()]
        return distances.min(initial=ceiling)

    def collision_rows(self, max_distance=np.inf):
        contacts = self.data.contact
        selected = contacts.dist < max_distance
        if not self._robot_only:
            selected &= self.self_contact_mask()
        rows = []
        for index in np.flatnonzero(selected):
            contact = contacts[index]
            a, b = contact.geom
            mujoco.mj_jac(self.model, self.data, self.jac, None, contact.pos, int(self._robot_body[a]))
            mujoco.mj_jac(self.model, self.data, self._other_jac, None, contact.pos, int(self._robot_body[b]))
            self._other_jac -= self.jac
            rows.append((float(contact.dist), contact.frame[:3] @ self._other_jac))
        return rows

    def joint_violation(self, qpos):
        return max((max(self.model.jnt_range[j, 0] - qpos[self.model.jnt_qposadr[j]],
                        qpos[self.model.jnt_qposadr[j]] - self.model.jnt_range[j, 1], 0.)
                    for j in self.limited), default=0.)
