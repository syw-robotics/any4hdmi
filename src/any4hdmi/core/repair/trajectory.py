"""Window selection, review and dataset publication for G1 trajectory repair."""
import json
import sys
from contextlib import nullcontext
from dataclasses import asdict
from multiprocessing import get_context
from pathlib import Path
from shutil import copytree
from tempfile import TemporaryDirectory
from time import perf_counter

import numpy as np
from tqdm import tqdm

from any4hdmi.core.format import (
    MOTIONS_SUBDIR, find_dataset_root, load_manifest, load_motion, save_motion, write_manifest,
)
from any4hdmi.core.model import load_model
from any4hdmi.core.grounding import DEFAULT_FOOT_BODIES, measure_foot_heights
from any4hdmi.core.repair import validate_motion
from any4hdmi.core.repair.dataset import select_motions
from any4hdmi.core.repair.derivatives import restore_clearance, smooth_derivatives
from any4hdmi.core.repair.motion import (
    correction_violations, differences, result_report, support_drift, support_errors, support_targets,
)
from any4hdmi.core.repair.g1 import (
    TOL, affected_frames, check_times, pose_change_bounds, prepare_g1_checks, sample_slice, scan_target,
    target_violations, violations,
)
from any4hdmi.utils.mjcf import qpos_names_from_model


def _link_jerk(geometry, q):
    """Per-link third differences in units of 50 mm and 10 degrees per frame cubed."""
    from scipy.spatial.transform import Rotation

    bodies = np.flatnonzero(geometry.model.body_rootid == geometry.root)
    pos = np.empty((len(q), len(bodies), 3))
    rot = np.empty((*pos.shape, 3))
    for i, pose in enumerate(q):
        geometry.kinematics(pose)
        pos[i] = geometry.data.xpos[bodies]
        rot[i] = geometry.data.xmat[bodies].reshape(-1, 3, 3)
    relative = rot[:-1].swapaxes(-1, -2) @ rot[1:]
    angular = Rotation.from_matrix(relative.reshape(-1, 3, 3)).as_rotvec().reshape(pos[1:].shape)
    return np.stack((np.linalg.norm(np.diff(pos, n=3, axis=0), axis=-1) / .05,
                     np.linalg.norm(np.diff(angular, n=2, axis=0), axis=-1) / np.deg2rad(10)))


def repair_clip(geometry, source, dt, limits, *, solve_window, on_status=None, refinement_geometry=None):
    validate_motion(geometry.model, source, dt)
    settings = geometry.settings
    times, training = check_times(len(source), dt, settings.verification_fps)
    stored = times % 1 == 0
    before = scan_target(geometry, source, times)

    def training_report(rows):
        failed = target_violations(rows[times.searchsorted(training)], settings)
        return dict(fps=settings.verification_fps, frames=len(training), ground_failures=int(failed[:, 0].sum()),
                    self_failures=int(failed[:, 1].sum()))

    bad_joints = limits.violations(source, dt)
    bad_samples = violations(before, settings)
    indices = np.flatnonzero(affected_frames(bad_samples, times) | bad_joints)
    motion_before = limits.metrics(source, dt)
    if not indices.size:
        return source, dict(outcome="unchanged", windows=[], resampled=training_report(before),
                            before_motion=motion_before, after_motion=motion_before)
    foot_lifts = {}
    if settings.ground and (before[stored, 0] < settings.clearance - TOL).any():
        heights = measure_foot_heights(geometry.model, source)
        for name, height in zip(DEFAULT_FOOT_BODIES, heights.T, strict=True):
            foot_lifts[geometry.model.body(name).id] = np.maximum(settings.ground_z + settings.clearance - height, 0.)
    anchors, available = support_targets(geometry, source, dt, None, foot_lifts=foot_lifts)
    q = source.copy()
    windows = []
    reasons = []
    radius = max(2, int(np.ceil(settings.transition_seconds / dt)))
    groups = np.split(indices, np.flatnonzero(np.diff(indices) > 2 * radius + 1) + 1)
    change = pose_change_bounds(settings, geometry.model.nv) + 1e-5
    floor_lift = settings.clearance - before[:, 0]
    max_lift = floor_lift.max()
    floor_only = not bad_joints.any() and not (before[:, 1] < settings.self_clearance - TOL).any()
    # A constant floor offset can be corrected exactly by a single rigid translation.
    if floor_only and floor_lift.min() > TOL and np.ptp(floor_lift) <= TOL and max_lift < settings.max_root_change:
        root_z = geometry.root_qadr + 2
        translated = (q[:, root_z].astype(float) + max_lift).astype(q.dtype)
        # Round up so float32 storage cannot reintroduce a floor violation.
        q[:, root_z] = np.nextafter(translated, np.float32(np.inf))
        if support_drift(geometry, q, anchors, None) <= settings.max_support_drift:
            groups = []
            windows.append(dict(start=0, stop=len(q), iterations=0))
        else:
            q[:, root_z] = source[:, root_z]
    for index, group in enumerate(groups, 1):
        if on_status:
            on_status(f"window {index}/{len(groups)}")
        start = max(0, int(group[0]) - radius)
        stop = min(len(q), int(group[-1]) + radius + 1)
        local_times = times[sample_slice(times, start, stop)] - start
        window = dict(start=start, stop=stop, iterations=0)
        try:
            q[start:stop], window["iterations"] = solve_window(
                geometry, source, start, stop, dt, limits, anchors, times=local_times)
            # Include two surrounding frames to check correction acceleration at the seams.
            neighborhood = slice(max(0, start - 2), min(len(source), stop + 2))
            reference = source[neighborhood]
            bounds = tuple(limits.correction_bounds(reference, dt, settings))
            samples = times[sample_slice(times, neighborhood.start, neighborhood.stop)] - neighborhood.start
            baseline = _link_jerk(geometry, reference) if len(reference) >= 4 else None

            def jerk(trial):
                if baseline is None:
                    return 0.
                return float((_link_jerk(geometry, trial) - baseline).max(initial=0.))

            def rank(trial, spike=None):
                # Prefer feasibility, then fewer violations, then less added link jerk.
                rows = scan_target(geometry, trial, samples)
                spatial = violations(rows, settings)
                delta = differences(geometry.model, reference, trial)
                drift = support_errors(geometry, trial, anchors, None, neighborhood.start)
                physical = limits.violations(trial, dt) | (drift > settings.max_support_drift)
                physical |= (abs(delta) > change).any(axis=1)
                correction = correction_violations(delta, bounds)
                return (int(spatial.sum() + physical.sum()), int(correction.sum()), jerk(trial) if spike is None else spike)

            current_rank = None
            spike = jerk(q[neighborhood])
            for targeted in (False, True):
                delta = differences(geometry.model, reference, q[neighborhood])
                retry = correction_violations(delta, bounds).any()
                if targeted:
                    retry |= (abs(delta) > change).any()
                    retry |= (support_errors(geometry, q[start:stop], anchors, None, start)
                              > settings.max_support_drift).any()
                else:
                    retry |= spike > 1.
                if not retry:
                    continue
                candidate, iterations = solve_window(
                    geometry, source, start, stop, dt, limits, anchors, times=local_times,
                    previous=q[start:stop], targeted=targeted)
                window["iterations"] += iterations
                if not targeted:
                    window["smoothing_retry_seconds"] = .24
                trial = q[neighborhood].copy()
                trial[start - neighborhood.start:stop - neighborhood.start] = candidate
                if np.array_equal(trial, q[neighborhood]):
                    continue
                if current_rank is None:
                    current_rank = rank(q[neighborhood], spike)
                trial_rank = rank(trial)
                if trial_rank < current_rank:
                    q[neighborhood] = trial
                    current_rank = trial_rank
        except ValueError as exc:
            reasons.append(f"Window [{start}, {stop}): {exc}")
        windows.append(window)
    if on_status:
        on_status("smooth derivatives")
    smooth_derivatives(geometry, source, q, dt, limits, anchors)
    if on_status:
        on_status("verify")
    validate_motion(geometry.model, q, dt)
    after = scan_target(geometry, q, times)
    restore_clearance(geometry, source, q, dt, limits, anchors, after, times)
    if refinement_geometry is not None:
        geometry = refinement_geometry
        settings = geometry.settings
        restore_clearance(geometry, source, q, dt, limits, anchors, after, times)
    residual = np.flatnonzero(limits.violations(q, dt))
    if residual.size:
        reasons.append(f"Residual G1 joint range, tendon, speed or acceleration violation at frame {residual[0]}")
    failed = np.flatnonzero(violations(after, settings))
    if len(failed):
        i = failed[0]
        floor, gap, joint = after[i]
        reasons.append(f"Frame {times[i]:.9g} fails target check: floor {floor * 1000:.3f} mm, "
                       f"self gap {gap * 1000:.3f} mm, joint violation {joint:.6g} rad")
    # The shared review policy measures penetration rather than positive clearance.
    def depths(rows):
        return np.column_stack((np.maximum(-rows[stored, :2], 0), rows[stored, 2]))
    acceptance_bounds = tuple(limits.correction_bounds(
        source, dt, settings, scale=settings.correction_acceptance_scale,
        acceleration_scale=settings.correction_acceleration_acceptance_scale))
    report = result_report(geometry, source, q, depths(before), depths(after), anchors,
                           available, dt, settings, None, correction_bounds=acceptance_bounds)
    if "Correction changes too rapidly" in report["reasons"]:
        conflict = limits.derivative_conflict(source, dt, acceptance_bounds)
        if conflict is not None:
            frame, dof, lower, upper = conflict
            joint = geometry.model.joint(geometry.model.dof_jntid[dof]).name
            reasons.append(f"Incompatible speed and acceleration limits for {joint} at frames {frame}–{frame+1}: "
                           f"required correction velocity >= {lower:.6g} and <= {upper:.6g} rad/s")
    report.update(windows=windows, input_bad_midpoints=int(bad_samples[times % 1 == .5].sum()),
                  resampled=training_report(after), failed_samples=len(failed),
                  correction_acceptance_scale=settings.correction_acceptance_scale,
                  correction_acceleration_acceptance_scale=settings.correction_acceleration_acceptance_scale,
                  before_motion=motion_before, after_motion=limits.metrics(q, dt),
                  foot_clearance_lift_max_m={geometry.model.body(root).name: float(lift.max())
                                             for root, lift in foot_lifts.items()})
    if reasons:
        report["reasons"] = reasons + report["reasons"]
        report["outcome"] = "needs_review"
    return q, report


def _repair_path(path, geometry, dt, limits, solve_window, refinement_geometry, on_status=None):
    started = perf_counter()
    try:
        q, report = repair_clip(geometry, load_motion(path), dt, limits,
                                solve_window=solve_window, on_status=on_status, refinement_geometry=refinement_geometry)
    except ValueError as exc:
        q, report = None, dict(outcome="needs_review", reasons=[str(exc)])
    report["elapsed_seconds"] = perf_counter() - started
    return path, q, report


def _repair_geometries(model, config):
    window_config = config.window_config()
    geometry, limits = prepare_g1_checks(model, window_config)
    refinement = prepare_g1_checks(model, config)[0] if window_config is not config else None
    return geometry, limits, refinement


def _init_worker(mjcf_path, config, dt, solve_window):
    from threadpoolctl import threadpool_limits

    global _worker_args
    threadpool_limits(limits=1, user_api="blas")
    geometry, limits, refinement = _repair_geometries(load_model(mjcf_path), config)
    _worker_args = geometry, dt, limits, solve_window, refinement


def _repair_in_worker(path):
    return _repair_path(path, *_worker_args)


def run_dataset(source, output, *, config, solve_window, workers=1):
    """Repair one motion or a dataset and publish its candidates with review results."""
    paths = select_motions(Path(source))
    workers = min(workers, len(paths))
    manifest = load_manifest(find_dataset_root(paths[0]))
    output = Path(output).expanduser().resolve()
    if output.exists() or output.is_relative_to(manifest.root):
        raise ValueError("Choose a new output directory outside the input dataset")
    model = load_model(manifest.mjcf_path)
    names = qpos_names_from_model(model)
    if names != manifest.payload["qpos_names"] or model.nq != manifest.qpos_dim:
        raise ValueError("Expected the manifest's floating-base, 29-hinge G1 model")
    geometry, limits, refinement = _repair_geometries(model, config)
    output.parent.mkdir(parents=True, exist_ok=True)
    motions = manifest.root / manifest.payload.get("motions_subdir", MOTIONS_SUBDIR)
    mjcf = manifest.mjcf
    model_relative = (mjcf.relative_to(manifest.root)
                      if isinstance(mjcf, Path) and mjcf.is_relative_to(manifest.root / "model") else None)
    provenance = dict(dataset=str(manifest.root), repair=dict(method="frax", **asdict(config)),
                      original_source=manifest.payload.get("source", {}))
    # Both directories are siblings of the output so relative MJCF references survive publication.
    with (TemporaryDirectory(prefix=f".{output.name}-", dir=output.parent) as stage_directory,
          TemporaryDirectory(prefix=f".{output.name}-", dir=output.parent) as update_directory):
        stage = Path(stage_directory)
        updates = Path(update_directory)
        reports = {}
        total = 0
        saved = 0
        published = False

        def publish(directory, destination=None):
            target_mjcf = directory / model_relative if model_relative is not None else mjcf
            if directory == stage and model_relative is not None:
                copytree(manifest.root / "model", stage / "model")
            manifest_path = write_manifest(
                directory, dataset_name=f"{manifest.dataset_name}_frax", mjcf=target_mjcf,
                timestep=manifest.timestep, qpos_names=names, num_motions=saved,
                source=provenance, total_hours=total * manifest.timestep / 3600)
            report_path = directory / "repair_report.json"
            report_path.write_text(json.dumps(dict(sorted(reports.items())), indent=2) + "\n")
            if directory == stage:
                stage.rename(output)
            else:
                # Make the clip visible only after its archive and metadata have been written.
                if destination is not None:
                    (updates / "motion.npz").replace(destination)
                report_path.replace(output / report_path.name)
                manifest_path.replace(output / manifest_path.name)

        with (tqdm(total=len(paths), desc="FRAX", unit="clip", miniters=1, dynamic_ncols=True) as progress,
              get_context("spawn").Pool(workers, _init_worker, (manifest.mjcf_path, config, manifest.timestep,
                                                                solve_window)) if workers > 1 else nullcontext() as pool):
            def sequential_results():
                for path in paths:
                    progress.set_description_str(f"FRAX {path.relative_to(motions)}", refresh=False)
                    progress.set_postfix_str("scan")
                    yield _repair_path(path, geometry, manifest.timestep, limits, solve_window, refinement,
                                       progress.set_postfix_str)

            if pool:
                # Start larger archives early so a long clip is less likely to hold up the batch.
                queued = sorted(paths, key=lambda path: path.stat().st_size, reverse=True)
                results = pool.imap_unordered(_repair_in_worker, queued)
                progress.set_postfix_str(f"{workers} workers")
            else:
                results = sequential_results()
            for path, q, report in results:
                rel = str(path.relative_to(motions))
                if pool:
                    progress.set_description_str(f"FRAX {rel}", refresh=False)
                reports[rel] = report
                destination = None
                if q is not None:
                    if published:
                        destination = output / MOTIONS_SUBDIR / rel
                        destination.parent.mkdir(parents=True, exist_ok=True)
                        save_motion(updates / "motion.npz", q)
                    else:
                        save_motion(stage / MOTIONS_SUBDIR / rel, q)
                    total += len(q)
                    saved += 1
                report["exported"] = q is not None
                if q is None:
                    progress.write(f"{rel}: {', '.join(report['reasons'])}", file=sys.stderr)
                if saved:
                    publish(updates if published else stage, destination)
                    published = True
                progress.update()
        if not saved:
            report_path = stage / "repair_report.json"
            report_path.write_text(json.dumps(dict(sorted(reports.items())), indent=2) + "\n")
            stage.rename(output)
            raise ValueError(f"No selected clips could be exported. See {output / report_path.name}")
    return output / "manifest.json"
