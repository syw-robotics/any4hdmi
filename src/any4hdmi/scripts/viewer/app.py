from __future__ import annotations

import argparse
import time
from bisect import bisect_left
from functools import wraps
from pathlib import Path
from threading import RLock

import mujoco

from any4hdmi.core.editing import export_motion_clip
from any4hdmi.core.format import MOTIONS_SUBDIR, find_dataset_root, load_manifest, load_motion
from any4hdmi.core.model import load_model
from any4hdmi.core.motion_config import MotionCheckConfig
from any4hdmi.core.repair.g1 import prepare_g1_checks
from any4hdmi.dataset.loading import resolve_input_paths
from any4hdmi.scripts.viewer.scene import create_motion_scene as _create_motion_scene
from any4hdmi.scripts.viewer.contacts import ContactHighlights
from any4hdmi.scripts.viewer.comparison import ComparisonView
from any4hdmi.scripts.viewer.issues import IssueNavigator
from any4hdmi.utils.mjcf import qpos_names_from_model


def _parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Replay and trim qpos-only any4hdmi motions with MuJoCo.")
    parser.add_argument(
        "--motion",
        required=True,
        help=(
            "One any4hdmi .npz file, dataset root, or directory within a dataset; "
            "also accepts hf://<namespace>/<repo>[@revision][/<path>] (default revision: main). "
            "Requires manifest.json in the directory or an ancestor. A file selects the "
            "initial motion. A directory under motions_subdir limits the GUI to motions "
            "in that directory (recursively), with names relative to it. A dataset root "
            "or file lists all dataset motions."
        ),
    )
    parser.add_argument(
        "--fps",
        type=float,
        default=None,
        help="Playback FPS override. Defaults to 1 / manifest.timestep.",
    )
    parser.add_argument("--start", type=int, default=0, help="Inclusive, zero-based source start frame (default: 0).")
    parser.add_argument(
        "--end", type=int, default=-1,
        help="Exclusive source end frame, capped at motion length. Any negative value means the full length.",
    )
    parser.add_argument("--stride", type=int, default=1, help="Frame stride.")
    parser.add_argument("--loop", action="store_true", help="Loop playback.")
    parser.add_argument("--port", type=int, default=8080, help="mjviser server port.")
    parser.add_argument("--compare", default=None, help="Original dataset root or motion .npz; grounded datasets auto-discover their original through the manifest.")
    parser.add_argument("--check-config", type=Path, help="G1 motion check configuration. FRAX outputs default to their recorded checks.")
    return parser.parse_args()


def _iter_frame_indices(length: int, start: int, end: int, stride: int) -> range:
    resolved_end = end if end >= 0 else length
    return range(start, min(length, resolved_end), max(1, stride))


def _apply_qpos_frame(data: mujoco.MjData, qpos_frame) -> None:
    data.qpos[:] = qpos_frame
    data.qvel[:] = 0.0


def _resolve_motion_path(motion: str) -> Path:
    return resolve_input_paths(Path.cwd(), motion)[0]


def dataset_motions(dataset_root: Path, manifest, motion_path: Path) -> list[tuple[str, Path]]:
    motions_dir = dataset_root / manifest.payload.get("motions_subdir", MOTIONS_SUBDIR)
    if motion_path.is_dir() and motion_path.resolve().is_relative_to(motions_dir.resolve()):
        motions_dir = motion_path
    motions = sorted(path for path in motions_dir.rglob("*.npz") if path.is_file())
    if not motions:
        raise FileNotFoundError(f"No motion .npz files found under {motions_dir}")
    return [(path.relative_to(motions_dir).as_posix(), path) for path in motions]


def initial_motion_label(motion_path: Path, motions: list[tuple[str, Path]]) -> str:
    if motion_path.is_dir():
        return motions[0][0]
    wanted = {motion_path.absolute(), motion_path.resolve()}
    for label, path in motions:
        if path.absolute() in wanted or path.resolve() in wanted:
            return label
    raise FileNotFoundError(f"Motion file is not part of the dataset: {motion_path}")


def _run_mjviser(
    model: mujoco.MjModel,
    data: mujoco.MjData,
    motions: list[tuple[str, Path]],
    initial_label: str,
    *,
    start: int,
    end: int,
    stride: int,
    frame_dt: float,
    loop: bool,
    port: int,
    compare: Path | None = None,
    checks=None,
) -> None:
    try:
        import viser
    except ImportError as exc:
        raise ImportError(
            "any4hdmi-view now uses mjviser for interactive playback. "
            "Install the project dependencies with `uv sync` or run through `uv run`."
        ) from exc

    motion_by_label = dict(motions)
    labels = list(motion_by_label)

    def load_clip(label):
        qpos = load_motion(motion_by_label[label])
        if qpos.shape[1] != model.nq:
            raise ValueError(f"Motion qpos width {qpos.shape[1]} does not match model.nq={model.nq}")
        frame_indices = _iter_frame_indices(len(qpos), start, end, stride)
        if not frame_indices:
            raise ValueError("No frames selected. Check --start/--end/--stride.")
        return qpos, frame_indices

    initial_clip = load_clip(initial_label)
    server = viser.ViserServer(port=port, label="any4hdmi-view")
    server.gui.configure_theme(control_width="large")
    scene = _create_motion_scene(server, model)
    scene.camera_tracking_enabled = True
    scene.create_scene_gui()
    dropdown = getattr(scene, "_camera_dropdown", None)
    if dropdown is not None:
        # Tracking resets the preset when this handle is present.
        scene._camera_dropdown = None
        dropdown.remove()
    contact_highlights = ContactHighlights(server, model, data, scene)
    comparison = ComparisonView(server, model, scene, contact_highlights, compare)

    state = {
        "label": None,
        "qpos": None,
        "frame_indices": [],
        "playback_bounds": (0, 0),
        "playing": True,
        "cursor": 0,
        "pending_source_seek": None,
        "next_time": time.monotonic(),
    }
    state_lock = RLock()

    def synchronized(callback):
        @wraps(callback)
        def call(*args, **kwargs):
            with state_lock:
                return callback(*args, **kwargs)
        return call

    def seek_source(frame: int) -> None:
        state["pending_source_seek"] = frame
        state["playing"] = False

    issues = IssueNavigator(server, model, contact_highlights, seek_source, checks=checks, synchronize=synchronized)

    with server.gui.add_folder("Motions", order=0):
        motion_dropdown = server.gui.add_dropdown("Motion", labels, initial_value=initial_label, order=0)
        prev_button = server.gui.add_button("Previous", order=1)
        next_button = server.gui.add_button("Next", order=2)

    with server.gui.add_folder("Playback", order=1):
        play_pause_button = server.gui.add_button("Start / Pause", color="green", hint="Shortcut: Space", order=0)
        status_indicator = server.gui.add_text("Status", initial_value="Playing", disabled=True, order=1)
        # viser clamps step to max - min at creation; a zero range loses step=1.
        frame_slider = server.gui.add_slider("Frame", min=0, max=1, step=1, initial_value=0, order=2)
        speed_slider = server.gui.add_slider("Speed", min=0.5, max=3.0, step=0.5, initial_value=1.0, order=3)
        source_frame = server.gui.add_number("Source frame (0-based)", initial_value=0, disabled=True, order=4)

    with server.gui.add_folder("Trim motion", order=5, expand_by_default=False):
        trim_start = server.gui.add_number("Start frame (inclusive)", initial_value=0, min=0, step=1)
        trim_end = server.gui.add_number("End frame (inclusive)", initial_value=0, min=0, step=1)
        set_start_button = server.gui.add_button("Set start to current frame")
        set_end_button = server.gui.add_button("Set end to current frame")
        preview_button = server.gui.add_button("Preview selection")
        reset_button = server.gui.add_button("Reset selection")
        output_directory = server.gui.add_text("New dataset directory", initial_value="")
        export_button = server.gui.add_button("Export clip", color="green")
        edit_status = server.gui.add_text("Edit status", initial_value="", disabled=True)

    def effective_frame_dt() -> float:
        return frame_dt / max(float(speed_slider.value), 1e-6)

    def update_indicator() -> None:
        status_indicator.value = "Playing" if state["playing"] else "Paused"

    def apply_cursor(cursor: int) -> None:
        frame_indices = state["frame_indices"]
        cursor = max(0, min(cursor, len(frame_indices) - 1))
        state["cursor"] = cursor
        frame = frame_indices[cursor]
        source_frame.value = frame
        _apply_qpos_frame(data, state["qpos"][frame])
        mujoco.mj_forward(model, data)
        with server.atomic():
            scene.update_from_mjdata(data)
            contact_highlights.update(force=True, frame=frame)
            comparison.update(frame)
        issues.set_frame(frame, *state["playback_bounds"])
        frame_slider.value = cursor

    def set_timeline(indices: range, *, playing: bool):
        state["frame_indices"] = list(indices)
        state["playback_bounds"] = (indices.start, indices.stop - 1)
        state["pending_source_seek"] = None
        state["playing"] = playing
        frame_slider.max = max(1, len(indices) - 1)
        frame_slider.disabled = len(indices) == 1
        apply_cursor(0)
        update_indicator()

    @synchronized
    def select_motion(label: str, clip=None) -> None:
        if state["label"] == label:
            return
        qpos, frame_indices = clip if clip is not None else load_clip(label)

        state["label"] = label
        motion_dropdown.label = f"Motion ({labels.index(label) + 1}/{len(labels)})"
        state["qpos"] = qpos
        timestep = load_manifest(find_dataset_root(motion_by_label[label])).timestep
        contact_highlights.load_motion(qpos, timestep)
        comparison.load(motion_by_label[label], qpos)
        issues.load(qpos, comparison.qpos, timestep)
        state["next_time"] = time.monotonic()
        trim_end.max = len(qpos) - 1
        trim_start.max = len(qpos) - 1
        trim_start.value = frame_indices[0]
        trim_end.value = frame_indices[-1]
        output_directory.value = str(Path("output/motion_edits") / Path(label).with_suffix(""))
        edit_status.value = "Select source frames; both endpoints are included."
        set_timeline(frame_indices, playing=True)

    def show_motion(label: str) -> None:
        if motion_dropdown.value != label:
            motion_dropdown.value = label
        select_motion(label)

    @motion_dropdown.on_update
    @synchronized
    def _(_) -> None:
        show_motion(str(motion_dropdown.value))

    def shift_motion(delta: int) -> None:
        index = labels.index(str(motion_dropdown.value))
        show_motion(labels[(index + delta) % len(labels)])

    prev_button.on_click(synchronized(lambda _: shift_motion(-1)))
    next_button.on_click(synchronized(lambda _: shift_motion(1)))

    @synchronized
    def toggle_playback(_) -> None:
        should_play = not state["playing"]
        if should_play and state["cursor"] >= len(state["frame_indices"]) - 1 and not loop:
            state["cursor"] = 0
        state["playing"] = should_play
        if should_play:
            state["next_time"] = time.monotonic()
        update_indicator()

    play_pause_button.on_click(toggle_playback)
    server.gui.add_command("Start / Pause", hotkey="space").on_trigger(toggle_playback)

    @frame_slider.on_update
    @synchronized
    def _(event) -> None:
        # Programmatic playback updates have no client; only user seeks pause.
        if event.client_id is None or not state["frame_indices"]:
            return
        indices = state["frame_indices"]
        seek_source(indices[max(0, min(int(event.target.value), len(indices) - 1))])
        update_indicator()

    @speed_slider.on_update
    @synchronized
    def _(_) -> None:
        if state["playing"]:
            state["next_time"] = time.monotonic()

    def selected_bounds() -> tuple[int, int]:
        first, last = int(trim_start.value), int(trim_end.value)
        if not 0 <= first <= last < len(state["qpos"]):
            raise ValueError(f"Expected 0 <= start <= end < {len(state['qpos'])}")
        return first, last

    @set_start_button.on_click
    @synchronized
    def _(_) -> None:
        trim_start.value = state["frame_indices"][state["cursor"]]

    @set_end_button.on_click
    @synchronized
    def _(_) -> None:
        trim_end.value = state["frame_indices"][state["cursor"]]

    @preview_button.on_click
    @synchronized
    def _(_) -> None:
        try:
            first, last = selected_bounds()
        except ValueError as exc:
            edit_status.value = str(exc)
            return
        set_timeline(range(first, last + 1, max(1, stride)), playing=True)
        state["next_time"] = time.monotonic() + effective_frame_dt()
        edit_status.value = f"Previewing frames {first}..{last} ({last - first + 1} source frames)."

    @reset_button.on_click
    @synchronized
    def _(_) -> None:
        trim_start.value = 0
        trim_end.value = len(state["qpos"]) - 1
        set_timeline(range(0, len(state["qpos"]), max(1, stride)), playing=False)
        edit_status.value = "Selection reset to the full motion."

    @export_button.on_click
    @synchronized
    def _(_) -> None:
        try:
            first, last = selected_bounds()
            if not output_directory.value.strip():
                raise ValueError("Enter a new dataset directory.")
            output_path = export_motion_clip(
                motion_by_label[state["label"]], Path(output_directory.value), first, last
            )
        except (OSError, ValueError) as exc:
            edit_status.value = f"Export failed: {exc}"
            return
        edit_status.value = f"Saved {last - first + 1} frames to {output_path}"

    select_motion(initial_label, initial_clip)
    del initial_clip
    print(f"[any4hdmi-view] {len(labels)} motions. Use the Motion dropdown, Previous, or Next.")
    print(f"[any4hdmi-view] mjviser server: http://localhost:{port}")
    print("[any4hdmi-view] Open the URL in a browser. Press Ctrl+C to quit.")

    while True:
        # Viser callbacks run in worker threads. A clip and its comparison,
        # indices and scan must change together between playback ticks.
        with state_lock:
            # Keep exact issue frames reachable even if --stride skipped them.
            pending_source = state["pending_source_seek"]
            if pending_source is not None:
                state["pending_source_seek"] = None
                indices = state["frame_indices"]
                cursor = bisect_left(indices, pending_source)
                if cursor == len(indices) or indices[cursor] != pending_source:
                    indices.insert(cursor, pending_source)
                frame_slider.max = max(1, len(indices) - 1)
                apply_cursor(cursor)
                update_indicator()

            if state["playing"] and time.monotonic() >= state["next_time"]:
                next_cursor = state["cursor"] + 1
                if next_cursor >= len(state["frame_indices"]):
                    if loop:
                        next_cursor = 0
                    else:
                        next_cursor = len(state["frame_indices"]) - 1
                        state["playing"] = False
                        update_indicator()
                apply_cursor(next_cursor)
                state["next_time"] = time.monotonic() + effective_frame_dt()

            with server.atomic():
                contact_highlights.update()
                comparison.update(state["frame_indices"][state["cursor"]])
            issues.advance()
        time.sleep(min(0.01, max(effective_frame_dt() / 4.0, 0.001)))


def main() -> None:
    args = _parse_args()
    motion_path = _resolve_motion_path(args.motion)
    dataset_root = find_dataset_root(motion_path)
    manifest = load_manifest(dataset_root)
    motions = dataset_motions(dataset_root, manifest, motion_path)
    initial_label = initial_motion_label(motion_path, motions)

    config = None
    if args.check_config is not None:
        config = MotionCheckConfig.load(args.check_config)
    else:
        recorded = manifest.payload.get("source", {}).get("repair")
        if isinstance(recorded, dict) and recorded.get("method") == "frax":
            config = MotionCheckConfig(**{key: value for key, value in recorded.items() if key != "method"})
    checks = None
    if config is not None:
        check_model = load_model(manifest.mjcf_path)
        if qpos_names_from_model(check_model) != manifest.payload["qpos_names"]:
            raise ValueError("Manifest qpos_names do not match the motion check model")
        checks = prepare_g1_checks(check_model, config)
    model = load_model(manifest.mjcf_path, with_floor=True)
    data = mujoco.MjData(model)
    fps = float(args.fps) if args.fps is not None else 1.0 / manifest.timestep
    _run_mjviser(
        model,
        data,
        motions,
        initial_label,
        start=args.start,
        end=args.end,
        stride=args.stride,
        frame_dt=1.0 / fps,
        loop=args.loop,
        port=args.port,
        compare=resolve_input_paths(Path.cwd(), args.compare)[0] if args.compare else None,
        checks=checks,
    )


if __name__ == "__main__":
    main()
