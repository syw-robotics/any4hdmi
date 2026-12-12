# FRAX motion workflow

From the any4hdmi repository root, install the FRAX add-on into the project's uv environment.

```sh
uv pip install -e . -e ./src/any4hdmi_frax
```

The add-on installs the ElastiQP solver for trajectory optimization.
The base any4hdmi installation remains sufficient for viewing and training.

## Commands

```sh
uv run any4hdmi-frax repair output/lafan output/frax_corrected --config configs/frax_repair.json
uv run any4hdmi-view --motion output/frax_corrected
```

- **repair** accepts an any4hdmi dataset, motion subdirectory or motion NPZ. It uses the manifest's G1 MJCF and repairs self-collision, ground penetration and excessive joint motion.

Use a new output directory outside the input dataset. Repair copies a source model stored under the dataset's `model/` directory. Other local model references must remain available on the machine.

## Settings

[configs/frax_repair.json](../configs/frax_repair.json) supplies the built-in repair defaults.
Pass a custom file with `--config`, or use `--check-config` in the viewer.
Repair and the configured viewer use the input timestep for motion limits and
add clearance checks at the training frequency. The root and angular change budgets apply when reviewing a repair
against its original. The JSON groups below share defaults across both stages.
Use `window_solver` for initial-fit overrides. Older flat profiles still load.

| Group | Key | Default | Meaning |
| --- | --- | --- | --- |
| `contacts` | `self_collision` | true | Check active MJCF self contacts |
|  | `self_margin_mm` | 10.0 | Minimum separation for checked self-collision pairs, in mm |
|  | `ground` | true | Enforce clearance above a horizontal plane |
|  | `ground_z_m` | 0.0 | World Z of the plane, in metres |
|  | `ground_margin_mm` | 0.3 | Minimum height above the plane in mm |
| `joint_limits` | `joint_limit_margin_rad` | 0.01 | Repair margin inside the MJCF joint ranges and coupled limits, in radians |
|  | `max_joint_speed_rad_s` | null | Optional repair speed cap in rad/s. The G1 and MJCF speed limits also apply |
|  | `max_joint_acceleration_rad_s2` | 600.0 | Repair cap on output joint acceleration, in rad/s² |
| `windows` | `verification_fps` | 50.0 | Extra ground and self-clearance checks at the training rate in Hz. Set this to the FK cache target FPS. |
|  | `transition_seconds` | 0.30 | Padding on each side of a violation for repair and cleanup. Round up to whole frames, minimum 2. Outer repair windows that touch or overlap are merged. |
|  | `ik_block_stride_seconds` | 0.15 | Time between centers of the initial IK blocks. Round to the nearest frame, minimum 2. Each block covers up to twice this stride minus one frame. |
|  | `refinement_padding_seconds` | 0.25 | Padding on each side of residual violations during local IK refinement. Round to the nearest frame, minimum 4. Refinement blocks span up to three times this padding. |
| `corrections` | `max_root_change_m` | 0.25 | Maximum repair translation per root axis, in metres |
|  | `max_joint_change_rad` | 1.3 | Maximum angular repair per joint or root rotation axis, in radians |
|  | `max_support_drift_m` | 0.02 | Maximum drift of a stable sole sample from its target, in metres |
|  | `max_correction_speed` | 2.0 | Correction speed budget per axis, in m/s for translation or rad/s for rotation |
|  | `max_correction_acceleration` | 30.0 | Correction acceleration budget per axis, in m/s² or rad/s² |
|  | `correction_acceptance_scale` | 4.0 | Final verification multiplier for correction speed and, by default, acceleration |
|  | `correction_acceleration_acceptance_scale` | 8.0 | Optional override for the correction acceleration multiplier |
|  | `collision_seed_levels` | 3 | Number of offset magnitudes to try per direction when resolving a residual contact |

Set `self_collision` to false to skip the self-collision check. Joint limits still apply.

## Python

```python
from any4hdmi_frax import Config, repair

config = Config.load("configs/frax_repair.json")
manifest = repair("output/lafan", "output/corrected", config)
```

## FRAX trajectory repair

The repair command uses the dataset's own G1 MJCF and accepts a motion NPZ, a motion
subdirectory, or a dataset root. Give each run a new output directory.

```sh
SRC=/mnt/datasets/HumanoidMotionDataset/any4hdmi-converted/any4hdmi-g1-lafan
uv run any4hdmi-frax repair "$SRC" output/lafan_frax_repaired --config configs/frax_repair.json
```

The progress bar counts completed clips and shows elapsed time and an ETA. The CLI
processes up to eight clips concurrently, each with its own MuJoCo state. In parallel
mode the label shows the most recent result. Use `--workers 1` to see scan, window
and verification progress for an individual clip. The Python `repair` function
defaults to one worker and accepts `workers=` for batch runs.

FRAX repair uses the native ElastiQP solver used by FRAX differential IK. It blends
corrections from short overlapping blocks and refines remaining violations locally.
It fits the original joint and root poses,
smooths the correction across frames and anchors stable sole samples. Uncorrected any4hdmi clips
can go directly into this command. Support detection uses the original sole-point speeds. When a
foot penetrates the floor, its support height is evaluated after lifting that foot's lowest
surface to the configured clearance. The inferred support targets keep their original horizontal
positions and receive only that foot's required vertical correction. The solver can adjust
both joints and the floating base. It checks joint speeds and accelerations using the clip's timestep and
keeps a margin inside the target joint ranges, ankle pitch–roll limits and fixed-tendon limits.

In the source, start with [`solve_window`](../src/any4hdmi_frax/window_ik.py) for overlap blending,
violation checks and block selection. [`block_step`](../src/any4hdmi_frax/block_qp.py) builds the
quadratic objective and constraints for one block.

After joining the windows, repair finds residual correction speed and acceleration spikes
and optimizes the affected coordinates across neighboring frames. It targets the solver budgets
first, keeps two exterior frames fixed at interior seams, and checks the resulting poses for
clearance and support drift. If an input joint moves so abruptly that the physical limits and
the accepted correction budgets conflict, the report gives the joint, frame interval and
incompatible velocity bounds whenever the reachable velocity interval is empty.

The initial fit uses frames and midpoints. Refinement adds constraints at failing
quarter-frame and training samples, weighting the two adjacent poses by the sample time.
For self pairs within 10 mm of the requested gap, the QP increases smoothing on
the joints moving that pair. For separated pairs meeting the target in that band,
a soft constraint limits normal approach speed to 30 times the remaining margin in m/s
when the margin is measured in metres. Ground constraints use up to four low surface
points per body. A refinement that worsens the peak clearance deficit retries at
half, quarter and eighth steps before reverting.

A rise in link position or rotation third differences of more than 50 mm or 10 degrees
per frame cubed relative to the input triggers a smoothing retry. Candidate selection
prioritizes fewer geometry, physical and pose-budget violations, then fewer correction
budget violations, then less added link jerk.

If clearance still fails at a checked sample, repair adjusts nearby joint and root poses
together within the configured correction budgets. It keeps a local change only when the
stored-precision poses pass clearance, support, joint and temporal checks across that region.
If a contact traps the local solve, the solver tries tapered offsets in both directions
on joints that move the contact. Seed search uses twice the transition padding to
allow time to move around the obstacle. Each candidate is verified at the original timing.
`collision_seed_levels` sets the number of offset magnitudes tried per direction, starting at the joint change budget
and halving each time. Zero disables this search.
The optional `window_solver` JSON object overrides pose, support and correction budgets
and the offset search depth for the initial fit. The budgets in `corrections` govern final refinement and verification.
Both stages use the same physical joint limits and clearance targets.

By default, verification checks for at least 10 mm between active target MJCF self-contact pairs and
0.3 mm above the horizontal floor for robot geometry, to a 1 µm tolerance. Checks cover
the stored float32 frames, 25%, 50% and 75% of every interval, and the
`verification_fps` time grid aligned to the start of the clip. These discrete samples
can still miss shorter crossings. The exported timing stays unchanged. These checks measure kinematics. Torque,
impact and closed-loop balance require a tracking rollout.

The output preserves clip paths and timing. `repair_report.json` records the repaired
windows (zero-based, exclusive stop), changes to the raw input pose, peak joint speed and acceleration,
minimum joint limit clearance before and after repair, and 3D drift of stable
sole samples from their floor-corrected targets (`support_drift_m`, bounded by `max_support_drift_m`).
`foot_clearance_lift_max_m` gives each foot's largest required lift over all frames
when the input has a floor violation at a stored frame. Final verification multiplies the
solver's correction budgets by `correction_acceptance_scale`. Set
`correction_acceleration_acceptance_scale` to give acceleration its own multiplier.
The report records `exported` for each clip.
The `resampled` section gives the training rate, frame count and clearance failures at
that rate. For repaired candidates, `failed_samples` counts failing samples on the combined
grid. The existing `before` and `after` penetration counts cover only stored frames. Candidates that fail verification are saved
automatically with `outcome: needs_review` and a list of reasons. If a window solve fails, the exported clip retains
the latest available poses for that window, and the report records the solver error.
The output opens after the first candidate and grows as each clip finishes, including clips marked
`needs_review`. Completed clips stay available if the batch is interrupted. If every clip fails to produce a candidate,
repair writes the reasons to `repair_report.json` and exits with an error.

### Benchmarking repair

Run [the benchmark](../benchmarks/repair.py) with explicit motion paths, including clips
from different datasets. It uses each manifest's MJCF and timestep and the packaged
repair defaults. It writes JSON to stdout and leaves input datasets untouched.

```sh
uv run python benchmarks/repair.py --workers 1 path/to/motions/a.npz path/to/motions/b.npz > run.json
```

Use the same paths, order and worker count for comparisons. Wall time includes worker
startup and loading. Per-clip times cover repair, including verification. Peak RSS is
the worker's high-water mark in KiB on Linux. Compare output and report hashes alongside
throughput, QP calls, convergence failures and outcome counts. Inspect any changed
output numerically. Report real-motion results separately from synthetic stress cases,
especially high-rate clips with isolated joint changes.

### Invariants and limits

- When fewer than half of the axes are driven by the gradient or violated rows,
  refinement can try a smaller QP. It keeps every time coefficient of each selected
  axis. With no coupling across the Hessian partition, the other axes minimize
  their quadratic cost at zero. If the reduced solution also satisfies all omitted
  rows, restoring them adds zero slack cost. Coupling, solver failure or any missed
  constraint triggers a full solve. Final verification still checks the entire robot.
- A window can leave two frames fixed on each side of an internal seam without
  changing a first or second difference that crosses that seam. A crossing
  difference uses at most two frames on either side. A fixed split can also leave
  a violating frame frozen on every iteration. Alternating split positions lets
  the solver revisit such a frame when it is inside the next block.
- In the elastic QP, a constraint with zero step coefficients has a minimum slack
  independent of the step. Removing the row subtracts a constant from the objective
  and preserves its minimizers. When the gradient is zero and every inequality
  permits the zero step without slack, zero minimizes both the positive semidefinite
  quadratic and the nonnegative slack penalty.
- Root rotations use shortest-arc interpolation after hemisphere alignment. For normalized endpoints the squared norm of their aligned sum is
  `2 + 2 * abs(dot(q0, q1))`, so the result can always be normalized. At an exact
  180-degree relative rotation there are two shortest arcs with different midpoints.
  Flipping one endpoint's sign can select the other arc in that tie.
- A valid input file can contain an infeasible repair. If an input hinge angle is
  above `upper + max_joint_change_rad + 0.01`, for example, even the largest allowed
  change including verification tolerance leaves that angle above its permitted
  range. That clip requires review under the same limits. The regression tests
  exercise this contradiction with several clip lengths and hinge offsets.
