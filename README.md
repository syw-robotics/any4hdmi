# any4hdmi

Convert, view, and load humanoid motion datasets in a unified MuJoCo `qpos` format.
Supports LAFAN, SONIC, and 100STYLE conversion, with local or Hugging Face dataset loading.

Each dataset contains a `manifest.json` (model reference, timestep, and joint schema)
and one `motions/**/*.npz` per clip storing `qpos`. G1 MJCF models and meshes are
bundled in [`src/any4hdmi/assets/g1/`](src/any4hdmi/assets/g1/) and loaded locally.
Existing G1 references to the bundled snapshot work offline. For another model,
set the manifest's `mjcf` to a local XML path or to
`hf://<namespace>/<repo>@<revision>/<path>.xml`. For remote models, `mjhub`
downloads and caches the repository snapshot, including its meshes.

## Install

The standalone uv environment uses Python 3.14. The base package also supports installation in existing Python 3.10+ training environments. From the repository root:

```bash
uv sync
```

To install into an existing environment, activate it and run:

```bash
uv pip install -e /path/to/any4hdmi
```

This uses the package dependency declarations rather than `uv.lock`, allowing
compatible installed packages, including PyTorch, to be reused. Install the
PyTorch build appropriate for the target environment first (CPU or its CUDA
version). Triton and cuDNN are dependencies of CUDA PyTorch builds, not direct
dependencies of any4hdmi. Avoid `uv sync` in an existing training environment:
it synchronizes packages to this repository's lockfile.

## Find a feature

| Feature | Entry point | Guide |
| --- | --- | --- |
| Convert source datasets | `any4hdmi-convert-{lafan,sonic,axellwppr}` | [Conversion pipeline](docs/pipeline.md) |
| Play, trim, compare, and inspect motions | `any4hdmi-view` | [Viewer](docs/viewer.md) |
| Optimize existing G1 motion datasets | `uv run any4hdmi-frax` | [FRAX workflow](docs/repair.md) |
| Load motions for training | `load_any4hdmi_dataset()` | [Dataset runtime](docs/dataset.md) |
| Score quality, train HME, and explore embeddings | `any4hdmi-limmt-*` | [LIMMT](src/any4hdmi/limmt/README.md) |
| Publish to Hugging Face | `any4hdmi-upload` | [Publishing](#publish-a-dataset) |

## Usage

Run these commands from the repository root. Replace the example input paths
with your own data. Append `--help` to any command to see all options.

### View a dataset

```bash
uv run any4hdmi-view --motion hf://elijahgalahad/any4hdmi-lafan
# Or open a local converted dataset:
uv run any4hdmi-view --motion output/lafan
```

Open the printed browser URL (default: `http://localhost:8080`). Select a motion,
press **Space** to pause/resume, and drag **Frame** to seek. The first hosted load
may download the motion dataset snapshot. Robot XML and meshes are already local.

### Convert source data

```bash
# LAFAN
uv run any4hdmi-convert-lafan \
  --csv-dir data/LAFAN1_Retargeting_Dataset/g1 \
  --out-dir output/lafan

# SONIC
uv run any4hdmi-convert-sonic \
  --csv-dir data/g1_sonic/complete/g1/csv \
  --out-dir output/sonic

# 100STYLE / Axellwppr
uv run any4hdmi-convert-axellwppr \
  --input data/100style.tar \
  --out-dir output/100style
```

See the [conversion guide](docs/pipeline.md) for source downloads and examples.

### Optimize G1 motion datasets

Install the optional FRAX package once from the repository root.

```bash
uv pip install -e . -e ./src/any4hdmi_frax
```

```bash
uv run any4hdmi-frax repair <path-to>/any4hdmi-g1-lafan output/lafan_frax_repaired --config configs/frax_repair.json
uv run any4hdmi-view --motion output/lafan_frax_repaired --check-config configs/frax_repair.json
```

FRAX `repair` checks the target MJCF at frames, quarter intervals and training samples
(default 50 Hz), requires 10 mm self-clearance by default, enforces joint limit margins
and bounds joint speed and acceleration. It writes per-clip timings and support drift to
`repair_report.json`. See the
[repair settings and Python API](docs/repair.md).

### Filter a dataset

Flat-ground motion filtering is maintained separately in `/mnt/any4hdmi_filter`
and has been validated on bones-seed converted to the any4hdmi format.
It is currently outside this package; see that project's `README.zh-CN.md` for usage.
Pass its exported `accepted.txt` to `load_any4hdmi_dataset(..., filenames_path=...)`
to load the accepted motions from the original dataset.

### Load in Python

```python
from pathlib import Path
from any4hdmi.dataset import load_any4hdmi_dataset

dataset = load_any4hdmi_dataset(
    root_path="hf://elijahgalahad/any4hdmi-lafan",  # Or a local dataset root.
    target_fps=50,
    base_dir=Path.cwd(),
    num_envs=1,
    full_motion=True,
)
```

See [dataset runtime](docs/dataset.md) for full/windowed loading and FK caching.

### Score quality and generate subsets with LIMMT

Run these stages in order on an existing converted dataset (here `output/amass`):

```bash
# Score physical quality and collect passing motions.
uv run any4hdmi-limmt-score \
  --input-path output/amass \
  --project-path output/amass_limmt

# Train HME on passing motions, then compute their embeddings.
uv run any4hdmi-limmt-train-hme --project-path output/amass_limmt
uv run any4hdmi-limmt-embed --project-path output/amass_limmt

# Generate subsets at the requested ratios and visualize the results.
uv run any4hdmi-limmt-gqs \
  --project-path output/amass_limmt \
  --ratios 0.04 0.08 0.16 0.32
uv run any4hdmi-limmt-visualize --project-path output/amass_limmt
```

See [LIMMT](src/any4hdmi/limmt/README.md) for GPU acceleration, training settings,
and output layout.

### Publish a dataset

```bash
uv run any4hdmi-upload output/lafan your-namespace/any4hdmi-lafan
```

## Code navigation

Start in [`src/any4hdmi/`](src/any4hdmi). Reusable motion logic lives in
`core/`; command-line entry points and browser UI live in `scripts/`.
Related modules share a feature directory:

```text
src/any4hdmi/
├── assets/g1/          # Bundled G1 XML, meshes, and source provenance
├── core/
│   ├── repair/          # motion.py: solver; geometry.py: checks; dataset.py: batch sessions
│   ├── editing.py      # Clip export
│   ├── grounding.py    # Foot penetration correction
│   ├── support.py      # Shared foot support inference
│   ├── format.py       # Manifests and motion files
│   └── model.py        # Robot models and joint schema
├── scripts/
│   ├── preprocess/     # Source converters and shared conversion helpers
│   ├── viewer/         # app.py: playback; comparison, contacts, issues, support
│   ├── ground.py       # Batch foot penetration correction
│   └── upload.py       # Hugging Face publishing
├── dataset/            # Runtime loading, full/windowed storage, FK caches
├── fk/                 # Forward kinematics runners
├── limmt/              # Physical scores, HME, embeddings, quality selection
└── utils/              # Shared dataset, MJCF, and math helpers
```

The optional [FRAX package](src/any4hdmi_frax) solves local trajectory repairs with ElastiQP.

## Documentation

- [Dataset format](docs/dataset_format.md)
- [Conversion pipeline](docs/pipeline.md)
- [Runtime loading](docs/dataset.md)
- [Viewer: trimming, diagnostics, and comparison](docs/viewer.md)
- [FRAX trajectory optimization](docs/repair.md)
- [LIMMT: quality scoring and embeddings](src/any4hdmi/limmt/README.md)
