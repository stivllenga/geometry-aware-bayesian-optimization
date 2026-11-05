"""Export compact CSV tables from the raw BO experiment directory tree."""

from pathlib import Path
from collections import Counter
import csv
import gzip
import json
import shutil
import numpy as np

# The compact tables can be recreated from the original raw-results tree.
# The repository's published results/ directory is the default destination.
import argparse

PARSER = argparse.ArgumentParser(description="Export compact BO results from per-run HPC output")
PARSER.add_argument("--source", type=Path, required=True, help="Raw bo_isotropic_m52 directory")
PARSER.add_argument("--output", type=Path, default=Path(__file__).resolve().parents[4] / "results")
PARSER.add_argument("--compress-over-mib", type=float, default=20)
ARGS = PARSER.parse_args()
SOURCE = ARGS.source.expanduser().resolve()
OUTPUT = ARGS.output.expanduser().resolve()

REPS = ("3d_smiles", "3d_dft", "4d_smiles", "4d_dft")
SIZES = (20, 100, 300, 500, 800, 1000)
BASE = Path("by_target/homolumogap/ei/minimize")
COMPRESS_OVER_MIB = ARGS.compress_over_mib

if not (SOURCE / BASE).is_dir():
    raise FileNotFoundError(f"Source results directory not found: {SOURCE / BASE}")
OUTPUT.mkdir(parents=True, exist_ok=True)


def read_json(path):
    if not path.is_file():
        return None
    try:
        with path.open(encoding="utf-8") as f:
            return json.load(f)
    except (OSError, ValueError) as exc:
        print(f"Warning: cannot read {path}: {exc}")
        return None


def csv_value(value):
    if isinstance(value, (dict, list, tuple)):
        return json.dumps(value, sort_keys=True)
    return value


def save_table(stem, rows, first_columns):
    keys = set().union(*(row.keys() for row in rows)) if rows else set()
    fields = list(first_columns) + sorted(keys - set(first_columns))
    target = OUTPUT / f"{stem}.csv"
    with target.open("w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=fields)
        writer.writeheader()
        for row in rows:
            writer.writerow({key: csv_value(value) for key, value in row.items()})

    compressed = OUTPUT / f"{stem}.csv.gz"
    if target.stat().st_size > COMPRESS_OVER_MIB * 1024**2:
        with target.open("rb") as inp, gzip.open(compressed, "wb", compresslevel=6) as out:
            shutil.copyfileobj(inp, out)
        target.unlink()
        return compressed
    if compressed.exists():
        compressed.unlink()  # Remove stale compressed copy of this table.
    return target


summaries, histories, selections, diagnostics, configurations = [], [], [], [], []
counts = Counter()

for rep in REPS:
    for n in SIZES:
        for design in range(10):
            run = SOURCE / BASE / rep / "matern52" / f"ninit_{n:04d}" / f"design_{design:03d}"
            label = {"representation": rep, "n_initial": n, "design_id": design}
            if not run.is_dir():
                summaries.append({**label, "run_status": "missing", "reported_status": "", "history_rows": 0})
                counts["missing"] += 1
                continue

            status = read_json(run / "status.json")
            summary = read_json(run / "summary.json")
            config = read_json(run / "config.json")
            status = status if isinstance(status, dict) else {}
            summary = summary if isinstance(summary, dict) else {}
            config = config if isinstance(config, dict) else {}
            reported = str(status.get("status", ""))

            hist = []
            hfile = run / "history.csv"
            if hfile.is_file():
                try:
                    with hfile.open(newline="", encoding="utf-8") as f:
                        reader = csv.DictReader(f)
                        if reader.fieldnames:
                            hist = [r for r in reader if None not in r]
                except (OSError, UnicodeError, csv.Error) as exc:
                    print(f"Warning: cannot read {hfile}: {exc}")

            n_bo = status.get("n_bo", summary.get("n_bo"))
            last_acq = status.get("last_completed_acquisition")
            complete = (
                reported == "complete"
                and summary
                and n_bo is not None and int(n_bo) == 100
                and last_acq is not None and int(last_acq) == 100
                and len(hist) == 101
            )
            run_status = "complete" if complete else (reported if reported in ("running", "failed") else "incomplete")
            counts[run_status] += 1

            record = {
                **label, "run_status": run_status, "reported_status": reported,
                "history_rows": len(hist), "n_bo_reported": n_bo,
                "last_completed_acquisition": last_acq,
            }
            record.update({k: v for k, v in summary.items() if k not in record})
            summaries.append(record)

            for row in hist:
                histories.append({**row, **label, "run_status": run_status})

            # Includes initial molecules and every acquired molecule in sequence.
            trajectory = run / "selected_trajectory.npz"
            if not trajectory.exists():
                trajectory = run / "initial_design.npz"
            if trajectory.exists():
                try:
                    with np.load(trajectory, allow_pickle=False) as z:
                        indices = z["indices"].reshape(-1)
                        ids = z["ids"].reshape(-1) if "ids" in z.files else None
                        values = z["y"].reshape(-1) if "y" in z.files else None
                    for step, idx in enumerate(indices):
                        selections.append({
                            **label, "run_status": run_status,
                            "sequence_position": step,
                            "phase": "initial" if step < n else "bo_acquisition",
                            "acquisition_number": 0 if step < n else step - n + 1,
                            "pool_index": int(idx),
                            "molecule_id": int(ids[step]) if ids is not None else "",
                            "homolumogap": float(values[step]) if values is not None else "",
                        })
                except (OSError, KeyError, ValueError) as exc:
                    print(f"Warning: cannot read {trajectory}: {exc}")

            fit_info = read_json(run / "fit_diagnostics.json")
            if isinstance(fit_info, list):
                for row in fit_info:
                    if isinstance(row, dict):
                        diagnostics.append({**row, **label, "run_status": run_status})

            # Skip machine-specific absolute HPC paths, but keep BO settings.
            skip = {
                "project_root", "representation_file", "metadata_path",
                "initial_design_root", "output_root", "initial_training_set_source",
            }
            configurations.append({
                **label, "run_status": run_status,
                **{k: v for k, v in config.items() if k not in skip and k not in label},
            })
    print(f"Processed {rep}")

files = [
    save_table("summary_all_runs", summaries,
               ["representation", "n_initial", "design_id", "run_status", "reported_status", "history_rows"]),
    save_table("history_all_runs", histories,
               ["representation", "n_initial", "design_id", "run_status", "iteration", "simple_regret", "best_y"]),
    save_table("selected_trajectories_all_runs", selections,
               ["representation", "n_initial", "design_id", "run_status", "sequence_position", "phase", "acquisition_number", "pool_index", "molecule_id", "homolumogap"]),
    save_table("fit_diagnostics_all_runs", diagnostics,
               ["representation", "n_initial", "design_id", "run_status", "bo_state", "optimizer", "fit_time_s"]),
    save_table("run_configurations_all_runs", configurations,
               ["representation", "n_initial", "design_id", "run_status", "n_bo", "refit_every", "acquisition_batch"]),
]

readme = OUTPUT / "README.md"
readme.write_text(
    "# Compact Bayesian optimization results\n\n"
    "Isotropic Matérn-5/2 Gaussian-process BO for PCQM4Mv2 HOMO–LUMO gap minimisation. "
    "Four representations, six initial sample sizes, ten designs (240 planned runs).\n\n"
    "- `summary_all_runs`: one row per planned run, including missing and incomplete runs.\n"
    "- `history_all_runs`: available BO step histories and scalar GP hyperparameter summaries.\n"
    "- `selected_trajectories_all_runs`: ordered initial and BO-selected molecules.\n"
    "- `fit_diagnostics_all_runs`: optimiser status and fit diagnostics per refit.\n"
    "- `run_configurations_all_runs`: BO settings and software versions (HPC paths omitted).\n\n"
    "Files are plain CSV, or gzip-compressed CSV (`.csv.gz`) if larger than 20 MiB. "
    "Pandas reads either format with `pd.read_csv(path)`.\n\n"
    "Only information from existing results is exported; missing and partial runs are not fabricated. "
    "Large per-run hyperparameter checkpoint NPZ files and full original per-run files are "
    "intentionally excluded. Keep the original HPC results archived for full provenance.\n",
    encoding="utf-8",
)

print("\nCompact GitHub export:", OUTPUT)
print("Planned runs:", len(summaries), "| Status counts:", dict(counts))
for file in files + [readme]:
    print(f"  {file.name:40s} {file.stat().st_size / 1024**2:8.2f} MiB")
print("Original results were not changed.")
