#!/usr/bin/env python3

import argparse
import copy
import json
import os
import platform
import shutil
import time
import traceback
import warnings
from pathlib import Path

import botorch
import gpytorch
import numpy as np
import pandas as pd
import scipy
import sklearn
import torch

from botorch.acquisition.analytic import LogExpectedImprovement
from botorch.models import SingleTaskGP
from botorch.optim.fit import fit_gpytorch_mll_scipy, fit_gpytorch_mll_torch
from gpytorch.constraints import Interval
from gpytorch.kernels import MaternKernel, RBFKernel, ScaleKernel
from gpytorch.likelihoods import GaussianLikelihood
from gpytorch.mlls import ExactMarginalLogLikelihood


# Input paths

# By default, read inputs and write results relative to the repository root.
DEFAULT_PROJECT_ROOT = Path(__file__).resolve().parents[2]


def build_representation_files(rep_root):
    return {
        name: rep_root / f"{name}_benchmark.npz"
        for name in ("3d_smiles", "3d_dft", "4d_smiles", "4d_dft")
    }


# GP settings

TORCH_DTYPE = torch.double

LENGTHSCALE_LOWER = 1.0e-4
LENGTHSCALE_UPPER = 1.0e4
OUTPUTSCALE_LOWER = 1.0e-6
OUTPUTSCALE_UPPER = 1.0e4
NOISE_LOWER = 1.0e-8
NOISE_UPPER = 10.0

CHOLESKY_JITTER = 1.0e-6

# Limit the work per refit; later fits start from the previous GP state.
SCIPY_MAXITER = 100
TORCH_STEP_LIMIT = 100


# Output helpers

def save_json_atomic(path, data):
    path = Path(path)
    tmp = Path(str(path) + ".tmp")
    with open(tmp, "w") as handle:
        json.dump(data, handle, indent=4)
    os.replace(tmp, path)


def save_npz_atomic(path, **arrays):
    path = Path(path)
    tmp = Path(str(path) + ".tmp.npz")
    np.savez_compressed(tmp, **arrays)
    os.replace(tmp, path)


def save_dataframe_atomic(path, dataframe):
    path = Path(path)
    tmp = Path(str(path) + ".tmp")
    dataframe.to_csv(tmp, index=False)
    os.replace(tmp, path)


# Input data

def load_representation(name, rep_files):
    path = rep_files[name]

    if not path.exists():
        raise FileNotFoundError(f"Representation missing: {path}")

    data = np.load(path, allow_pickle=False)

    if "X" not in data.files or "ids" not in data.files:
        raise RuntimeError(f"{path} must contain 'X' and 'ids'.")

    X = data["X"].astype(np.float64, copy=False)
    ids = data["ids"].astype(np.int64, copy=False)

    if X.ndim != 2:
        raise RuntimeError(f"{name}: X must be 2D, received {X.shape}.")
    if X.shape[0] != len(ids):
        raise RuntimeError(f"{name}: X/ID length mismatch.")
    if len(np.unique(ids)) != len(ids):
        raise RuntimeError(f"{name}: duplicate molecule IDs detected.")
    if not np.isfinite(X).all():
        raise RuntimeError(f"{name}: representation contains NaN/Inf.")

    return X, ids


# Gaussian process

def make_kernel(kernel_name, n_dimensions):
    ls_constraint = Interval(LENGTHSCALE_LOWER, LENGTHSCALE_UPPER)
    os_constraint = Interval(OUTPUTSCALE_LOWER, OUTPUTSCALE_UPPER)

    if kernel_name == "rbf":
        base_kernel = RBFKernel(
            lengthscale_constraint=ls_constraint,
        )
    elif kernel_name == "matern32":
        base_kernel = MaternKernel(
            nu=1.5,
            lengthscale_constraint=ls_constraint,
        )
    elif kernel_name == "matern52":
        base_kernel = MaternKernel(
            nu=2.5,
            lengthscale_constraint=ls_constraint,
        )
    else:
        raise ValueError(f"Unknown kernel: {kernel_name}")

    return ScaleKernel(
        base_kernel,
        outputscale_constraint=os_constraint,
    )


def build_gp(X_train, Y_train, kernel_name):
    """Use the target scaling fixed by the initial observations."""
    kernel = make_kernel(kernel_name, X_train.shape[1])

    likelihood = GaussianLikelihood(
        noise_constraint=Interval(NOISE_LOWER, NOISE_UPPER)
    )

    model = SingleTaskGP(
        train_X=X_train,
        train_Y=Y_train,
        covar_module=kernel,
        likelihood=likelihood,
        outcome_transform=None,
    )

    mll = ExactMarginalLogLikelihood(model.likelihood, model)
    return model, mll


def initialize_isotropic_gp(model, n_dimensions, lengthscale_factor=1.0):
    """Set the initial shared length scale on the sqrt(d) distance scale."""
    initial_lengthscale = (
        float(lengthscale_factor) * np.sqrt(float(n_dimensions))
    )

    initial_lengthscale = float(
        np.clip(
            initial_lengthscale,
            LENGTHSCALE_LOWER + 1.0e-8,
            LENGTHSCALE_UPPER - 1.0e-8,
        )
    )

    model.covar_module.base_kernel.lengthscale = initial_lengthscale
    model.covar_module.outputscale = 1.0

    # The noise level is fitted, not fixed at this value.
    model.likelihood.noise = max(NOISE_LOWER * 10.0, 1.0e-4)

    model.mean_module.constant = 0.0


# Model fitting

def validate_model_and_mll(model, mll):
    """Check finite parameters and evaluate the exact training MLL."""
    model.train()
    model.likelihood.train()

    for name, parameter in model.named_parameters():
        if not torch.isfinite(parameter).all():
            raise RuntimeError(f"Non-finite GP parameter: {name}")

    with torch.no_grad():
        with gpytorch.settings.cholesky_jitter(CHOLESKY_JITTER):
            output = model(model.train_inputs[0])
            value = mll(output, model.train_targets)

    if not torch.isfinite(value).all():
        raise RuntimeError("Training MLL is NaN/Inf.")

    value = float(value.detach().cpu())
    model.eval()
    model.likelihood.eval()
    return value


def fit_model_robust(model, mll):
    """Refit the GP, falling back to Adam or the previous valid state."""
    start_time = time.perf_counter()
    warm_state = copy.deepcopy(model.state_dict())

    diagnostics = {
        "optimizer": None,
        "scipy_success": False,
        "torch_success": False,
        "used_warm_start_fallback": False,
        "scipy_error": None,
        "torch_error": None,
        "warnings": [],
        "scipy_maxiter": SCIPY_MAXITER,
        "torch_step_limit": TORCH_STEP_LIMIT,
    }

    # SciPy L-BFGS-B
    model.load_state_dict(warm_state, strict=True)
    model.train()
    model.likelihood.train()

    try:
        with warnings.catch_warnings(record=True) as caught:
            warnings.simplefilter("always")
            with gpytorch.settings.cholesky_jitter(CHOLESKY_JITTER):
                result = fit_gpytorch_mll_scipy(
                    mll,
                    options={"maxiter": SCIPY_MAXITER},
                )
            diagnostics["warnings"].extend(str(w.message) for w in caught)

        fitted_mll = validate_model_and_mll(model, mll)
        diagnostics["optimizer"] = "scipy_lbfgsb"
        diagnostics["scipy_success"] = True
        diagnostics["fitted_mll"] = fitted_mll
        diagnostics["scipy_status"] = str(getattr(result, "status", "unknown"))
        diagnostics["scipy_message"] = str(getattr(result, "message", ""))

        return time.perf_counter() - start_time, diagnostics

    except Exception as exc:
        diagnostics["scipy_error"] = f"{type(exc).__name__}: {exc}"
        print(f"WARNING: SciPy GP refit failed: {diagnostics['scipy_error']}")

    # Try Adam if SciPy fails.
    model.load_state_dict(warm_state, strict=True)
    model.train()
    model.likelihood.train()

    try:
        with warnings.catch_warnings(record=True) as caught:
            warnings.simplefilter("always")
            with gpytorch.settings.cholesky_jitter(CHOLESKY_JITTER):
                result = fit_gpytorch_mll_torch(
                    mll,
                    step_limit=TORCH_STEP_LIMIT,
                )
            diagnostics["warnings"].extend(str(w.message) for w in caught)

        fitted_mll = validate_model_and_mll(model, mll)
        diagnostics["optimizer"] = "torch_adam"
        diagnostics["torch_success"] = True
        diagnostics["fitted_mll"] = fitted_mll
        diagnostics["torch_status"] = str(getattr(result, "status", "unknown"))
        diagnostics["torch_message"] = str(getattr(result, "message", ""))

        return time.perf_counter() - start_time, diagnostics

    except Exception as exc:
        diagnostics["torch_error"] = f"{type(exc).__name__}: {exc}"
        print(f"WARNING: Torch GP refit failed: {diagnostics['torch_error']}")

    # Keep the last valid parameters if neither fit succeeds.
    model.load_state_dict(warm_state, strict=True)
    fallback_mll = validate_model_and_mll(model, mll)
    diagnostics["optimizer"] = "warm_start_fallback"
    diagnostics["used_warm_start_fallback"] = True
    diagnostics["fitted_mll"] = fallback_mll

    print("WARNING: both optimizers failed; using validated warm-start GP.")
    return time.perf_counter() - start_time, diagnostics



def fit_initial_multistart(model, mll, n_dimensions):
    """Fit the initial GP from three length-scale starting points."""
    factors = (0.5, 1.0, 2.0)

    original_state = copy.deepcopy(model.state_dict())

    best_state = None
    best_info = None
    best_mll = -np.inf
    best_factor = None
    total_time = 0.0

    for factor in factors:
        model.load_state_dict(original_state, strict=True)

        initialize_isotropic_gp(
            model,
            n_dimensions=n_dimensions,
            lengthscale_factor=factor,
        )

        fit_time, info = fit_model_robust(model, mll)
        total_time += fit_time

        value = float(info["fitted_mll"])

        if np.isfinite(value) and value > best_mll:
            best_mll = value
            best_state = copy.deepcopy(model.state_dict())
            best_info = copy.deepcopy(info)
            best_factor = float(factor)

    if best_state is None:
        raise RuntimeError("All isotropic initial GP fits failed.")

    model.load_state_dict(best_state, strict=True)
    validate_model_and_mll(model, mll)

    best_info["initial_multistart"] = True
    best_info["lengthscale_start_factors"] = list(factors)
    best_info["selected_start_factor"] = best_factor

    return total_time, best_info


def extract_hyperparameters(model):
    lengthscale = (
        model.covar_module.base_kernel.lengthscale.detach().cpu().numpy().reshape(-1)
    )
    outputscale = float(model.covar_module.outputscale.detach().cpu())
    noise = float(model.likelihood.noise.detach().cpu())
    mean_constant = float(model.mean_module.constant.detach().cpu().reshape(-1)[0])
    return lengthscale, outputscale, noise, mean_constant


# Prediction and acquisition

@torch.no_grad()
def predict_one(model, x_row):
    model.eval()
    model.likelihood.eval()
    X = torch.as_tensor(x_row[None, :], dtype=TORCH_DTYPE)
    posterior = model.posterior(X, observation_noise=False)
    mean = float(posterior.mean.squeeze().cpu())
    std = float(posterior.variance.clamp_min(1.0e-12).sqrt().squeeze().cpu())
    return mean, std


@torch.no_grad()
def select_next_logei(
    model,
    X_scaled,
    candidate_indices,
    best_f,
    batch_size,
    maximize,
    rng,
):
    """Find the highest LogEI among unobserved molecules.

    Choose randomly but reproducibly when multiple molecules share the top value.
    """
    model.eval()
    model.likelihood.eval()

    acquisition = LogExpectedImprovement(
        model=model,
        best_f=best_f,
        maximize=maximize,
    )

    best_value = -np.inf
    tied_best_indices = []

    for start in range(0, len(candidate_indices), batch_size):
        end = min(start + batch_size, len(candidate_indices))
        chunk_indices = candidate_indices[start:end]

        X_chunk = torch.as_tensor(
            X_scaled[chunk_indices],
            dtype=TORCH_DTYPE,
        ).unsqueeze(-2)

        values = acquisition(X_chunk).detach().cpu().numpy().reshape(-1)

        if not np.isfinite(values).any():
            continue

        local_max = float(np.nanmax(values))
        local_positions = np.flatnonzero(
            np.isclose(values, local_max, rtol=1.0e-12, atol=1.0e-14)
        )
        local_candidates = [int(chunk_indices[p]) for p in local_positions]

        if local_max > best_value and not np.isclose(
            local_max, best_value, rtol=1.0e-12, atol=1.0e-14
        ):
            best_value = local_max
            tied_best_indices = local_candidates
        elif np.isclose(local_max, best_value, rtol=1.0e-12, atol=1.0e-14):
            tied_best_indices.extend(local_candidates)

    if not tied_best_indices:
        raise RuntimeError("LogEI produced no finite candidate values.")

    selected_index = int(rng.choice(np.asarray(tied_best_indices, dtype=np.int64)))
    return selected_index, best_value, len(tied_best_indices)


# Objective and regret

def get_global_optimum(y, ids, direction):
    if direction == "maximize":
        index = int(np.argmax(y))
    elif direction == "minimize":
        index = int(np.argmin(y))
    else:
        raise ValueError(f"Unknown direction: {direction}")

    return index, int(ids[index]), float(y[index])


def get_current_best(indices, y, ids, direction):
    observed_y = y[indices]
    if direction == "maximize":
        position = int(np.argmax(observed_y))
    else:
        position = int(np.argmin(observed_y))

    index = int(indices[position])
    return index, int(ids[index]), float(y[index])


def calculate_simple_regret(best_y, optimum_y, direction):
    if direction == "maximize":
        value = optimum_y - best_y
    else:
        value = best_y - optimum_y

    if abs(value) < 1.0e-12:
        value = 0.0
    if value < -1.0e-12:
        raise RuntimeError(
            f"Negative simple regret ({value}) indicates inconsistent direction logic."
        )
    return float(max(value, 0.0))


# Run a BO trajectory

def main():
    parser = argparse.ArgumentParser(
        description="Sequential PCQM4Mv2 Bayesian optimization using prepared molecular representations and initial designs."
    )

    parser.add_argument(
        "--representation",
        choices=["3d_smiles", "3d_dft", "4d_smiles", "4d_dft"],
        required=True,
    )
    parser.add_argument(
        "--kernel",
        choices=["matern52"],
        default="matern52",
    )
    parser.add_argument(
        "--direction",
        choices=["minimize"],
        default="minimize",
    )
    parser.add_argument("--n-initial", type=int, required=True)
    parser.add_argument("--design-id", type=int, required=True)
    parser.add_argument("--n-bo", type=int, default=100)
    parser.add_argument("--refit-every", type=int, default=1)
    parser.add_argument("--target", type=str, default="homolumogap")
    parser.add_argument("--acquisition-batch", type=int, default=500)
    parser.add_argument(
        "--project-root", type=Path,
        default=Path(os.environ.get("GEOMETRY_DISCOVERY_ROOT", DEFAULT_PROJECT_ROOT)),
        help="Repository root containing data/ and results/ (default: inferred from this script).",
    )
    parser.add_argument(
        "--representations-root", type=Path, default=None,
        help="Directory of *_benchmark.npz files (default: PROJECT_ROOT/data/representations).",
    )
    parser.add_argument(
        "--metadata-path", type=Path, default=None,
        help="CSV containing pool_index and the target (default: PROJECT_ROOT/data/processed/pcqm4mv2_benchmark_final.csv).",
    )
    parser.add_argument(
        "--initial-design-root", type=Path, default=None,
        help="Directory containing ninit_NNNN/design_DDD.npz (default: PROJECT_ROOT/data/initial_designs).",
    )
    parser.add_argument(
        "--output-root", type=Path, default=None,
        help="Raw BO output root (default: PROJECT_ROOT/results/bo_isotropic_m52).",
    )
    parser.add_argument(
        "--overwrite", action="store_true",
        help="Delete this run's existing output directory and restart from initial observations; does not resume.",
    )

    args = parser.parse_args()

    project_root = args.project_root.expanduser().resolve()
    rep_root = (
        args.representations_root or project_root / "data" / "representations"
    ).expanduser().resolve()
    metadata_path = (
        args.metadata_path or project_root / "data" / "processed" / "pcqm4mv2_benchmark_final.csv"
    ).expanduser().resolve()
    initial_design_root = (
        args.initial_design_root or project_root / "data" / "initial_designs"
    ).expanduser().resolve()
    bo_results_root = (
        args.output_root or project_root / "results" / "bo_isotropic_m52"
    ).expanduser().resolve()
    rep_files = build_representation_files(rep_root)

    if args.n_initial <= 0:
        raise ValueError("n-initial must be positive.")
    if args.design_id < 0:
        raise ValueError("design-id must be >= 0.")
    if args.n_bo <= 0:
        raise ValueError("n-bo must be positive.")
    if args.refit_every <= 0:
        raise ValueError("refit-every must be positive.")
    if args.acquisition_batch <= 0:
        raise ValueError("acquisition-batch must be positive.")

    np.random.seed(args.design_id)
    torch.manual_seed(args.design_id)
    torch.set_default_dtype(TORCH_DTYPE)
    tie_rng = np.random.default_rng(1_000_003 + args.design_id)

    # All four representations share the same initial molecules.
    training_file = (
        initial_design_root
        / f"ninit_{args.n_initial:04d}"
        / f"design_{args.design_id:03d}.npz"
    )
    if not training_file.is_file():
        raise FileNotFoundError(
            f"Initial design missing: {training_file}. "
            "Expected data/initial_designs/ninit_NNNN/design_DDD.npz."
        )

    # Output directory for this configuration.
    run_directory = (
        bo_results_root
        / "by_target"
        / args.target
        / "ei"
        / args.direction
        / args.representation
        / args.kernel
        / f"ninit_{args.n_initial:04d}"
        / f"design_{args.design_id:03d}"
    )
    # Partial runs cannot be resumed; do not reuse a non-empty output folder.
    if run_directory.exists() and any(run_directory.iterdir()):
        if not args.overwrite:
            raise FileExistsError(
                f"BO output directory is not empty: {run_directory}; "
                "move it aside or pass --overwrite to delete and restart this run."
            )
        print(f"WARNING: --overwrite deletes all previous files in {run_directory}")
        shutil.rmtree(run_directory)

    hyperparameter_directory = run_directory / "hyperparameters"
    run_directory.mkdir(parents=True, exist_ok=True)
    hyperparameter_directory.mkdir(parents=True, exist_ok=True)

    # Load descriptors and target values in the same molecule order.
    X_raw, ids = load_representation(args.representation, rep_files)
    n_total = len(ids)

    if not metadata_path.is_file():
        raise FileNotFoundError(f"Molecular metadata CSV not found: {metadata_path}")
    metadata = pd.read_csv(metadata_path)
    if "pool_index" not in metadata.columns:
        raise RuntimeError("Metadata does not contain 'pool_index'.")
    if args.target not in metadata.columns:
        raise RuntimeError(f"Metadata does not contain target '{args.target}'.")

    metadata = metadata.sort_values("pool_index").reset_index(drop=True)
    metadata_ids = metadata["pool_index"].to_numpy(dtype=np.int64)

    if not np.array_equal(ids, metadata_ids):
        raise RuntimeError("Representation IDs and metadata IDs are not aligned.")

    y = metadata[args.target].to_numpy(dtype=np.float64)
    if not np.isfinite(y).all():
        raise RuntimeError("Target contains NaN/Inf.")

    if args.n_initial + args.n_bo > n_total:
        raise RuntimeError("Initial observations + BO budget exceed the dataset size.")

    # The saved indices refer to rows of the final 9,969-molecule pool.
    with np.load(training_file, allow_pickle=False) as initial_data:
        if "indices" not in initial_data.files:
            raise RuntimeError(f"{training_file} does not contain 'indices'.")
        initial_indices = initial_data["indices"].astype(np.int64).reshape(-1)
        saved_ids = (
            initial_data["ids"].astype(np.int64).reshape(-1)
            if "ids" in initial_data.files else None
        )
        saved_y = (
            initial_data["y"].astype(np.float64).reshape(-1)
            if "y" in initial_data.files else None
        )

    if len(initial_indices) != args.n_initial:
        raise RuntimeError(
            f"Initial-set size mismatch: expected {args.n_initial}, "
            f"found {len(initial_indices)}."
        )
    if len(np.unique(initial_indices)) != len(initial_indices):
        raise RuntimeError("Initial training set contains duplicate dataset indices.")
    if initial_indices.min() < 0 or initial_indices.max() >= n_total:
        raise RuntimeError("Initial training set contains an invalid dataset index.")
    if saved_ids is not None and not np.array_equal(saved_ids, ids[initial_indices]):
        raise RuntimeError("Initial-design IDs do not match the benchmark pool.")
    if saved_y is not None and not np.allclose(
        saved_y, y[initial_indices], rtol=0.0, atol=1e-6
    ):
        raise RuntimeError("Initial-design targets do not match benchmark metadata.")

    selected_indices = list(initial_indices)

    # Scale the descriptor pool once, without using target values. The same
    # scaling is used throughout the trajectory.
    x_min_full = np.min(X_raw, axis=0)
    x_max_full = np.max(X_raw, axis=0)
    x_range_full = x_max_full - x_min_full

    active_features = np.flatnonzero(
        np.isfinite(x_range_full) & (x_range_full > 0.0)
    ).astype(np.int64)

    if len(active_features) == 0:
        raise RuntimeError("No non-constant representation features found.")

    X_active = X_raw[:, active_features]
    active_dimension = X_active.shape[1]

    x_min = x_min_full[active_features]
    x_range = x_range_full[active_features]

    if np.any(~np.isfinite(x_min)) or np.any(~np.isfinite(x_range)):
        raise RuntimeError("Candidate-pool X scaling contains NaN/Inf.")
    if np.any(x_range <= 0.0):
        raise RuntimeError("Active feature has non-positive range.")

    X_scaled = (X_active - x_min) / x_range

    # Target scaling comes from the initial set and stays fixed.
    y_initial = y[initial_indices]

    y_mean = float(np.mean(y_initial))
    y_std = float(np.std(y_initial, ddof=0))

    if not np.isfinite(y_mean) or not np.isfinite(y_std) or y_std <= 0.0:
        raise RuntimeError("Initial-observation y scaler is invalid.")

    y_scaled_all = (y - y_mean) / y_std

    if not np.isfinite(X_scaled).all():
        raise RuntimeError("Scaled X contains NaN/Inf.")
    if not np.isfinite(y_scaled_all).all():
        raise RuntimeError("Scaled y contains NaN/Inf.")

    # Reference optimum within the candidate pool.
    optimum_index, optimum_id, optimum_y = get_global_optimum(
        y,
        ids,
        args.direction,
    )

    # Refit at steps 0, refit_every, 2*refit_every, ...
    planned_refit_states = list(range(0, args.n_bo, args.refit_every))

    config = {
        "representation": args.representation,
        "kernel": args.kernel,
        "target": args.target,
        "direction": args.direction,
        "project_root": str(project_root),
        "representation_file": str(rep_files[args.representation]),
        "metadata_path": str(metadata_path),
        "initial_design_root": str(initial_design_root),
        "output_root": str(bo_results_root),
        "n_initial": int(args.n_initial),
        "n_bo": int(args.n_bo),
        "refit_every": int(args.refit_every),
        "planned_refit_states": planned_refit_states,
        "design_id": int(args.design_id),
        "active_dimension": int(active_dimension),
        "acquisition": "LogExpectedImprovement",
        "candidate_space": "all_currently_unobserved_PCQM4",
        "acquisition_batch": int(args.acquisition_batch),
        "initial_training_set_source": str(training_file),
        "initial_hyperparameter_source": "none; isotropic GP fit at BO state 0",
        "x_scaling_source": "full candidate pool min-max; target-free",
        "y_scaling_source": "initial observed targets only",
        "x_scaling_policy": "full_candidate_pool_minmax_frozen",
        "y_scaling_policy": "initial_observations_standardization_frozen",
        "botorch_outcome_transform": None,
        "hyperparameter_policy": (
            "warm-start; refit at BO states 0, refit_every, 2*refit_every, ...; "
            "reuse fitted hyperparameters between refits"
        ),
        "refit_optimizer_primary": "direct_scipy_L-BFGS-B",
        "scipy_maxiter": SCIPY_MAXITER,
        "refit_optimizer_fallback": "torch_Adam",
        "torch_step_limit": TORCH_STEP_LIMIT,
        "final_optimizer_fallback": "validated_previous_hyperparameters",
        "ard": False,
        "kernel_parameterization": "isotropic_single_lengthscale",
        "global_optimum_index": int(optimum_index),
        "global_optimum_id": int(optimum_id),
        "global_optimum": float(optimum_y),
        "python_version": platform.python_version(),
        "numpy_version": np.__version__,
        "scipy_version": scipy.__version__,
        "sklearn_version": sklearn.__version__,
        "torch_version": torch.__version__,
        "gpytorch_version": gpytorch.__version__,
        "botorch_version": botorch.__version__,
    }
    save_json_atomic(run_directory / "config.json", config)

    save_npz_atomic(
        run_directory / "initial_design.npz",
        indices=initial_indices,
        ids=ids[initial_indices],
        y=y[initial_indices].astype(np.float64),
    )

    # Write status before fitting so interrupted jobs are not marked complete.
    save_json_atomic(
        run_directory / "status.json",
        {
            "status": "running",
            "last_completed_acquisition": 0,
            "n_initial": int(args.n_initial),
            "n_bo": int(args.n_bo),
            "refit_every": int(args.refit_every),
            "n_observed": int(len(initial_indices)),
            "representation": args.representation,
            "kernel": args.kernel,
            "direction": args.direction,
        },
    )

    print()
    print("PCQM4Mv2 BO: matched initial designs")
    print("-" * 58)
    print(f"Representation : {args.representation}")
    print(f"Kernel         : {args.kernel}")
    print(f"Target         : {args.target}")
    print(f"Direction      : {args.direction}")
    print(f"N initial      : {args.n_initial}")
    print(f"Design ID      : {args.design_id:03d}")
    print(f"BO acquisitions: {args.n_bo}")
    print(f"Refit every    : {args.refit_every} acquisitions")
    print(f"Refit states   : {planned_refit_states}")
    print(f"Active D       : {active_dimension}")
    print(f"Global optimum : {optimum_y:.8f}")
    print(f"Global opt ID  : {optimum_id}")
    print(f"Results        : {run_directory}")
    print("=" * 78)

    history = []
    fit_diagnostics = []
    all_indices = np.arange(n_total, dtype=np.int64)
    maximize = args.direction == "maximize"

    previous_state = None
    current_hp_summary = None

    # Sequential BO acquisitions.
    for bo_step in range(args.n_bo):
        iteration_start = time.perf_counter()

        current_indices = np.asarray(selected_indices, dtype=np.int64)
        X_train = torch.as_tensor(
            X_scaled[current_indices],
            dtype=TORCH_DTYPE,
        )
        Y_train = torch.as_tensor(
            y_scaled_all[current_indices],
            dtype=TORCH_DTYPE,
        ).unsqueeze(-1)

        model, mll = build_gp(X_train, Y_train, args.kernel)

        # Warm-start the model.
        if bo_step == 0:
            initialize_isotropic_gp(
                model,
                n_dimensions=active_dimension,
                lengthscale_factor=1.0,
            )
            initialization_source = "isotropic_multistart_state0"
        else:
            if previous_state is None:
                raise RuntimeError("Missing previous GP state.")
            model.load_state_dict(previous_state, strict=True)
            initialization_source = "previous_BO_state"

        refit_performed = (bo_step % args.refit_every == 0)

        if refit_performed:
            if bo_step == 0:
                fit_time, fit_info = fit_initial_multistart(
                    model,
                    mll,
                    n_dimensions=active_dimension,
                )
            else:
                fit_time, fit_info = fit_model_robust(model, mll)

            fitted_mll = float(fit_info["fitted_mll"])
        else:
            fit_time = 0.0
            fitted_mll = np.nan
            fit_info = {
                "optimizer": "not_refitted",
                "scipy_success": False,
                "torch_success": False,
                "used_warm_start_fallback": False,
                "scipy_error": None,
                "torch_error": None,
                "warnings": [],
                "scipy_maxiter": SCIPY_MAXITER,
                "torch_step_limit": TORCH_STEP_LIMIT,
                "fitted_mll": None,
            }
            model.eval()
            model.likelihood.eval()

        previous_state = copy.deepcopy(model.state_dict())

        lengthscale, outputscale, noise, mean_constant = extract_hyperparameters(model)
        current_hp_summary = {
            "lengthscale_min": float(np.min(lengthscale)),
            "lengthscale_mean": float(np.mean(lengthscale)),
            "lengthscale_median": float(np.median(lengthscale)),
            "lengthscale_max": float(np.max(lengthscale)),
            "lengthscale_std": float(np.std(lengthscale)),
            "outputscale": float(outputscale),
            "noise": float(noise),
            "mean_constant": float(mean_constant),
        }

        if refit_performed:
            save_npz_atomic(
                hyperparameter_directory / f"refit_{bo_step:03d}.npz",
                bo_state=np.asarray(bo_step, dtype=np.int64),
                n_observed=np.asarray(len(current_indices), dtype=np.int64),
                active_features=active_features.astype(np.int64),
                lengthscale=lengthscale.astype(np.float64),
                outputscale=np.asarray(outputscale, dtype=np.float64),
                noise=np.asarray(noise, dtype=np.float64),
                mean_constant=np.asarray(mean_constant, dtype=np.float64),
                mll=np.asarray(fitted_mll, dtype=np.float64),
            )

        fit_diagnostics.append(
            {
                "bo_state": int(bo_step),
                "n_observed": int(len(current_indices)),
                "initialization": initialization_source,
                "refit_performed": bool(refit_performed),
                "fit_time_s": float(fit_time),
                **fit_info,
            }
        )

        best_index, best_id, best_y = get_current_best(
            current_indices,
            y,
            ids,
            args.direction,
        )
        regret = calculate_simple_regret(best_y, optimum_y, args.direction)

        observed_mask = np.zeros(n_total, dtype=bool)
        observed_mask[current_indices] = True
        candidate_indices = all_indices[~observed_mask]

        if maximize:
            best_f = float(np.max(y_scaled_all[current_indices]))
        else:
            best_f = float(np.min(y_scaled_all[current_indices]))

        acquisition_start = time.perf_counter()
        selected_index, log_ei, n_acquisition_ties = select_next_logei(
            model=model,
            X_scaled=X_scaled,
            candidate_indices=candidate_indices,
            best_f=best_f,
            batch_size=args.acquisition_batch,
            maximize=maximize,
            rng=tie_rng,
        )
        acquisition_time = time.perf_counter() - acquisition_start

        pred_mean_scaled, pred_std_scaled = predict_one(
            model,
            X_scaled[selected_index],
        )
        selected_pred_mean = pred_mean_scaled * y_std + y_mean
        selected_pred_std = pred_std_scaled * y_std
        selected_id = int(ids[selected_index])
        selected_y = float(y[selected_index])

        if selected_index in selected_indices:
            raise RuntimeError("BO selected an already observed molecule.")

        iteration_time = time.perf_counter() - iteration_start

        history.append(
            {
                "iteration": int(bo_step),
                "n_observed": int(len(current_indices)),
                "refit_performed": bool(refit_performed),
                "fit_optimizer": fit_info["optimizer"],
                "selected_index": int(selected_index),
                "selected_id": selected_id,
                "selected_y": selected_y,
                "selected_pred_mean": float(selected_pred_mean),
                "selected_pred_std": float(selected_pred_std),
                "log_ei": float(log_ei),
                "n_acquisition_ties": int(n_acquisition_ties),
                "best_index": best_index,
                "best_id": best_id,
                "best_y": best_y,
                "global_optimum": optimum_y,
                "simple_regret": regret,
                "mll": fitted_mll,
                **current_hp_summary,
                "fit_time_s": float(fit_time),
                "acquisition_time_s": float(acquisition_time),
                "iteration_time_s": float(iteration_time),
                "y_scale_mean_frozen": y_mean,
                "y_scale_std_frozen": y_std,
            }
        )

        selected_indices.append(int(selected_index))

        # Checkpoint after every acquisition.
        save_dataframe_atomic(run_directory / "history.csv", pd.DataFrame(history))
        trajectory = np.asarray(selected_indices, dtype=np.int64)
        save_npz_atomic(
            run_directory / "selected_trajectory.npz",
            indices=trajectory,
            ids=ids[trajectory],
            y=y[trajectory].astype(np.float64),
        )
        save_json_atomic(run_directory / "fit_diagnostics.json", fit_diagnostics)
        save_json_atomic(
            run_directory / "status.json",
            {
                "status": "running",
                "last_completed_acquisition": int(bo_step + 1),
                "n_initial": int(args.n_initial),
                "n_bo": int(args.n_bo),
                "refit_every": int(args.refit_every),
                "n_observed": int(len(selected_indices)),
                "representation": args.representation,
                "kernel": args.kernel,
                "direction": args.direction,
            },
        )

        print(
            f"[{args.representation} | {args.kernel} | {args.direction} | "
            f"N0={args.n_initial} | design={args.design_id:03d}] "
            f"acq={bo_step + 1:03d}/{args.n_bo:03d} | "
            f"n_before={len(current_indices):04d} | "
            f"best_before={best_y:.6f} | "
            f"selected_y={selected_y:.6f} | "
            f"regret_before={regret:.6f} | "
            f"refit={refit_performed} | "
            f"optimizer={fit_info['optimizer']} | "
            f"fit={fit_time:.1f}s | acq_time={acquisition_time:.1f}s"
        )

    # Final best observation; no GP refit is needed after the last acquisition.
    final_indices = np.asarray(selected_indices, dtype=np.int64)
    final_best_index, final_best_id, final_best_y = get_current_best(
        final_indices,
        y,
        ids,
        args.direction,
    )
    final_regret = calculate_simple_regret(
        final_best_y,
        optimum_y,
        args.direction,
    )

    final_row = {
        "iteration": int(args.n_bo),
        "n_observed": int(len(final_indices)),
        "refit_performed": False,
        "fit_optimizer": "final_state_no_refit",
        "selected_index": np.nan,
        "selected_id": np.nan,
        "selected_y": np.nan,
        "selected_pred_mean": np.nan,
        "selected_pred_std": np.nan,
        "log_ei": np.nan,
        "n_acquisition_ties": np.nan,
        "best_index": final_best_index,
        "best_id": final_best_id,
        "best_y": final_best_y,
        "global_optimum": optimum_y,
        "simple_regret": final_regret,
        "mll": np.nan,
        **current_hp_summary,
        "fit_time_s": 0.0,
        "acquisition_time_s": 0.0,
        "iteration_time_s": 0.0,
        "y_scale_mean_frozen": y_mean,
        "y_scale_std_frozen": y_std,
    }
    history.append(final_row)

    if len(final_indices) != args.n_initial + args.n_bo:
        raise RuntimeError(
            f"Expected {args.n_initial + args.n_bo} final observations, "
            f"found {len(final_indices)}."
        )
    if len(np.unique(final_indices)) != len(final_indices):
        raise RuntimeError("Duplicate molecule indices detected in final BO trajectory.")

    # For minimization, best_y and regret must be monotonic non-increasing.
    # For maximization, best_y must be non-decreasing and regret non-increasing.
    best_series = np.asarray([row["best_y"] for row in history], dtype=float)
    regret_series = np.asarray([row["simple_regret"] for row in history], dtype=float)

    if args.direction == "minimize":
        if np.any(np.diff(best_series) > 1.0e-12):
            raise RuntimeError("Minimization best_y trajectory is not monotonic non-increasing.")
    else:
        if np.any(np.diff(best_series) < -1.0e-12):
            raise RuntimeError("Maximization best_y trajectory is not monotonic non-decreasing.")

    if np.any(np.diff(regret_series) > 1.0e-12):
        raise RuntimeError("Simple-regret trajectory is not monotonic non-increasing.")

    save_dataframe_atomic(run_directory / "history.csv", pd.DataFrame(history))
    save_json_atomic(run_directory / "fit_diagnostics.json", fit_diagnostics)
    save_json_atomic(
        run_directory / "status.json",
        {
            "status": "complete",
            "last_completed_acquisition": int(args.n_bo),
            "n_initial": int(args.n_initial),
            "n_bo": int(args.n_bo),
            "refit_every": int(args.refit_every),
            "n_observed": int(len(final_indices)),
            "representation": args.representation,
            "kernel": args.kernel,
            "direction": args.direction,
        },
    )

    summary = {
        "representation": args.representation,
        "kernel": args.kernel,
        "target": args.target,
        "direction": args.direction,
        "n_initial": int(args.n_initial),
        "n_bo": int(args.n_bo),
        "refit_every": int(args.refit_every),
        "n_planned_refits": int(len(planned_refit_states)),
        "design_id": int(args.design_id),
        "initial_best_y": float(history[0]["best_y"]),
        "final_best_y": float(final_best_y),
        "global_optimum": float(optimum_y),
        "global_optimum_id": int(optimum_id),
        "final_simple_regret": float(final_regret),
        "found_global_optimum": bool(final_regret <= 1.0e-12),
        "n_observed_final": int(len(final_indices)),
        "n_warm_start_fallbacks": int(
            sum(d.get("used_warm_start_fallback", False) for d in fit_diagnostics)
        ),
    }
    save_json_atomic(run_directory / "summary.json", summary)
    save_dataframe_atomic(run_directory / "summary.csv", pd.DataFrame([summary]))

    print()
    print("=" * 78)
    print("BO CAMPAIGN COMPLETE")
    print("=" * 78)
    print(f"Initial best   : {history[0]['best_y']:.8f}")
    print(f"Final best     : {final_best_y:.8f}")
    print(f"Global optimum : {optimum_y:.8f}")
    print(f"Final regret   : {final_regret:.8f}")
    print(f"Observed final : {len(final_indices)}")
    print(f"Results        : {run_directory}")
    print("=" * 78)


if __name__ == "__main__":
    try:
        main()
    except Exception:
        print()
        print("=" * 78)
        print("BO RUN FAILED")
        print("=" * 78)
        traceback.print_exc()
        print("=" * 78)
        raise

