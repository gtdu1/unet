#!/usr/bin/env python3
import argparse
import csv
import importlib.util
import itertools
import subprocess
import sys
from pathlib import Path


PROJECT_ROOT = Path(__file__).resolve().parents[1]
GENERATED_DIR = PROJECT_ROOT / "configs" / "diff_react" / "wdno_sweeps"
MANIFEST_PATH = GENERATED_DIR / "manifest.csv"


BASE_CONFIG = {
    "exp_name": "wdno_diff_react_20to20",
    "gpu": 1,
    "seed": 0,
    "results_path": "./results/",
    "dataset_name": "diff_react",
    "dataset_root": "./datasets/",
    "num_workers": 4,
    "normalizer": "gaussian",
    "train_ratio": 0.6,
    "val_ratio": 0.2,
    "test_ratio": 0.2,
    "interval": 20,
    "sub_s": 2,
    "mat_file": "2D_diff-react_NA_NA.h5",
    "train_data_type": "numerical",
    "model_name": "wdno",
    "pred_mode": "direct",
    "input_steps": 20,
    "pred_steps": 20,
    "is_resume": False,
    "checkpoint_path": "./results/wdno/wdno_diff_react_20to20_numerical_False/model.pth",
    "dim": 256,
    "dim_mults": [1, 2],
    "wave_type": "bior1.3",
    "pad_mode": "zero",
    "loss_type": "l2",
    "timesteps": 1000,
    "beta_schedule": "sigmoid",
    "sampling_timesteps": 20,
    "ddim_sampling_eta": 1.0,
    "mask_prob": 0.0,
    "noise_scale": 0.0,
    "is_use_tb": False,
    "epochs": 200,
    "step_size": 50,
    "gamma": 0.5,
    "train_batch_size": 1,
    "test_batch_size": 1,
    "lr": 5e-5,
    "clip_grad_norm": 1.0,
    "scheduler": "cosine",
    "num_update": 3000,
    "N_plot": 0,
    "N_autoregressive": 1,
}


def parse_args():
    parser = argparse.ArgumentParser(description="Coarse sweep for WDNO on diff_react 20-to-20.")
    parser.add_argument("--gpu", type=int, default=1)
    parser.add_argument("--num-update", type=int, default=3000)
    parser.add_argument("--sampling-timesteps", type=int, default=20)
    parser.add_argument("--train-batch-size", type=int, default=1)
    parser.add_argument("--test-batch-size", type=int, default=1)
    parser.add_argument("--num-workers", type=int, default=4)
    parser.add_argument("--val-interval", type=int, default=1000)
    parser.add_argument("--max-val-batches", type=int, default=4)
    parser.add_argument("--start-index", type=int, default=0)
    parser.add_argument("--max-runs", type=int, default=None)
    parser.add_argument("--dry-run", action="store_true")
    parser.add_argument("--include-deep", action="store_true", help="Also sweep dim_mults=[1,2,4].")
    parser.add_argument("--include-large", action="store_true", help="Also sweep dim=384.")
    return parser.parse_args()


def combo_grid(args):
    lrs = [1e-4, 5e-5, 2e-5, 1e-5]
    dims = [128, 256]
    if args.include_large:
        dims.append(384)
    dim_mults = [[1, 2]]
    if args.include_deep:
        dim_mults.append([1, 2, 4])
    waves = ["bior1.3"]
    betas = ["sigmoid", "cosine"]

    for lr, dim, mults, wave, beta in itertools.product(lrs, dims, dim_mults, waves, betas):
        yield {
            "lr": lr,
            "dim": dim,
            "dim_mults": mults,
            "wave_type": wave,
            "beta_schedule": beta,
        }


def config_name(index, combo):
    mults = "x".join(str(v) for v in combo["dim_mults"])
    lr = f"{combo['lr']:.0e}".replace("-", "m")
    wave = combo["wave_type"].replace(".", "p")
    return f"wdno_diff_sweep_{index:03d}_lr{lr}_d{combo['dim']}_m{mults}_{wave}_{combo['beta_schedule']}"


def write_configs(args):
    GENERATED_DIR.mkdir(parents=True, exist_ok=True)
    rows = []
    combos = list(combo_grid(args))
    selected = combos[args.start_index :]
    if args.max_runs is not None:
        selected = selected[: args.max_runs]

    for offset, combo in enumerate(selected, start=args.start_index):
        name = config_name(offset, combo)
        cfg = dict(BASE_CONFIG)
        cfg.update(combo)
        cfg.update(
            {
                "exp_name": name,
                "gpu": args.gpu,
                "num_update": args.num_update,
                "sampling_timesteps": args.sampling_timesteps,
                "train_batch_size": args.train_batch_size,
                "test_batch_size": args.test_batch_size,
                "num_workers": args.num_workers,
                "val_interval": args.val_interval,
                "max_val_batches": args.max_val_batches,
                "input_steps": 20,
                "pred_steps": 20,
                "model_name": "wdno",
                "pred_mode": "direct",
                "is_use_tb": False,
            }
        )
        config_path = GENERATED_DIR / f"{name}.yaml"
        with config_path.open("w") as f:
            f.write(to_yaml(cfg))
        rows.append({"index": offset, "config": str(config_path.relative_to(PROJECT_ROOT)), **combo})

    with MANIFEST_PATH.open("w", newline="") as f:
        fieldnames = ["index", "config", "lr", "dim", "dim_mults", "wave_type", "beta_schedule"]
        writer = csv.DictWriter(f, fieldnames=fieldnames)
        writer.writeheader()
        for row in rows:
            row = dict(row)
            row["dim_mults"] = "x".join(str(v) for v in row["dim_mults"])
            writer.writerow(row)

    return rows


def yaml_scalar(value):
    if isinstance(value, bool):
        return "True" if value else "False"
    if isinstance(value, str):
        return f'"{value}"'
    if isinstance(value, float):
        return f"{value:.10f}".rstrip("0").rstrip(".")
    if isinstance(value, list):
        return "[" + ", ".join(yaml_scalar(item).strip('"') for item in value) + "]"
    return str(value)


def to_yaml(config):
    sections = {
        "": ["exp_name", "gpu", "seed", "results_path"],
        "data": [
            "dataset_name",
            "dataset_root",
            "num_workers",
            "normalizer",
            "train_ratio",
            "val_ratio",
            "test_ratio",
            "interval",
            "sub_s",
            "mat_file",
            "train_data_type",
        ],
        "model": [
            "model_name",
            "pred_mode",
            "input_steps",
            "pred_steps",
            "is_resume",
            "checkpoint_path",
            "dim",
            "dim_mults",
            "wave_type",
            "pad_mode",
            "loss_type",
            "timesteps",
            "beta_schedule",
            "sampling_timesteps",
            "ddim_sampling_eta",
            "mask_prob",
            "noise_scale",
        ],
        "training": [
            "is_use_tb",
            "epochs",
            "step_size",
            "gamma",
            "train_batch_size",
            "test_batch_size",
            "lr",
            "clip_grad_norm",
            "scheduler",
            "num_update",
            "val_interval",
            "max_val_batches",
        ],
        "evaluation": ["N_plot", "N_autoregressive"],
    }
    lines = []
    for section, keys in sections.items():
        if section:
            lines.append("")
            lines.append(f"# {section}")
        for key in keys:
            if key in config:
                lines.append(f"{key}: {yaml_scalar(config[key])}")
    return "\n".join(lines) + "\n"


def run_configs(rows, dry_run):
    if not dry_run:
        ensure_wdno_dependencies()
    failures = []
    for row in rows:
        cmd = [sys.executable, "train3.py", "--config", row["config"]]
        print(" ".join(cmd), flush=True)
        if dry_run:
            continue
        result = subprocess.run(cmd, cwd=PROJECT_ROOT)
        if result.returncode != 0:
            failures.append((row["index"], row["config"], result.returncode))
            print(
                f"Run {row['index']} failed with exit code {result.returncode}; continuing.",
                flush=True,
            )
    if failures:
        failed_path = GENERATED_DIR / "failed_runs.csv"
        with failed_path.open("w", newline="") as f:
            writer = csv.writer(f)
            writer.writerow(["index", "config", "returncode"])
            writer.writerows(failures)
        print(f"Recorded {len(failures)} failed runs in {failed_path.relative_to(PROJECT_ROOT)}")


def ensure_wdno_dependencies():
    missing = [
        package
        for module, package in (("ptwt", "ptwt"), ("pywt", "PyWavelets"))
        if importlib.util.find_spec(module) is None
    ]
    if missing:
        install_cmd = f"{sys.executable} -m pip install " + " ".join(missing)
        raise SystemExit(
            "Missing WDNO wavelet dependencies: "
            + ", ".join(missing)
            + "\nInstall them in the active environment, for example:\n"
            + f"  {install_cmd}"
        )


def main():
    args = parse_args()
    rows = write_configs(args)
    print(f"Generated {len(rows)} configs under {GENERATED_DIR.relative_to(PROJECT_ROOT)}")
    print(f"Manifest: {MANIFEST_PATH.relative_to(PROJECT_ROOT)}")
    run_configs(rows, args.dry_run)


if __name__ == "__main__":
    main()
