import argparse
import csv
import itertools
import json
import math
import os
import re
import shutil
import subprocess
import sys
import time
import ast
from copy import deepcopy
from pathlib import Path

try:
    import yaml
except ModuleNotFoundError:
    yaml = None


ROOT = Path(__file__).resolve().parent
DEFAULT_SEARCH_CONFIG = ROOT / "configs" / "diff_react" / "transolver_search.yaml"
DEFAULT_OUTPUT_DIR = "outputs/transolver_diff_react_search"
RESULTS_RE = re.compile(r"Results saved at (.+)$")


def load_yaml(path):
    if yaml is None:
        return load_simple_yaml(path)
    with open(path, "r") as handle:
        data = yaml.safe_load(handle)
    return data or {}


def dump_yaml(data, path):
    path.parent.mkdir(parents=True, exist_ok=True)
    if yaml is None:
        dump_simple_yaml(data, path)
        return
    with open(path, "w") as handle:
        yaml.safe_dump(data, handle, sort_keys=False)


def parse_scalar(value):
    value = value.strip()
    if value == "":
        return {}
    lowered = value.lower()
    if lowered in ("null", "none"):
        return None
    if lowered == "true":
        return True
    if lowered == "false":
        return False
    if value.startswith("[") and value.endswith("]"):
        normalized = re.sub(r"\bnull\b", "None", value, flags=re.IGNORECASE)
        normalized = re.sub(r"\btrue\b", "True", normalized, flags=re.IGNORECASE)
        normalized = re.sub(r"\bfalse\b", "False", normalized, flags=re.IGNORECASE)
        return ast.literal_eval(normalized)
    if (value.startswith('"') and value.endswith('"')) or (
        value.startswith("'") and value.endswith("'")
    ):
        return ast.literal_eval(value)
    try:
        if any(marker in value for marker in (".", "e", "E")):
            return float(value)
        return int(value)
    except ValueError:
        return value


def load_simple_yaml(path):
    root = {}
    stack = [(-1, root)]
    with open(path, "r") as handle:
        for raw_line in handle:
            line = raw_line.split("#", 1)[0].rstrip()
            if not line.strip():
                continue
            indent = len(line) - len(line.lstrip(" "))
            key, value = line.strip().split(":", 1)
            while stack and indent <= stack[-1][0]:
                stack.pop()
            parent = stack[-1][1]
            parsed = parse_scalar(value)
            parent[key] = parsed
            if isinstance(parsed, dict):
                stack.append((indent, parsed))
    return root


def format_scalar(value):
    if value is None:
        return "null"
    if isinstance(value, bool):
        return "true" if value else "false"
    if isinstance(value, str):
        return json.dumps(value)
    if isinstance(value, list):
        return "[" + ", ".join(format_scalar(item) for item in value) + "]"
    return str(value)


def dump_simple_yaml(data, path, indent=0):
    lines = []

    def emit(mapping, depth):
        prefix = " " * depth
        for key, value in mapping.items():
            if isinstance(value, dict):
                lines.append(f"{prefix}{key}:")
                emit(value, depth + 2)
            else:
                lines.append(f"{prefix}{key}: {format_scalar(value)}")

    emit(data, indent)
    with open(path, "w") as handle:
        handle.write("\n".join(lines) + "\n")


def project_path(path):
    candidate = Path(path).expanduser()
    if candidate.is_absolute():
        return candidate
    return ROOT / candidate


def build_trials(search_space, max_trials=None):
    keys = list(search_space.keys())
    values = [search_space[key] for key in keys]
    trials = [dict(zip(keys, combo)) for combo in itertools.product(*values)]
    if max_trials is not None:
        trials = trials[: int(max_trials)]
    return trials


def metric_is_better(value, best_value, mode):
    if best_value is None:
        return True
    if mode == "max":
        return value > best_value
    return value < best_value


def latest_checkpoint(exp_path):
    checkpoints = sorted(exp_path.glob("model_*.pth"))
    if not checkpoints:
        return None
    return checkpoints[-1]


def load_trial_metrics(exp_path, mode):
    import torch

    checkpoint_path = latest_checkpoint(exp_path)
    if checkpoint_path is None:
        return {}, None, None

    checkpoint = torch.load(checkpoint_path, map_location="cpu")
    val_losses = checkpoint.get("val_losses", {})
    best_iteration = int(checkpoint.get("best_iteration", checkpoint.get("iteration", 0)))
    metrics = {
        "best_iteration": best_iteration,
        "best_val_loss": float(checkpoint.get("best_val_loss", math.inf)),
        "last_iteration": int(checkpoint.get("iteration", 0)),
    }

    for name, series in val_losses.items():
        if not series:
            continue
        if name == "rmse":
            metrics[f"best_{name}"] = metrics["best_val_loss"]
        elif mode == "max":
            metrics[f"best_{name}"] = float(max(series))
        else:
            metrics[f"best_{name}"] = float(min(series))
        metrics[f"last_{name}"] = float(series[-1])

    return metrics, checkpoint_path, checkpoint


def parse_exp_path(log_path):
    exp_path = None
    with open(log_path, "r", errors="replace") as handle:
        for line in handle:
            match = RESULTS_RE.search(line.strip())
            if match:
                exp_path = project_path(match.group(1))
    return exp_path


def run_command(command, log_path):
    with open(log_path, "w") as log:
        process = subprocess.run(
            command,
            cwd=ROOT,
            stdout=log,
            stderr=subprocess.STDOUT,
            text=True,
        )
    return process.returncode


def append_jsonl(path, payload):
    with open(path, "a") as handle:
        handle.write(json.dumps(payload, sort_keys=True) + "\n")


def write_trials_jsonl(path, rows):
    with open(path, "w") as handle:
        for row in rows:
            handle.write(json.dumps(row, sort_keys=True) + "\n")


def write_trials_csv(path, rows):
    if not rows:
        return
    fieldnames = sorted({key for row in rows for key in row.keys()})
    with open(path, "w", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=fieldnames)
        writer.writeheader()
        for row in rows:
            writer.writerow(row)


def load_existing_rows(path):
    if not path.exists():
        return []
    rows = []
    with open(path, "r") as handle:
        for line in handle:
            line = line.strip()
            if line:
                rows.append(json.loads(line))
    return rows


def restore_best(rows, metric, mode):
    best = None
    best_metric_value = None
    metric_key = f"best_{metric}"
    for row in rows:
        if int(row.get("returncode", 1)) != 0:
            continue
        metric_value = row.get(metric_key, row.get("best_val_loss"))
        if metric_value in (None, ""):
            continue
        metric_value = float(metric_value)
        if metric_is_better(metric_value, best_metric_value, mode):
            best = row
            best_metric_value = metric_value
    return best, best_metric_value


def write_best_artifacts(best, best_metric_value, output_dir, metric):
    if best is None:
        return
    with open(output_dir / "best_result.json", "w") as handle:
        json.dump(best, handle, indent=2, sort_keys=True)
    checkpoint_path = best.get("checkpoint_path")
    if checkpoint_path:
        checkpoint = Path(checkpoint_path)
        if checkpoint.exists():
            shutil.copy2(checkpoint, output_dir / "best_model.pth")
    print(
        f"current best trial {int(best['trial_id']):03d}: "
        f"best_{metric}={best_metric_value:.8g}",
        flush=True,
    )


def make_trial_config(base_config, fixed, params, trial_id, output_dir):
    config = deepcopy(base_config)
    config.update(fixed)
    config.update(params)
    config["exp_name"] = f"{config.get('exp_name', 'transolver_diff_react_search')}_trial{trial_id:03d}"
    config["results_path"] = str(output_dir / "runs")
    return config


def evaluate_best(args, best_config, best_config_path, best_checkpoint_path, output_dir):
    eval_log = output_dir / "best_eval.log"
    gpu = args.gpu if args.gpu is not None else best_config.get("gpu", 0)
    command = [
        sys.executable,
        args.eval_script,
        "--config",
        str(best_config_path),
        "--checkpoint_path",
        str(best_checkpoint_path),
        "--gpu",
        str(gpu),
    ]
    returncode = run_command(command, eval_log)
    return {"returncode": returncode, "log": str(eval_log)}


def main(
    argv=None,
    default_search_config=DEFAULT_SEARCH_CONFIG,
    default_output_dir=DEFAULT_OUTPUT_DIR,
    description="Grid search Transolver hyperparameters.",
):
    parser = argparse.ArgumentParser(
        description=description
    )
    parser.add_argument("--search_config", type=str, default=str(default_search_config))
    parser.add_argument("--output_dir", type=str, default=default_output_dir)
    parser.add_argument("--gpu", type=int, default=None)
    parser.add_argument(
        "--train_script",
        type=str,
        default="train.py",
        help="Training entrypoint to run for each trial.",
    )
    parser.add_argument(
        "--eval_script",
        type=str,
        default="eval.py",
        help="Evaluation entrypoint used by --eval_best.",
    )
    parser.add_argument("--max_trials", type=int, default=None)
    parser.add_argument("--num_update", type=int, default=None)
    parser.add_argument(
        "--resume",
        action="store_true",
        help="Keep existing results, skip successful trials, and retry failed/missing trials.",
    )
    parser.add_argument(
        "--start_trial",
        type=int,
        default=1,
        help="Start from this 1-based trial id. Useful when continuing manually.",
    )
    parser.add_argument("--dry_run", action="store_true")
    parser.add_argument("--eval_best", action="store_true")
    args = parser.parse_args(argv)

    search_config = load_yaml(project_path(args.search_config))
    base_config = load_yaml(project_path(search_config["base_config"]))
    fixed = search_config.get("fixed", {})
    search_space = search_config["search_space"]
    metric = search_config.get("metric", "rmse")
    mode = search_config.get("mode", "min")
    max_trials = args.max_trials
    if max_trials is None:
        max_trials = search_config.get("max_trials")

    output_dir = project_path(args.output_dir)
    configs_dir = output_dir / "trial_configs"
    output_dir.mkdir(parents=True, exist_ok=True)
    trials = build_trials(search_space, max_trials=max_trials)

    if args.dry_run:
        print(f"Prepared {len(trials)} trials.")
        for index, params in enumerate(trials, start=1):
            print(f"trial {index:03d}: {params}")
        return

    summary_jsonl = output_dir / "trials.jsonl"
    rows = load_existing_rows(summary_jsonl) if args.resume else []
    completed_success = {
        int(row["trial_id"])
        for row in rows
        if int(row.get("returncode", 1)) == 0
    }
    best, best_metric_value = restore_best(rows, metric, mode)
    if args.resume:
        write_trials_csv(output_dir / "trials.csv", rows)
        write_best_artifacts(best, best_metric_value, output_dir, metric)
    elif summary_jsonl.exists():
        summary_jsonl.unlink()

    for trial_id, params in enumerate(trials, start=1):
        if trial_id < args.start_trial:
            continue
        if args.resume and trial_id in completed_success:
            print(f"skipping trial {trial_id:03d}: already successful", flush=True)
            continue

        trial_config = make_trial_config(base_config, fixed, params, trial_id, output_dir)
        if args.gpu is not None:
            trial_config["gpu"] = args.gpu
        if args.num_update is not None:
            trial_config["num_update"] = args.num_update

        config_path = configs_dir / f"trial_{trial_id:03d}.yaml"
        log_path = output_dir / f"trial_{trial_id:03d}.log"
        dump_yaml(trial_config, config_path)

        command = [
            sys.executable,
            args.train_script,
            "--config",
            str(config_path),
        ]
        if args.gpu is not None:
            command.extend(["--gpu", str(args.gpu)])

        start = time.time()
        returncode = run_command(command, log_path)
        duration_min = (time.time() - start) / 60.0
        exp_path = parse_exp_path(log_path)
        metrics, checkpoint_path, _ = (
            load_trial_metrics(exp_path, mode) if exp_path else ({}, None, None)
        )

        metric_key = f"best_{metric}"
        metric_value = metrics.get(metric_key, metrics.get("best_val_loss"))
        row = {
            "trial_id": trial_id,
            "returncode": returncode,
            "duration_min": round(duration_min, 3),
            "config_path": str(config_path),
            "log_path": str(log_path),
            "exp_path": str(exp_path) if exp_path else "",
            "checkpoint_path": str(checkpoint_path) if checkpoint_path else "",
            **params,
            **metrics,
        }
        rows = [old for old in rows if int(old["trial_id"]) != trial_id]
        rows.append(row)
        rows.sort(key=lambda item: int(item["trial_id"]))
        write_trials_jsonl(summary_jsonl, rows)
        write_trials_csv(output_dir / "trials.csv", rows)

        if returncode == 0 and metric_value is not None and metric_is_better(metric_value, best_metric_value, mode):
            best_metric_value = metric_value
            best = row
            best_config_path = output_dir / "best_config.yaml"
            dump_yaml(trial_config, best_config_path)
            write_best_artifacts(best, best_metric_value, output_dir, metric)
            print(f"new best trial {trial_id:03d}: {metric_key}={metric_value:.8g}", flush=True)
        else:
            print(f"finished trial {trial_id:03d}: returncode={returncode}", flush=True)

    if best is None:
        raise RuntimeError(f"No successful trial found. See logs in {output_dir}")

    if args.eval_best:
        best_config = load_yaml(output_dir / "best_config.yaml")
        eval_summary = evaluate_best(
            args,
            best_config,
            output_dir / "best_config.yaml",
            Path(best["checkpoint_path"]),
            output_dir,
        )
        with open(output_dir / "best_eval_result.json", "w") as handle:
            json.dump(eval_summary, handle, indent=2, sort_keys=True)

    print(f"Best trial: {best['trial_id']:03d}")
    print(f"Best {metric}: {best_metric_value:.8g}")
    print(f"Best config: {output_dir / 'best_config.yaml'}")
    print(f"Best checkpoint: {best.get('checkpoint_path', '')}")


if __name__ == "__main__":
    main()
