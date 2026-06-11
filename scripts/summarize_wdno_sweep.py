#!/usr/bin/env python3
import argparse
import csv
import re
from pathlib import Path


PROJECT_ROOT = Path(__file__).resolve().parents[1]
DEFAULT_MANIFEST = PROJECT_ROOT / "configs" / "diff_react" / "wdno_sweeps" / "manifest.csv"
DEFAULT_RESULTS = PROJECT_ROOT / "results" / "wdno"
DEFAULT_OUTPUT = PROJECT_ROOT / "configs" / "diff_react" / "wdno_sweeps" / "summary.csv"

RMSE_RE = re.compile(r"rmse:\s*([0-9.eE+-]+)")
ITER_RE = re.compile(r"Iteration\s+(\d+)")


def parse_args():
    parser = argparse.ArgumentParser(description="Summarize WDNO diff_react sweep validation RMSE.")
    parser.add_argument("--manifest", type=Path, default=DEFAULT_MANIFEST)
    parser.add_argument("--results-root", type=Path, default=DEFAULT_RESULTS)
    parser.add_argument("--output", type=Path, default=DEFAULT_OUTPUT)
    parser.add_argument(
        "--latest",
        action="store_true",
        help="Only summarize the latest timestamped run for each experiment.",
    )
    parser.add_argument(
        "--min-iteration",
        type=int,
        default=None,
        help="Ignore runs whose best logged iteration is below this value.",
    )
    return parser.parse_args()


def read_manifest(path):
    with path.open("r", newline="") as f:
        return list(csv.DictReader(f))


def parse_log(path):
    best_rmse = None
    best_iteration = None
    current_iteration = None
    with path.open("r", errors="ignore") as f:
        for line in f:
            iter_match = ITER_RE.search(line)
            if iter_match:
                current_iteration = int(iter_match.group(1))
            rmse_match = RMSE_RE.search(line)
            if rmse_match:
                rmse = float(rmse_match.group(1))
                if best_rmse is None or rmse < best_rmse:
                    best_rmse = rmse
                    best_iteration = current_iteration
    return best_rmse, best_iteration


def find_logs(results_root, exp_name):
    run_root = results_root / f"{exp_name}_numerical_False"
    if not run_root.exists():
        return []
    return sorted(run_root.glob("*/training.log"))


def main():
    args = parse_args()
    rows = []
    for row in read_manifest(args.manifest):
        config_path = PROJECT_ROOT / row["config"]
        exp_name = config_path.stem
        best_rmse = None
        best_iteration = None
        best_log = None
        log_paths = find_logs(args.results_root, exp_name)
        if args.latest and log_paths:
            log_paths = [log_paths[-1]]
        for log_path in log_paths:
            rmse, iteration = parse_log(log_path)
            if (
                args.min_iteration is not None
                and (iteration is None or iteration < args.min_iteration)
            ):
                continue
            if rmse is not None and (best_rmse is None or rmse < best_rmse):
                best_rmse = rmse
                best_iteration = iteration
                best_log = log_path
        run_dir = best_log.parent if best_log is not None else None
        rows.append(
            {
                **row,
                "best_rmse": "" if best_rmse is None else best_rmse,
                "best_iteration": "" if best_iteration is None else best_iteration,
                "run_dir": "" if run_dir is None else str(run_dir.relative_to(PROJECT_ROOT)),
                "log": "" if best_log is None else str(best_log.relative_to(PROJECT_ROOT)),
            }
        )

    rows.sort(key=lambda item: float("inf") if item["best_rmse"] == "" else float(item["best_rmse"]))
    args.output.parent.mkdir(parents=True, exist_ok=True)
    with args.output.open("w", newline="") as f:
        fieldnames = [
            "index",
            "config",
            "lr",
            "dim",
            "dim_mults",
            "wave_type",
            "beta_schedule",
            "best_rmse",
            "best_iteration",
            "run_dir",
            "log",
        ]
        writer = csv.DictWriter(f, fieldnames=fieldnames)
        writer.writeheader()
        writer.writerows(rows)
    print(f"Wrote {args.output.relative_to(PROJECT_ROOT)}")
    for row in rows[:10]:
        print(
            f"{row['best_rmse'] or 'NA'}\t{row['index']}\t{row['lr']}\t{row['dim']}\t"
            f"{row['dim_mults']}\t{row['wave_type']}\t{row['beta_schedule']}"
        )


if __name__ == "__main__":
    main()
