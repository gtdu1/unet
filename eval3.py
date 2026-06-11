import argparse
import csv
import datetime
import logging
import os
import time

import numpy as np
import torch
import tqdm

from data.data_normalizer import GaussianNormalizer, IdentityNormalizer, RangeNormalizer
from data.ns_dataset import NSDataset
from data.shallow_water_dataset import ShallowWaterDataset
from model.load_model import load_model
from utils.metrics import eval_metrics, mse_loss
from utils.utils import add_args_from_config, normalize_project_paths, set_seed, setup_logging


parser = argparse.ArgumentParser(description="WDNO full validation evaluation.")
parser.add_argument("--config", type=str, required=True)
parser.add_argument("--checkpoint_path", type=str, required=True)
parser.add_argument("--gpu", type=int, default=None)
parser.add_argument("--dataset_root", type=str, default=None)
parser.add_argument("--num_workers", type=int, default=None)
parser.add_argument("--train_data_type", type=str, default=None, help="numerical | real")
parser.add_argument("--input_steps", type=int, default=None)
parser.add_argument("--pred_steps", type=int, default=None)
parser.add_argument("--test_batch_size", type=int, default=None)
parser.add_argument("--max_batches", type=int, default=None, help="Optional smoke-test limit.")
parser.add_argument(
    "--amp",
    action=argparse.BooleanOptionalAction,
    default=None,
    help="Enable CUDA automatic mixed precision during sampling.",
)
parser.add_argument(
    "--amp_dtype",
    type=str,
    default=None,
    choices=["float16", "bfloat16"],
)


H5_DATASETS = {
    "ns": NSDataset,
    "shallow_water": ShallowWaterDataset,
    "diff_react": ShallowWaterDataset,
}


def _resolve_amp_dtype(dtype_name):
    if dtype_name == "bfloat16":
        return torch.bfloat16
    return torch.float16


def _select_dataset_class(args):
    if args.dataset_name not in H5_DATASETS:
        raise ValueError(
            f"Dataset {args.dataset_name} is not enabled in eval3.py. "
            f"Supported datasets: {sorted(H5_DATASETS)}"
        )

    common_kwargs = {}
    if args.input_steps is not None:
        common_kwargs["in_step"] = args.input_steps
    if args.pred_steps is not None:
        common_kwargs["out_step"] = args.pred_steps
    for name in (
        "interval",
        "train_ratio",
        "val_ratio",
        "test_ratio",
        "sub_s",
        "mat_file",
    ):
        if hasattr(args, name):
            common_kwargs[name] = getattr(args, name)

    return H5_DATASETS[args.dataset_name], common_kwargs


def build_normalizer(args, normalizer_dataset, device):
    if args.normalizer == "none":
        return IdentityNormalizer(device=device)
    if args.normalizer == "gaussian":
        return GaussianNormalizer(
            normalizer_dataset,
            device=device,
            num_workers=args.num_workers,
        )
    if args.normalizer == "range":
        return RangeNormalizer(
            normalizer_dataset,
            device=device,
            num_workers=args.num_workers,
        )
    raise ValueError(f"Normalizer {args.normalizer} not supported")


def save_metrics_csv(metrics, output_path):
    with open(output_path, "w", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=list(metrics.keys()))
        writer.writeheader()
        writer.writerow(metrics)


if __name__ == "__main__":
    args = parser.parse_args()
    if not os.path.exists(args.config):
        candidate = os.path.join(os.path.dirname(__file__), args.config)
        if os.path.exists(candidate):
            args.config = candidate
    args = add_args_from_config(args)
    args = normalize_project_paths(args)

    if args.model_name != "wdno":
        raise ValueError("eval3.py is dedicated to WDNO full validation.")
    if getattr(args, "pred_mode", "direct") != "direct":
        raise ValueError("WDNO eval3.py only supports `pred_mode: direct`.")

    device = torch.device(f"cuda:{args.gpu}" if torch.cuda.is_available() else "cpu")
    args.amp = bool(getattr(args, "amp", False))
    args.amp_dtype = getattr(args, "amp_dtype", None) or "float16"
    amp_enabled = args.amp and device.type == "cuda"
    amp_dtype = _resolve_amp_dtype(args.amp_dtype)

    set_seed(args.seed)

    current_time = datetime.datetime.now().strftime("%Y-%m-%d_%H-%M-%S")
    exp_path = os.path.join(
        args.results_path,
        args.model_name,
        args.exp_name + "_val_eval",
        current_time,
    )
    os.makedirs(exp_path, exist_ok=True)
    _ = setup_logging(exp_path, is_train=False)
    logging.info(f"args: {args}")
    logging.info(
        "AMP %s%s",
        "enabled" if amp_enabled else "disabled",
        f" ({args.amp_dtype})" if amp_enabled else "",
    )

    DatasetClass, common_kwargs = _select_dataset_class(args)
    val_dataset = DatasetClass(
        dataset_name=args.dataset_name,
        dataset_root=args.dataset_root,
        mode="val",
        dataset_type="real",
        **common_kwargs,
    )
    train_dataset = DatasetClass(
        dataset_name=args.dataset_name,
        dataset_root=args.dataset_root,
        mode="train",
        dataset_type=args.train_data_type,
        mask_prob=getattr(args, "mask_prob", 0.0),
        noise_scale=getattr(args, "noise_scale", 0.0),
        **common_kwargs,
    )
    normalizer_type = getattr(args, "normalizer_data_type", args.train_data_type)
    normalizer_dataset = DatasetClass(
        dataset_name=args.dataset_name,
        dataset_root=args.dataset_root,
        mode="train",
        dataset_type=normalizer_type,
        **common_kwargs,
    )

    val_dataloader = torch.utils.data.DataLoader(
        val_dataset,
        batch_size=args.test_batch_size,
        shuffle=False,
        pin_memory=True,
        num_workers=args.num_workers,
    )
    logging.info(f"Validation data loaded from {val_dataset.dataset_path}")
    logging.info(f"Validation samples: {len(val_dataset)}")

    data_normalizer = build_normalizer(args, normalizer_dataset, device)
    logging.info(f"Data normalizer: {args.normalizer}")

    model = load_model(train_dataset, device=device, **vars(args))
    num_params = sum(p.numel() for p in model.parameters())
    logging.info(f"Number of parameters: {num_params}")

    checkpoint = torch.load(args.checkpoint_path, map_location=device)
    model.load_state_dict(checkpoint["model_state_dict"])
    logging.info(f"Checkpoint {args.checkpoint_path} loaded.")

    start_time = time.time()
    model.eval()
    normalized_val_loss = 0.0
    pred_list, target_list = [], []
    unmeasured_c = 0
    n_batches = 0

    with torch.no_grad():
        for batch_idx, (input, target) in enumerate(tqdm.tqdm(val_dataloader)):
            if args.max_batches is not None and batch_idx >= args.max_batches:
                break

            b = input.size(0)
            if batch_idx == 0:
                unmeasured_c = 0
                for c_ in range(target.shape[-1]):
                    if torch.all(target[..., c_] == 0):
                        unmeasured_c += 1
            c = target.shape[-1] - unmeasured_c

            input, target = data_normalizer.preprocess(input, target)
            with torch.cuda.amp.autocast(enabled=amp_enabled, dtype=amp_dtype):
                pred = model(input)

            assert pred.shape == target.shape, (
                f"Prediction shape {tuple(pred.shape)} must match target shape "
                f"{tuple(target.shape)}."
            )
            normalized_val_loss += (
                mse_loss(pred[..., :c], target[..., :c]).reshape(b, -1).mean().item()
            )

            _, pred = data_normalizer.postprocess(input, pred)
            _, target = data_normalizer.postprocess(input, target)
            pred_list.append(pred.cpu())
            target_list.append(target.cpu())
            n_batches += 1

    if n_batches == 0:
        raise RuntimeError("Validation ran zero batches; check --max_batches.")

    normalized_val_loss /= n_batches
    pred_all = torch.cat(pred_list, dim=0)
    target_all = torch.cat(target_list, dim=0)
    eval_batch_size = pred_all.shape[0]
    (
        val_rmse,
        val_mae,
        val_rel_l2_error,
        val_r2,
        val_ke_error,
        val_f_error,
        val_low_f_error,
        val_mid_f_error,
        val_high_f_error,
        val_rel_low_f_error,
        val_rel_mid_f_error,
        val_rel_high_f_error,
        val_freq_error,
    ) = eval_metrics(pred_all, target_all, c, eval_batch_size)

    metrics = {
        "normalized_mse": float(normalized_val_loss),
        "rmse": float(val_rmse),
        "mae": float(val_mae),
        "rel_l2_error": float(val_rel_l2_error),
        "r2": float(val_r2),
        "ke_error": float(val_ke_error),
        "f_error": float(val_f_error),
        "low_f_error": float(val_low_f_error),
        "mid_f_error": float(val_mid_f_error),
        "high_f_error": float(val_high_f_error),
        "rel_low_f_error": float(val_rel_low_f_error),
        "rel_mid_f_error": float(val_rel_mid_f_error),
        "rel_high_f_error": float(val_rel_high_f_error),
        "freq_error": float(val_freq_error),
        "num_samples": int(pred_all.shape[0]),
        "num_batches": int(n_batches),
    }
    metrics_path = os.path.join(exp_path, "val_metrics.csv")
    save_metrics_csv(metrics, metrics_path)

    logging.info(
        "Validation results: \n"
        + f"normalized mse loss: {metrics['normalized_mse']:.8f}, rmse: {metrics['rmse']:.8f}, "
        + f"mae: {metrics['mae']:.8f}, rel l2 error: {metrics['rel_l2_error']:.8f}, "
        + f"r2: {metrics['r2']:.8f}, ke error: {metrics['ke_error']:.8f}, "
        + f"f error: {metrics['f_error']:.8f}, low f error: {metrics['low_f_error']:.8f}, "
        + f"mid f error: {metrics['mid_f_error']:.8f}, high f error: {metrics['high_f_error']:.8f}, "
        + f"rel low f error: {metrics['rel_low_f_error']:.8f}, "
        + f"rel mid f error: {metrics['rel_mid_f_error']:.8f}, "
        + f"rel high f error: {metrics['rel_high_f_error']:.8f}, "
        + f"freq error: {metrics['freq_error']:.8f}, samples: {metrics['num_samples']}, "
        + f"batches: {metrics['num_batches']}"
    )

    end_time = time.time()
    logging.info(f"Full validation complete, time cost is {(end_time - start_time) / 60:.2f} min")
    logging.info(f"Metrics saved at {metrics_path}")
    logging.info(f"Results saved at {exp_path}")
