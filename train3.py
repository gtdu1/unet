import os, sys
import torch
import torch.nn as nn
import tqdm
import logging
import time, datetime
import numpy as np
import argparse
from data.fluid_dataset import ControlledCylinder, Cylinder, FSI
from data.ns_dataset import NSDataset
from data.shallow_water_dataset import ShallowWaterDataset
from data.data_normalizer import IdentityNormalizer, GaussianNormalizer, RangeNormalizer
from model.load_model import load_model
from utils.utils import (
    set_seed,
    add_args_from_config,
    setup_logging,
    cycle,
    normalize_project_paths,
)
from utils.metrics import eval_metrics, mse_loss
from utils.prediction import predict_sequence


parser = argparse.ArgumentParser(description="Training Configurations")
parser.add_argument("--config", type=str, default="configs/diff_react/wdno.yaml")
parser.add_argument("--gpu", type=int, default=None)
parser.add_argument("--dataset_root", type=str, default=None)
parser.add_argument("--num_workers", type=int, default=None)
parser.add_argument(
    "--train_data_type", type=str, default=None, help="numerical | real"
)
parser.add_argument("--is_finetune", action="store_true", help="enable finetuning mode")
parser.add_argument(
    "--use_hf_dataset",
    action="store_true",
    help="Use HF Arrow data if available under dataset_root/cylinder/hf_dataset.",
)
parser.add_argument(
    "--pred_mode",
    type=str,
    default=None,
    choices=[
        "direct",
        "residual",
        "td_residual",
        "td2_residual",
        "gated_td_residual",
    ],
)
parser.add_argument("--input_steps", type=int, default=None)
parser.add_argument("--pred_steps", type=int, default=None)
parser.add_argument("--aux_direct_weight", type=float, default=None)
parser.add_argument("--aux_residual_weight", type=float, default=None)
parser.add_argument("--gate_reg_weight", type=float, default=None)
parser.add_argument("--gate_target", type=float, default=None)
parser.add_argument(
    "--debug_shapes", action="store_true", help="Log prediction tensor shapes once."
)
parser.add_argument(
    "--amp",
    action=argparse.BooleanOptionalAction,
    default=None,
    help="Enable CUDA automatic mixed precision to reduce GPU memory use.",
)
parser.add_argument(
    "--amp_dtype",
    type=str,
    default=None,
    choices=["float16", "bfloat16"],
    help="Autocast dtype used when --amp is enabled.",
)


H5_DATASETS = {
    "cylinder": Cylinder,
    "controlled_cylinder": ControlledCylinder,
    "fsi": FSI,
    "ns": NSDataset,
    "shallow_water": ShallowWaterDataset,
    "diff_react": ShallowWaterDataset,
}


HF_DATASET_CLASS_NAMES = {
    "cylinder": "CylinderHFDataset",
    "controlled_cylinder": "ControlledCylinderHFDataset",
    "fsi": "FSIHFDataset",
}


def _resolve_amp_dtype(dtype_name):
    if dtype_name == "bfloat16":
        return torch.bfloat16
    return torch.float16


def _loss_value(loss_tensor):
    return loss_tensor.mean()


def _set_gated_loss_defaults(args):
    if args.pred_mode is None:
        args.pred_mode = "direct"

    if args.pred_mode != "gated_td_residual":
        return args

    defaults = {
        "aux_direct_weight": 0.1,
        "aux_residual_weight": 0.1,
        "gate_reg_weight": 0.01,
        "gate_target": 0.5,
    }
    for name, value in defaults.items():
        if getattr(args, name, None) is None:
            setattr(args, name, value)
    return args


def compute_train_loss(model, input, target, args, debug=False):
    if args.model_name == "wdno":
        loss_main = _loss_value(model.train_loss(input, target))
        details = {
            "loss_main": loss_main.detach(),
            "total_loss": loss_main.detach(),
        }
        return None, loss_main, details

    if args.pred_mode != "gated_td_residual":
        pred = predict_sequence(
            model,
            input,
            pred_mode=args.pred_mode,
            debug=debug,
        )
        assert pred.shape == target.shape, (
            f"Prediction shape {tuple(pred.shape)} must match target shape "
            f"{tuple(target.shape)}."
        )
        loss_main = _loss_value(mse_loss(pred, target))
        details = {
            "loss_main": loss_main.detach(),
            "total_loss": loss_main.detach(),
        }
        return pred, loss_main, details

    output = predict_sequence(
        model,
        input,
        pred_mode=args.pred_mode,
        debug=debug,
        return_aux=True,
    )
    pred = output["pred"]
    direct_pred = output["direct_pred"]
    residual_pred = output["residual_pred"]
    gate = output["gate"]

    assert pred.shape == target.shape, (
        f"Prediction shape {tuple(pred.shape)} must match target shape "
        f"{tuple(target.shape)}."
    )
    assert direct_pred.shape == target.shape, (
        f"direct_pred shape {tuple(direct_pred.shape)} must match target shape "
        f"{tuple(target.shape)}."
    )
    assert residual_pred.shape == target.shape, (
        f"residual_pred shape {tuple(residual_pred.shape)} must match target shape "
        f"{tuple(target.shape)}."
    )
    assert gate.shape[0] == target.shape[0] and gate.shape[1:4] == target.shape[1:4], (
        f"gate shape {tuple(gate.shape)} must broadcast to target shape "
        f"{tuple(target.shape)}."
    )
    assert gate.shape[-1] in (
        1,
        target.shape[-1],
    ), f"gate channel dimension must be 1 or {target.shape[-1]}, got {gate.shape[-1]}."

    loss_main = _loss_value(mse_loss(pred, target))
    loss_direct = _loss_value(mse_loss(direct_pred, target))
    loss_residual = _loss_value(mse_loss(residual_pred, target))
    loss_gate = (gate.mean() - args.gate_target) ** 2
    loss = (
        loss_main
        + args.aux_direct_weight * loss_direct
        + args.aux_residual_weight * loss_residual
        + args.gate_reg_weight * loss_gate
    )
    details = {
        "loss_main": loss_main.detach(),
        "loss_direct": loss_direct.detach(),
        "loss_residual": loss_residual.detach(),
        "loss_gate": loss_gate.detach(),
        "total_loss": loss.detach(),
        "gate_mean": gate.mean().detach(),
        "gate_std": gate.std().detach(),
        "gate_min": gate.min().detach(),
        "gate_max": gate.max().detach(),
    }
    return pred, loss, details


def _has_h5_dataset(dataset_root, dataset_name, dataset_type):
    path = os.path.join(dataset_root, dataset_name, dataset_type)
    return os.path.isdir(path) and any(
        name.endswith(".h5") for name in os.listdir(path)
    )


def _has_flat_h5_dataset(dataset_root, dataset_name):
    path = os.path.join(dataset_root, dataset_name)
    return os.path.isdir(path) and any(
        name.endswith(".h5") for name in os.listdir(path)
    )


def _has_hf_dataset(dataset_root, dataset_name, dataset_type):
    path = os.path.join(dataset_root, dataset_name, "hf_dataset", dataset_type)
    return os.path.isdir(path)


def _find_hf_dataset_root(args):
    candidates = [
        args.dataset_root,
        os.path.join(os.path.dirname(__file__), "datasets"),
        os.path.join(os.getcwd(), "datasets"),
    ]
    seen = set()
    for root in candidates:
        root = os.path.abspath(root)
        if root in seen:
            continue
        seen.add(root)
        if _has_hf_dataset(root, args.dataset_name, args.train_data_type):
            return root
    return None


def _validate_hf_files(dataset_root, dataset_name, dataset_type, modes):
    hf_dir = os.path.join(dataset_root, dataset_name, "hf_dataset")
    trajectory_dir = os.path.join(hf_dir, dataset_type)
    required = [
        os.path.join(trajectory_dir, "state.json"),
        os.path.join(trajectory_dir, "dataset_info.json"),
    ]
    required.extend(
        os.path.join(hf_dir, f"{mode}_index_{dataset_type}.json") for mode in modes
    )
    missing = [path for path in required if not os.path.exists(path)]
    if missing:
        raise FileNotFoundError(
            f"HF {dataset_name} dataset is incomplete. Missing files:\n"
            + "\n".join(f"  - {path}" for path in missing)
            + f"\nPlease re-download the full {dataset_name} HF dataset, not only .arrow shards."
        )


def _select_dataset_class(args):
    if args.dataset_name not in H5_DATASETS:
        raise ValueError(
            f"Dataset {args.dataset_name} is not enabled in train.py. "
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
    if args.dataset_name == "ns":
        return NSDataset, common_kwargs
    if args.dataset_name in ("shallow_water", "diff_react"):
        return ShallowWaterDataset, common_kwargs

    if _has_h5_dataset(args.dataset_root, args.dataset_name, args.train_data_type):
        return H5_DATASETS[args.dataset_name], common_kwargs
    if _has_flat_h5_dataset(args.dataset_root, args.dataset_name):
        return H5_DATASETS[args.dataset_name], common_kwargs

    hf_root = _find_hf_dataset_root(args)
    if hf_root is not None:
        import data.fluid_hf_dataset as fluid_hf_dataset

        args.dataset_root = hf_root
        _validate_hf_files(
            args.dataset_root, args.dataset_name, args.train_data_type, ["train"]
        )
        _validate_hf_files(args.dataset_root, args.dataset_name, "real", ["val"])
        dataset_class_name = HF_DATASET_CLASS_NAMES[args.dataset_name]
        DatasetClass = getattr(fluid_hf_dataset, dataset_class_name)
        logging.info(f"Using HF Arrow dataset from {args.dataset_root}")
        return DatasetClass, common_kwargs

    expected_h5 = os.path.join(
        args.dataset_root, args.dataset_name, args.train_data_type
    )
    expected_hf = os.path.join(
        args.dataset_root, args.dataset_name, "hf_dataset", args.train_data_type
    )
    raise FileNotFoundError(
        f"{args.dataset_name} dataset not found.\n"
        f"Expected HDF5 files under: {expected_h5}/*.h5\n"
        f"Or HF Arrow dataset under: {expected_hf}\n"
        "If you downloaded to ./datasets, set `dataset_root: ./datasets/` or keep the current auto-detect layout."
    )


if __name__ == "__main__":
    args = parser.parse_args()
    # Resolve config path relative to this project if needed.
    if not os.path.exists(args.config):
        candidate = os.path.join(os.path.dirname(__file__), args.config)
        if os.path.exists(candidate):
            args.config = candidate
    args = add_args_from_config(args)
    args = _set_gated_loss_defaults(args)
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
        args.exp_name + "_" + args.train_data_type + "_" + str(args.is_finetune),
        current_time,
    )
    os.makedirs(exp_path, exist_ok=True)

    # Setup logging
    writer = setup_logging(exp_path, args.is_use_tb)
    if args.is_use_tb:
        for key, value in vars(args).items():
            writer.add_text(key, str(value), 0)
    logging.info(f"args: {args}")
    if args.amp and not amp_enabled:
        logging.warning(
            "AMP requested but CUDA is unavailable; running in full precision."
        )
    logging.info(
        "AMP %s%s",
        "enabled" if amp_enabled else "disabled",
        f" ({args.amp_dtype})" if amp_enabled else "",
    )

    DatasetClass, common_kwargs = _select_dataset_class(args)

    train_dataset = DatasetClass(
        dataset_name=args.dataset_name,
        dataset_root=args.dataset_root,
        mode="train",
        dataset_type=args.train_data_type,
        mask_prob=args.mask_prob,
        noise_scale=args.noise_scale,
        **common_kwargs,
    )
    val_dataset = DatasetClass(
        dataset_name=args.dataset_name,
        dataset_root=args.dataset_root,
        mode="val",
        dataset_type="real",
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

    train_dataloader = cycle(
        torch.utils.data.DataLoader(
            train_dataset,
            batch_size=args.train_batch_size,
            shuffle=True,
            pin_memory=True,
            num_workers=args.num_workers,
        )
    )
    val_dataloader = torch.utils.data.DataLoader(
        val_dataset,
        batch_size=args.test_batch_size,
        shuffle=False,
        pin_memory=True,
        num_workers=args.num_workers,
    )
    logging.info(f"Data loaded from {train_dataset.dataset_path}")

    # Setup data normalizer
    if args.normalizer == "none":
        data_normalizer = IdentityNormalizer(device=device)
    elif args.normalizer == "gaussian":
        data_normalizer = GaussianNormalizer(
            normalizer_dataset,
            device=device,
            num_workers=args.num_workers,
        )
    elif args.normalizer == "range":
        data_normalizer = RangeNormalizer(
            normalizer_dataset,
            device=device,
            num_workers=args.num_workers,
        )
    else:
        raise ValueError(f"Normalizer {args.normalizer} not supported")

    # Setup model
    model = load_model(train_dataset, device=device, **vars(args))
    num_params = sum(p.numel() for p in model.parameters())
    logging.info(f"Number of parameters: {num_params}")

    optimizer = torch.optim.Adam(model.parameters(), lr=args.lr)
    scaler = torch.cuda.amp.GradScaler(enabled=amp_enabled)
    if args.scheduler == "step":
        scheduler = torch.optim.lr_scheduler.StepLR(
            optimizer, step_size=args.step_size, gamma=0.5
        )
    elif args.scheduler == "cosine":
        scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(
            optimizer, T_max=args.num_update
        )
    else:
        raise ValueError(f"Scheduler {args.scheduler} not supported")

    # Resume training
    if args.is_finetune:
        meta_data = model.load_checkpoint(args.checkpoint_path, device)
        logging.info(f"Checkpoint {args.checkpoint_path} loaded.")

    start_time = time.time()
    best_iteration = 0

    logging.info(f"Start training on {device}")
    pbar = tqdm.tqdm(range(1, args.num_update + 1))
    best_val_loss = float("inf")
    total_loss = 0.0
    count = 0
    total_loss_details = {}

    all_train_losses = []
    all_val_losses = {
        "normalized_mse": [],
        "rmse": [],
        "mae": [],
        "rel_l2_error": [],
        "r2": [],
        "ke_error": [],
        "f_error": [],
        "low_f_error": [],
        "mid_f_error": [],
        "high_f_error": [],
        "rel_low_f_error": [],
        "rel_mid_f_error": [],
        "rel_high_f_error": [],
        "freq_error": [],
    }
    val_interval = int(
        getattr(args, "val_interval", None) or max(1, int(args.num_update / 50))
    )
    max_val_batches = getattr(args, "max_val_batches", None)
    if max_val_batches is not None:
        max_val_batches = int(max_val_batches)

    for iteration in pbar:
        model.train()

        input, target = next(train_dataloader)
        optimizer.zero_grad(set_to_none=True)
        input, target = data_normalizer.preprocess(input, target)

        with torch.cuda.amp.autocast(enabled=amp_enabled, dtype=amp_dtype):
            pred, loss, loss_details = compute_train_loss(
                model,
                input,
                target,
                args,
                debug=args.debug_shapes and iteration == 0,
            )
        scaler.scale(loss).backward()
        if args.clip_grad_norm > 0:
            scaler.unscale_(optimizer)
            nn.utils.clip_grad_norm_(model.parameters(), args.clip_grad_norm)

        scaler.step(optimizer)
        scaler.update()
        scheduler.step()
        total_loss += loss.item()
        count += 1
        for key, value in loss_details.items():
            total_loss_details[key] = total_loss_details.get(key, 0.0) + value.item()
        pbar.set_postfix(loss=loss.item())

        all_train_losses.append(loss.item())

        if args.is_use_tb:
            writer.add_scalar("train_loss", loss.item(), iteration)
            if args.pred_mode == "gated_td_residual":
                for key, value in loss_details.items():
                    writer.add_scalar(f"train/{key}", value.item(), iteration)

        if iteration % val_interval == 0:
            model.eval()
            normalized_val_loss = 0.0

            pred_list, target_list = [], []
            val_gate_means, val_gate_stds = [], []
            val_batches = 0
            with torch.no_grad():
                for val_batch_idx, (input, target) in enumerate(val_dataloader):
                    if max_val_batches is not None and val_batch_idx >= max_val_batches:
                        break
                    b = input.size(0)
                    if "unmeasured_c" not in locals():
                        unmeasured_c = 0
                        for c_ in range(target.shape[-1]):
                            if torch.all(target[..., c_] == 0):
                                unmeasured_c += 1
                    c = target.shape[-1] - unmeasured_c

                    input, target = data_normalizer.preprocess(input, target)

                    with torch.cuda.amp.autocast(enabled=amp_enabled, dtype=amp_dtype):
                        if args.model_name == "wdno":
                            output = model(input)
                        else:
                            output = predict_sequence(
                                model,
                                input,
                                pred_mode=args.pred_mode,
                                debug=args.debug_shapes
                                and iteration == 0
                                and len(pred_list) == 0,
                                return_aux=args.pred_mode == "gated_td_residual",
                            )
                    if args.model_name == "wdno":
                        pred = output
                    elif args.pred_mode == "gated_td_residual":
                        pred = output["pred"]
                        gate = output["gate"]
                        val_gate_means.append(gate.mean().item())
                        val_gate_stds.append(gate.std().item())
                    else:
                        pred = output
                    assert pred.shape == target.shape, (
                        f"Prediction shape {tuple(pred.shape)} must match target shape "
                        f"{tuple(target.shape)}."
                    )
                    normalized_val_loss += (
                        mse_loss(pred[..., :c], target[..., :c])
                        .reshape(b, -1)
                        .mean()
                        .item()
                    )

                    _, pred = data_normalizer.postprocess(input, pred)
                    _, target = data_normalizer.postprocess(input, target)

                    pred_list.append(pred.cpu())
                    target_list.append(target.cpu())
                    val_batches += 1

                if val_batches == 0:
                    raise RuntimeError("Validation ran zero batches; check max_val_batches.")
                normalized_val_loss /= val_batches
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
                ) = eval_metrics(
                    torch.cat(pred_list, dim=0), torch.cat(target_list, dim=0), c
                )

                all_val_losses["normalized_mse"].append(normalized_val_loss)
                all_val_losses["rmse"].append(val_rmse)
                all_val_losses["mae"].append(val_mae)
                all_val_losses["rel_l2_error"].append(val_rel_l2_error)
                all_val_losses["r2"].append(val_r2)
                all_val_losses["ke_error"].append(val_ke_error)
                all_val_losses["f_error"].append(val_f_error)
                all_val_losses["low_f_error"].append(val_low_f_error)
                all_val_losses["mid_f_error"].append(val_mid_f_error)
                all_val_losses["high_f_error"].append(val_high_f_error)
                all_val_losses["rel_low_f_error"].append(val_rel_low_f_error)
                all_val_losses["rel_mid_f_error"].append(val_rel_mid_f_error)
                all_val_losses["rel_high_f_error"].append(val_rel_high_f_error)
                all_val_losses["freq_error"].append(val_freq_error)

                val_gate_mean = (
                    float(np.mean(val_gate_means)) if val_gate_means else None
                )
                val_gate_std = float(np.mean(val_gate_stds)) if val_gate_stds else None

                if val_rmse < best_val_loss:
                    best_iteration = iteration
                    best_val_loss = val_rmse

            train_detail_message = ""
            if args.pred_mode == "gated_td_residual":
                train_detail_message = (
                    ", loss_main: "
                    + f"{total_loss_details.get('loss_main', 0.0) / count:.5f}"
                    + ", loss_direct: "
                    + f"{total_loss_details.get('loss_direct', 0.0) / count:.5f}"
                    + ", loss_residual: "
                    + f"{total_loss_details.get('loss_residual', 0.0) / count:.5f}"
                    + ", loss_gate: "
                    + f"{total_loss_details.get('loss_gate', 0.0) / count:.5f}"
                    + ", gate_mean: "
                    + f"{total_loss_details.get('gate_mean', 0.0) / count:.5f}"
                    + ", gate_std: "
                    + f"{total_loss_details.get('gate_std', 0.0) / count:.5f}"
                    + ", gate_min: "
                    + f"{total_loss_details.get('gate_min', 0.0) / count:.5f}"
                    + ", gate_max: "
                    + f"{total_loss_details.get('gate_max', 0.0) / count:.5f}"
                )
            logging.info(
                f"\nIteration {iteration}, train loss: {total_loss / count:.5f}"
                + train_detail_message
            )
            val_gate_message = ""
            if val_gate_mean is not None:
                val_gate_message = (
                    f", gate_mean: {val_gate_mean:.5f}, gate_std: {val_gate_std:.5f}"
                )
            logging.info(
                f"Validation results: \n"
                + f"normalized mse loss: {normalized_val_loss:.5f}, rmse: {val_rmse:.5f}, mae: {val_mae:.5f}, rel l2 error: "
                + f"{val_rel_l2_error:.5f}, r2: {val_r2:.5f}, ke error: {val_ke_error:.5f}, f error: {val_f_error:.5f}, "
                + f"low f error: {val_low_f_error:.5f}, mid f error: {val_mid_f_error:.5f}, high f error: {val_high_f_error:.5f}, "
                + f"rel low f error: {val_rel_low_f_error:.5f}, rel mid f error: {val_rel_mid_f_error:.5f}, rel high f error: "
                + f"{val_rel_high_f_error:.5f}, freq error: {val_freq_error:.5f}"
                + val_gate_message
            )
            total_loss = 0.0
            count = 0
            total_loss_details = {}

            if args.is_use_tb:
                writer.add_scalar("normalized_val_loss", normalized_val_loss, iteration)
                writer.add_scalar("val_rmse", val_rmse, iteration)
                writer.add_scalar("val_mae", val_mae, iteration)
                writer.add_scalar("val_rel_l2_error", val_rel_l2_error, iteration)
                if val_gate_mean is not None:
                    writer.add_scalar("val/gate_mean", val_gate_mean, iteration)
                    writer.add_scalar("val/gate_std", val_gate_std, iteration)

            checkpoint = {
                "model_state_dict": model.state_dict(),
                "train_losses": all_train_losses,
                "val_losses": all_val_losses,
                "iteration": iteration,
                "best_iteration": best_iteration,
                "best_val_loss": best_val_loss,
            }
            torch.save(checkpoint, os.path.join(exp_path, f"model_{iteration:04d}.pth"))

    end_time = time.time()
    logging.info(
        f"Training complete, best iteration is {best_iteration}, time cost is {(end_time-start_time)/60:.2f} min"
    )
    logging.info(f"Results saved at {exp_path}")

    if args.is_use_tb:
        writer.close()
