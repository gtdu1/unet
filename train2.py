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
parser.add_argument(
    "--config", type=str, default="configs/diff_react/unet_gated_td_residual_dwa.yaml"
)
parser.add_argument("--gpu", type=int, default=4)
parser.add_argument("--dataset_root", type=str, default=None)
parser.add_argument("--num_workers", type=int, default=None)
parser.add_argument(
    "--train_data_type", type=str, default="real", help="numerical | real"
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
        "typed_gated_td_residual",
        "flow_warp_residual",
    ],
)
parser.add_argument("--input_steps", type=int, default=None)
parser.add_argument("--pred_steps", type=int, default=None)
parser.add_argument("--aux_direct_weight", type=float, default=None)
parser.add_argument("--aux_residual_weight", type=float, default=None)
parser.add_argument("--gate_reg_weight", type=float, default=None)
parser.add_argument("--gate_target", type=float, default=None)
parser.add_argument("--flow_smooth_weight", type=float, default=None)
parser.add_argument("--flow_magnitude_weight", type=float, default=None)
parser.add_argument("--residual_reg_weight", type=float, default=None)
parser.add_argument("--confidence_reg_weight", type=float, default=None)
parser.add_argument("--confidence_target", type=float, default=None)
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
parser.add_argument(
    "--use_dwa",
    action=argparse.BooleanOptionalAction,
    default=None,
    help="Enable Dynamic Weight Averaging for gated auxiliary losses.",
)
parser.add_argument(
    "--dwa_temp",
    type=float,
    default=None,
    help="Temperature for Dynamic Weight Averaging. Larger values smooth weights.",
)
parser.add_argument(
    "--dwa_warmup_intervals",
    type=int,
    default=None,
    help="Number of logging/evaluation intervals before DWA starts updating.",
)
parser.add_argument(
    "--dwa_start_iteration",
    type=int,
    default=None,
    help="Iteration at which Safe-DWA starts updating direct/residual weights.",
)
parser.add_argument(
    "--dwa_ema_decay",
    type=float,
    default=None,
    help="EMA decay for smoothing auxiliary losses before DWA ratio computation.",
)
parser.add_argument(
    "--dwa_alpha",
    type=float,
    default=None,
    help="Interpolation factor from current weights toward the DWA proposal.",
)
parser.add_argument(
    "--dwa_min_weight",
    type=float,
    default=None,
    help="Minimum clamp value for direct/residual auxiliary weights.",
)
parser.add_argument(
    "--dwa_max_weight",
    type=float,
    default=None,
    help="Maximum clamp value for direct/residual auxiliary weights.",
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


GATED_AUX_LOSSES = ("loss_direct", "loss_residual", "loss_gate")
DWA_AUX_LOSSES = ("loss_direct", "loss_residual")
GATED_PRED_MODES = ("gated_td_residual", "typed_gated_td_residual")
FLOW_WARP_PRED_MODE = "flow_warp_residual"


def _set_dwa_defaults(args):
    defaults = {
        "use_dwa": False,
        "dwa_temp": 5.0,
        "dwa_warmup_intervals": 2,
        "dwa_start_iteration": 2000,
        "dwa_ema_decay": 0.9,
        "dwa_alpha": 0.2,
        "dwa_min_weight": 0.05,
        "dwa_max_weight": 0.15,
    }
    for name, value in defaults.items():
        if getattr(args, name, None) is None:
            setattr(args, name, value)
    if args.dwa_temp <= 0:
        raise ValueError(f"dwa_temp must be positive, got {args.dwa_temp}.")
    if args.dwa_warmup_intervals < 2:
        raise ValueError(
            f"dwa_warmup_intervals must be at least 2, got {args.dwa_warmup_intervals}."
        )
    if args.dwa_start_iteration < 0:
        raise ValueError(
            f"dwa_start_iteration must be non-negative, got {args.dwa_start_iteration}."
        )
    if not 0 <= args.dwa_ema_decay < 1:
        raise ValueError(
            f"dwa_ema_decay must be in [0, 1), got {args.dwa_ema_decay}."
        )
    if not 0 < args.dwa_alpha <= 1:
        raise ValueError(f"dwa_alpha must be in (0, 1], got {args.dwa_alpha}.")
    if args.dwa_min_weight <= 0 or args.dwa_max_weight <= 0:
        raise ValueError("dwa_min_weight and dwa_max_weight must be positive.")
    if args.dwa_min_weight > args.dwa_max_weight:
        raise ValueError(
            f"dwa_min_weight must be <= dwa_max_weight, got "
            f"{args.dwa_min_weight} > {args.dwa_max_weight}."
        )
    return args


def _base_aux_weights(args):
    return {
        "loss_direct": args.aux_direct_weight,
        "loss_residual": args.aux_residual_weight,
        "loss_gate": args.gate_reg_weight,
    }


def _format_aux_weights(weights):
    return (
        f"direct={weights['loss_direct']:.6g}, "
        f"residual={weights['loss_residual']:.6g}, "
        f"gate={weights['loss_gate']:.6g}"
    )


def _init_dwa_state():
    return {
        "ema": {name: None for name in DWA_AUX_LOSSES},
        "history": {name: [] for name in DWA_AUX_LOSSES},
    }


def _update_dwa_ema(state, interval_aux_means, decay):
    for name in DWA_AUX_LOSSES:
        value = float(interval_aux_means[name])
        if state["ema"][name] is None:
            state["ema"][name] = value
        else:
            state["ema"][name] = decay * state["ema"][name] + (1.0 - decay) * value
        state["history"][name].append(state["ema"][name])


def _update_dwa_weights(state, current_weights, base_weights, args):
    eps = 1e-12
    ratios = np.array(
        [
            state["history"][name][-1] / max(state["history"][name][-2], eps)
            for name in DWA_AUX_LOSSES
        ],
        dtype=np.float64,
    )
    scaled = ratios / args.dwa_temp
    scaled = scaled - scaled.max()
    multipliers = len(DWA_AUX_LOSSES) * np.exp(scaled) / np.exp(scaled).sum()
    next_weights = dict(current_weights)
    for name, multiplier in zip(DWA_AUX_LOSSES, multipliers):
        proposed = float(base_weights[name] * multiplier)
        blended = (
            (1.0 - args.dwa_alpha) * current_weights[name]
            + args.dwa_alpha * proposed
        )
        next_weights[name] = float(
            np.clip(blended, args.dwa_min_weight, args.dwa_max_weight)
        )
    # Gate regularization is not a prediction task; keep it fixed to avoid
    # ratio noise amplifying a tiny mean-gate penalty.
    next_weights["loss_gate"] = base_weights["loss_gate"]
    return next_weights


def _set_gated_loss_defaults(args):
    if args.pred_mode is None:
        args.pred_mode = "direct"

    if args.pred_mode not in GATED_PRED_MODES:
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


def _set_flow_warp_loss_defaults(args):
    if args.pred_mode != FLOW_WARP_PRED_MODE:
        return args

    defaults = {
        "flow_smooth_weight": 0.001,
        "flow_magnitude_weight": 0.0001,
        "residual_reg_weight": 0.0001,
        "confidence_reg_weight": 0.0,
        "confidence_target": 0.5,
    }
    for name, value in defaults.items():
        if getattr(args, name, None) is None:
            setattr(args, name, value)
    for name in (
        "flow_smooth_weight",
        "flow_magnitude_weight",
        "residual_reg_weight",
        "confidence_reg_weight",
    ):
        if getattr(args, name) < 0:
            raise ValueError(f"{name} must be non-negative, got {getattr(args, name)}.")
    if not 0 <= args.confidence_target <= 1:
        raise ValueError(
            f"confidence_target must be in [0, 1], got {args.confidence_target}."
        )
    return args


def _flow_smoothness_loss(flow):
    dx = flow[:, :, :, 1:, :] - flow[:, :, :, :-1, :]
    dy = flow[:, :, 1:, :, :] - flow[:, :, :-1, :, :]
    return dx.pow(2).mean() + dy.pow(2).mean()


def _compute_flow_warp_loss(model, input, target, args, debug=False):
    output = predict_sequence(
        model,
        input,
        pred_mode=args.pred_mode,
        debug=debug,
        return_aux=True,
    )
    pred = output["pred"]
    warped_pred = output["warped_pred"]
    residual_pred = output["residual_pred"]
    flow = output["flow"]
    confidence = output["confidence"]

    assert pred.shape == target.shape, (
        f"Prediction shape {tuple(pred.shape)} must match target shape "
        f"{tuple(target.shape)}."
    )
    assert warped_pred.shape == target.shape, (
        f"warped_pred shape {tuple(warped_pred.shape)} must match target shape "
        f"{tuple(target.shape)}."
    )
    assert residual_pred.shape == target.shape, (
        f"residual_pred shape {tuple(residual_pred.shape)} must match target shape "
        f"{tuple(target.shape)}."
    )
    assert flow.shape[:-1] == target.shape[:-1] and flow.shape[-1] == 2, (
        f"flow shape {tuple(flow.shape)} must be [B, T, H, W, 2]."
    )
    assert confidence.shape[:-1] == target.shape[:-1] and confidence.shape[-1] == 1, (
        f"confidence shape {tuple(confidence.shape)} must be [B, T, H, W, 1]."
    )

    loss_main = _loss_value(mse_loss(pred, target))
    loss_warp = _loss_value(mse_loss(warped_pred, target))
    loss_flow_smooth = _flow_smoothness_loss(flow)
    loss_flow_magnitude = flow.pow(2).mean()
    loss_residual_reg = residual_pred.pow(2).mean()
    loss_confidence_reg = (confidence.mean() - args.confidence_target) ** 2
    loss = (
        loss_main
        + args.flow_smooth_weight * loss_flow_smooth
        + args.flow_magnitude_weight * loss_flow_magnitude
        + args.residual_reg_weight * loss_residual_reg
        + args.confidence_reg_weight * loss_confidence_reg
    )
    details = {
        "loss_main": loss_main.detach(),
        "loss_warp": loss_warp.detach(),
        "loss_flow_smooth": loss_flow_smooth.detach(),
        "loss_flow_magnitude": loss_flow_magnitude.detach(),
        "loss_residual_reg": loss_residual_reg.detach(),
        "loss_confidence_reg": loss_confidence_reg.detach(),
        "total_loss": loss.detach(),
        "flow_abs_mean": flow.abs().mean().detach(),
        "flow_abs_max": flow.abs().amax().detach(),
        "confidence_mean": confidence.mean().detach(),
        "confidence_std": confidence.std().detach(),
        "confidence_min": confidence.min().detach(),
        "confidence_max": confidence.max().detach(),
        "residual_abs_mean": residual_pred.abs().mean().detach(),
        "transport_ratio": (
            warped_pred.abs().mean() / (pred.abs().mean() + 1e-12)
        ).detach(),
    }
    return pred, loss, details


def compute_train_loss(
    model,
    input,
    target,
    args,
    debug=False,
    aux_weights=None,
):
    if args.pred_mode == FLOW_WARP_PRED_MODE:
        return _compute_flow_warp_loss(model, input, target, args, debug=debug)

    if args.pred_mode not in GATED_PRED_MODES:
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
    if aux_weights is None:
        aux_weights = _base_aux_weights(args)
    loss = (
        loss_main
        + aux_weights["loss_direct"] * loss_direct
        + aux_weights["loss_residual"] * loss_residual
        + aux_weights["loss_gate"] * loss_gate
    )
    details = {
        "loss_main": loss_main.detach(),
        "loss_direct": loss_direct.detach(),
        "loss_residual": loss_residual.detach(),
        "loss_gate": loss_gate.detach(),
        "total_loss": loss.detach(),
        "weight_direct": torch.as_tensor(aux_weights["loss_direct"], device=loss.device),
        "weight_residual": torch.as_tensor(
            aux_weights["loss_residual"], device=loss.device
        ),
        "weight_gate": torch.as_tensor(aux_weights["loss_gate"], device=loss.device),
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
            f"Dataset {args.dataset_name} is not enabled in train2.py. "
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
        "variable_name",
        "ntrain",
        "ntest",
        "r",
        "h",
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
    args = _set_dwa_defaults(args)
    args = _set_flow_warp_loss_defaults(args)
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
    aux_weights = _base_aux_weights(args)
    dwa_state = _init_dwa_state()
    if args.pred_mode in GATED_PRED_MODES:
        logging.info(
            (
                "Safe-DWA %s, temp=%s, start_iteration=%s, ema_decay=%s, "
                "alpha=%s, clamp=[%s, %s], initial aux weights: %s"
            ),
            "enabled" if args.use_dwa else "disabled",
            args.dwa_temp,
            args.dwa_start_iteration,
            args.dwa_ema_decay,
            args.dwa_alpha,
            args.dwa_min_weight,
            args.dwa_max_weight,
            _format_aux_weights(aux_weights),
        )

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
                aux_weights=aux_weights,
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
            if args.pred_mode in GATED_PRED_MODES:
                for key, value in loss_details.items():
                    writer.add_scalar(f"train/{key}", value.item(), iteration)
            if args.pred_mode == FLOW_WARP_PRED_MODE:
                for key, value in loss_details.items():
                    writer.add_scalar(f"train/{key}", value.item(), iteration)

        if iteration % int(args.num_update / 50) == 0:
            model.eval()
            normalized_val_loss = 0.0

            pred_list, target_list = [], []
            val_gate_means, val_gate_stds = [], []
            val_flow_abs_means, val_flow_abs_maxes = [], []
            val_confidence_means, val_confidence_stds = [], []
            with torch.no_grad():
                for input, target in val_dataloader:
                    b = input.size(0)
                    if "unmeasured_c" not in locals():
                        unmeasured_c = 0
                        for c_ in range(target.shape[-1]):
                            if torch.all(target[..., c_] == 0):
                                unmeasured_c += 1
                    c = target.shape[-1] - unmeasured_c

                    input, target = data_normalizer.preprocess(input, target)

                    with torch.cuda.amp.autocast(enabled=amp_enabled, dtype=amp_dtype):
                        output = predict_sequence(
                            model,
                            input,
                            pred_mode=args.pred_mode,
                            debug=args.debug_shapes
                            and iteration == 0
                            and len(pred_list) == 0,
                            return_aux=args.pred_mode in GATED_PRED_MODES
                            or args.pred_mode == FLOW_WARP_PRED_MODE,
                        )
                    if args.pred_mode in GATED_PRED_MODES:
                        pred = output["pred"]
                        gate = output["gate"]
                        val_gate_means.append(gate.mean().item())
                        val_gate_stds.append(gate.std().item())
                    elif args.pred_mode == FLOW_WARP_PRED_MODE:
                        pred = output["pred"]
                        flow = output["flow"]
                        confidence = output["confidence"]
                        val_flow_abs_means.append(flow.abs().mean().item())
                        val_flow_abs_maxes.append(flow.abs().amax().item())
                        val_confidence_means.append(confidence.mean().item())
                        val_confidence_stds.append(confidence.std().item())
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

                normalized_val_loss /= len(val_dataloader)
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
                val_flow_abs_mean = (
                    float(np.mean(val_flow_abs_means)) if val_flow_abs_means else None
                )
                val_flow_abs_max = (
                    float(np.mean(val_flow_abs_maxes)) if val_flow_abs_maxes else None
                )
                val_confidence_mean = (
                    float(np.mean(val_confidence_means))
                    if val_confidence_means
                    else None
                )
                val_confidence_std = (
                    float(np.mean(val_confidence_stds))
                    if val_confidence_stds
                    else None
                )

                if val_rmse < best_val_loss:
                    best_iteration = iteration
                    best_val_loss = val_rmse

            train_detail_message = ""
            if args.pred_mode in GATED_PRED_MODES:
                interval_aux_means = {
                    name: total_loss_details.get(name, 0.0) / count
                    for name in GATED_AUX_LOSSES
                }
                train_detail_message = (
                    ", loss_main: "
                    + f"{total_loss_details.get('loss_main', 0.0) / count:.8f}"
                    + ", loss_direct: "
                    + f"{interval_aux_means['loss_direct']:.8f}"
                    + ", loss_residual: "
                    + f"{interval_aux_means['loss_residual']:.8f}"
                    + ", loss_gate: "
                    + f"{interval_aux_means['loss_gate']:.8f}"
                    + ", w_direct: "
                    + f"{aux_weights['loss_direct']:.6f}"
                    + ", w_residual: "
                    + f"{aux_weights['loss_residual']:.6f}"
                    + ", w_gate: "
                    + f"{aux_weights['loss_gate']:.6f}"
                    + ", gate_mean: "
                    + f"{total_loss_details.get('gate_mean', 0.0) / count:.8f}"
                    + ", gate_std: "
                    + f"{total_loss_details.get('gate_std', 0.0) / count:.8f}"
                    + ", gate_min: "
                    + f"{total_loss_details.get('gate_min', 0.0) / count:.8f}"
                    + ", gate_max: "
                    + f"{total_loss_details.get('gate_max', 0.0) / count:.8f}"
                )
                if args.use_dwa:
                    _update_dwa_ema(
                        dwa_state, interval_aux_means, args.dwa_ema_decay
                    )
                    if (
                        iteration >= args.dwa_start_iteration
                        and min(
                            len(values)
                            for values in dwa_state["history"].values()
                        )
                        >= args.dwa_warmup_intervals
                    ):
                        aux_weights = _update_dwa_weights(
                            dwa_state, aux_weights, _base_aux_weights(args), args
                        )
                    logging.info(
                        "Safe-DWA aux weights for next interval: %s",
                        _format_aux_weights(aux_weights),
                    )
            elif args.pred_mode == FLOW_WARP_PRED_MODE:
                train_detail_message = (
                    ", loss_main: "
                    + f"{total_loss_details.get('loss_main', 0.0) / count:.8f}"
                    + ", loss_flow_smooth: "
                    + f"{total_loss_details.get('loss_flow_smooth', 0.0) / count:.8f}"
                    + ", loss_flow_mag: "
                    + f"{total_loss_details.get('loss_flow_magnitude', 0.0) / count:.8f}"
                    + ", loss_res_reg: "
                    + f"{total_loss_details.get('loss_residual_reg', 0.0) / count:.8f}"
                    + ", flow_abs_mean: "
                    + f"{total_loss_details.get('flow_abs_mean', 0.0) / count:.8f}"
                    + ", flow_abs_max: "
                    + f"{total_loss_details.get('flow_abs_max', 0.0) / count:.8f}"
                    + ", confidence_mean: "
                    + f"{total_loss_details.get('confidence_mean', 0.0) / count:.8f}"
                    + ", confidence_std: "
                    + f"{total_loss_details.get('confidence_std', 0.0) / count:.8f}"
                    + ", residual_abs_mean: "
                    + f"{total_loss_details.get('residual_abs_mean', 0.0) / count:.8f}"
                )
                if args.pred_mode == FLOW_WARP_PRED_MODE:
                    train_detail_message += (
                        ", loss_warp: "
                        + f"{total_loss_details.get('loss_warp', 0.0) / count:.8f}"
                        + ", transport_ratio: "
                        + f"{total_loss_details.get('transport_ratio', 0.0) / count:.8f}"
                    )
            logging.info(
                f"\nIteration {iteration}, train loss: {total_loss / count:.8f}"
                + train_detail_message
            )
            val_gate_message = ""
            if val_gate_mean is not None:
                val_gate_message = (
                    f", gate_mean: {val_gate_mean:.8f}, gate_std: {val_gate_std:.8f}"
                )
            val_flow_message = ""
            if val_flow_abs_mean is not None:
                val_flow_message = (
                    f", flow_abs_mean: {val_flow_abs_mean:.8f}, "
                    + f"flow_abs_max: {val_flow_abs_max:.8f}, "
                    + f"confidence_mean: {val_confidence_mean:.8f}, "
                    + f"confidence_std: {val_confidence_std:.8f}"
                )
            logging.info(
                f"Validation results: \n"
                + f"normalized mse loss: {normalized_val_loss:.8f}, rmse: {val_rmse:.8f}, mae: {val_mae:.8f}, rel l2 error: "
                + f"{val_rel_l2_error:.8f}, r2: {val_r2:.8f}, ke error: {val_ke_error:.8f}, f error: {val_f_error:.8f}, "
                + f"low f error: {val_low_f_error:.8f}, mid f error: {val_mid_f_error:.8f}, high f error: {val_high_f_error:.8f}, "
                + f"rel low f error: {val_rel_low_f_error:.8f}, rel mid f error: {val_rel_mid_f_error:.8f}, rel high f error: "
                + f"{val_rel_high_f_error:.8f}, freq error: {val_freq_error:.8f}"
                + val_gate_message
                + val_flow_message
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
                if val_flow_abs_mean is not None:
                    writer.add_scalar("val/flow_abs_mean", val_flow_abs_mean, iteration)
                    writer.add_scalar("val/flow_abs_max", val_flow_abs_max, iteration)
                    writer.add_scalar(
                        "val/confidence_mean", val_confidence_mean, iteration
                    )
                    writer.add_scalar(
                        "val/confidence_std", val_confidence_std, iteration
                    )
                if args.pred_mode in GATED_PRED_MODES:
                    writer.add_scalar(
                        "train/weight_direct", aux_weights["loss_direct"], iteration
                    )
                    writer.add_scalar(
                        "train/weight_residual",
                        aux_weights["loss_residual"],
                        iteration,
                    )
                    writer.add_scalar(
                        "train/weight_gate", aux_weights["loss_gate"], iteration
                    )

            checkpoint = {
                "model_state_dict": model.state_dict(),
                "train_losses": all_train_losses,
                "val_losses": all_val_losses,
                "iteration": iteration,
                "best_iteration": best_iteration,
                "best_val_loss": best_val_loss,
                "aux_weights": aux_weights,
                "dwa_state": dwa_state,
            }
            torch.save(checkpoint, os.path.join(exp_path, f"model_{iteration:04d}.pth"))

    end_time = time.time()
    logging.info(
        f"Training complete, best iteration is {best_iteration}, time cost is {(end_time-start_time)/60:.2f} min"
    )
    logging.info(f"Results saved at {exp_path}")

    if args.is_use_tb:
        writer.close()
