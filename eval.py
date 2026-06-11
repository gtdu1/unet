import os, sys
import torch
import torch.nn as nn
import tqdm
import logging
import time, datetime
import numpy as np
import argparse

from data.fluid_dataset import ControlledCylinder, Cylinder
from data.ns_dataset import NSDataset
from data.shallow_water_dataset import ShallowWaterDataset
from data.data_normalizer import IdentityNormalizer, GaussianNormalizer, RangeNormalizer
from model.load_model import load_model
from utils.utils import (
    set_seed,
    add_args_from_config,
    setup_logging,
    plot_result,
    normalize_project_paths,
)
from utils.metrics import eval_metrics, mse_loss, probe_diagnostic
from utils.prediction import predict_sequence


parser = argparse.ArgumentParser(description="Training Configurations")
parser.add_argument("--config", type=str, default="configs/cylinder/unet.yaml")
parser.add_argument("--gpu", type=int, default=4)
parser.add_argument("--dataset_root", type=str, default=None)
parser.add_argument("--num_workers", type=int, default=None)
parser.add_argument(
    "--train_data_type", type=str, default="numerical", help="numerical | real"
)
parser.add_argument("--checkpoint_path", type=str)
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
parser.add_argument(
    "--debug_shapes", action="store_true", help="Log prediction tensor shapes once."
)


H5_DATASETS = {
    "cylinder": Cylinder,
    "controlled_cylinder": ControlledCylinder,
    "ns": NSDataset,
    "shallow_water": ShallowWaterDataset,
    "diff_react": ShallowWaterDataset,
}


HF_DATASET_CLASS_NAMES = {
    "cylinder": "CylinderHFDataset",
    "controlled_cylinder": "ControlledCylinderHFDataset",
}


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
        if _has_hf_dataset(root, args.dataset_name, "real"):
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
            f"Dataset {args.dataset_name} is not enabled in eval.py. "
            f"Supported datasets: {sorted(H5_DATASETS)}"
        )

    common_kwargs = {}
    if args.input_steps is not None:
        common_kwargs["in_step"] = args.input_steps
    if args.pred_steps is not None:
        common_kwargs["out_step"] = args.pred_steps
    for name in ("interval", "train_ratio", "val_ratio", "test_ratio", "sub_s", "mat_file"):
        if hasattr(args, name):
            common_kwargs[name] = getattr(args, name)
    if args.dataset_name == "ns":
        return NSDataset, common_kwargs
    if args.dataset_name in ("shallow_water", "diff_react"):
        return ShallowWaterDataset, common_kwargs

    if _has_h5_dataset(args.dataset_root, args.dataset_name, "real"):
        return H5_DATASETS[args.dataset_name], common_kwargs
    if _has_flat_h5_dataset(args.dataset_root, args.dataset_name):
        return H5_DATASETS[args.dataset_name], common_kwargs

    hf_root = _find_hf_dataset_root(args)
    if hf_root is not None:
        import data.fluid_hf_dataset as fluid_hf_dataset

        args.dataset_root = hf_root
        _validate_hf_files(args.dataset_root, args.dataset_name, "real", ["test"])
        _validate_hf_files(
            args.dataset_root, args.dataset_name, args.train_data_type, ["train"]
        )
        dataset_class_name = HF_DATASET_CLASS_NAMES[args.dataset_name]
        DatasetClass = getattr(fluid_hf_dataset, dataset_class_name)
        logging.info(f"Using HF Arrow dataset from {args.dataset_root}")
        return DatasetClass, common_kwargs

    expected_h5 = os.path.join(args.dataset_root, args.dataset_name, "real")
    expected_hf = os.path.join(
        args.dataset_root, args.dataset_name, "hf_dataset", "real"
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
    args = normalize_project_paths(args)
    if args.pred_mode is None:
        args.pred_mode = getattr(args, "predict_mode", None) or "direct"
    else:
        args.predict_mode = args.pred_mode
    device = torch.device(f"cuda:{args.gpu}" if torch.cuda.is_available() else "cpu")
    set_seed(args.seed)

    current_time = datetime.datetime.now().strftime("%Y-%m-%d_%H-%M-%S")
    exp_path = os.path.join(
        args.results_path, args.model_name, args.exp_name + "_eval", f"{current_time}"
    )
    os.makedirs(exp_path, exist_ok=True)

    # Setup logging
    _ = setup_logging(exp_path, is_train=False)
    logging.info(f"args: {args}")

    DatasetClass, common_kwargs = _select_dataset_class(args)

    test_dataset = DatasetClass(
        dataset_name=args.dataset_name,
        dataset_root=args.dataset_root,
        mode="test",
        N_autoregressive=1,
        dataset_type="real",
        **common_kwargs,
    )
    train_dataset = DatasetClass(
        dataset_name=args.dataset_name,
        dataset_root=args.dataset_root,
        mode="train",
        dataset_type=args.train_data_type,
        mask_prob=args.mask_prob,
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

    test_dataloader = torch.utils.data.DataLoader(
        test_dataset,
        batch_size=args.test_batch_size,
        shuffle=False,
        pin_memory=True,
        num_workers=args.num_workers,
    )
    logging.info(f"Data loaded from {test_dataset.dataset_path}")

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
    logging.info(f"Data normalizer: {args.normalizer}")

    # Setup model
    model = load_model(train_dataset, device=device, **vars(args))
    num_params = sum(p.numel() for p in model.parameters())
    logging.info(f"Number of parameters: {num_params}")

    meta_data = model.load_checkpoint(args.checkpoint_path, device)
    logging.info(f"Checkpoint {args.checkpoint_path} loaded.")

    start_time = time.time()

    logging.info(f"Start testing on {device}")
    model.eval()
    normalized_test_loss = 0.0

    pred_list, target_list = [], []
    probe_error_list = []
    with torch.no_grad():
        for batch_idx, (input, target) in enumerate(tqdm.tqdm(test_dataloader)):
            b = input.size(0)
            if "unmeasured_c" not in locals():
                unmeasured_c = 0
                for c_ in range(target.shape[-1]):
                    if torch.all(target[..., c_] == 0):
                        unmeasured_c += 1
            c = target.shape[-1] - unmeasured_c

            input, target = data_normalizer.preprocess(input, target)

            pred = predict_sequence(
                model,
                input,
                pred_mode=args.pred_mode,
                debug=args.debug_shapes and batch_idx == 0,
            )
            if pred.shape[-1] != target.shape[-1]:
                pred = pred[..., : target.shape[-1]]
            assert pred.shape == target.shape, (
                f"Prediction shape {tuple(pred.shape)} must match target shape "
                f"{tuple(target.shape)}."
            )
            normalized_test_loss += (
                mse_loss(pred[..., :c], target[..., :c]).reshape(b, -1).mean().item()
            )

            _, pred = data_normalizer.postprocess(input, pred)
            _, target = data_normalizer.postprocess(input, target)

            if batch_idx == 0 and args.N_plot > 0:
                plot_result(pred, target, exp_path, args.N_plot, unmeasured_c)
                # assert False, "Finish plotting"

            if hasattr(args, "probe_diagnostic") and args.probe_diagnostic:
                if batch_idx == 0:
                    probe_error_list_ = probe_diagnostic(
                        pred,
                        target,
                        test_dataset.d,
                        test_dataset.center_x,
                        test_dataset.center_y,
                        test_dataset.sub_s_real,
                        N_plot=args.N_plot_probe,
                        exp_path=exp_path,
                    )
                else:
                    probe_error_list_ = probe_diagnostic(
                        pred,
                        target,
                        test_dataset.d,
                        test_dataset.center_x,
                        test_dataset.center_y,
                        test_dataset.sub_s_real,
                    )
                probe_error_list.extend(probe_error_list_)

            pred_list.append(pred.cpu())
            target_list.append(target.cpu())

        normalized_test_loss /= len(test_dataloader)
        eval_batch_size = torch.cat(pred_list, dim=0).shape[0]
        (
            test_rmse,
            test_mae,
            test_rel_l2_error,
            test_r2,
            test_ke_error,
            test_f_error,
            test_low_f_error,
            test_mid_f_error,
            test_high_f_error,
            test_rel_low_f_error,
            test_rel_mid_f_error,
            test_rel_high_f_error,
            test_freq_error,
        ) = eval_metrics(
            torch.cat(pred_list, dim=0),
            torch.cat(target_list, dim=0),
            c,
            eval_batch_size,
        )

        logging.info(
            f"Test results: \n"
            + f"normalized mse loss: {normalized_test_loss:.8f}, rmse: {test_rmse:.8f}, mae: {test_mae:.8f}, rel l2 error: "
            + f"{test_rel_l2_error:.8f}, r2: {test_r2:.8f}, ke error: {test_ke_error:.8f}, f error: {test_f_error:.8f}, "
            + f"low f error: {test_low_f_error:.8f}, mid f error: {test_mid_f_error:.8f}, high f error: {test_high_f_error:.8f}, "
            + f"rel low f error: {test_rel_low_f_error:.8f}, rel mid f error: {test_rel_mid_f_error:.8f}, rel high f error: "
            + f"{test_rel_high_f_error:.8f}, freq error: {test_freq_error:.8f}"
        )

        if hasattr(args, "probe_diagnostic") and args.probe_diagnostic:
            probe_error = np.mean(probe_error_list)
            logging.info(f"Probe based diagnostic: {probe_error:.8f}")

    end_time = time.time()
    logging.info(f"Testing complete, time cost is {(end_time-start_time)/60:.2f} min")
    logging.info(f"Results saved at {exp_path}")
