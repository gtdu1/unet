import argparse
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import torch

from data.shallow_water_dataset import ShallowWaterDataset
from utils.utils import add_args_from_config, normalize_project_paths, set_seed


CHANNEL_NAMES = ("u", "v")


def parse_args():
    parser = argparse.ArgumentParser(
        description="Visualize input/target windows from the diff-react HDF5 dataset."
    )
    parser.add_argument("--config", type=str, default="configs/diff_react/unet.yaml")
    parser.add_argument("--mode", type=str, default="train", choices=("train", "val", "test"))
    parser.add_argument("--sample_idx", type=int, default=0)
    parser.add_argument(
        "--sample_indices",
        type=int,
        nargs="*",
        default=None,
        help="Visualize multiple samples in one run. Overrides --sample_idx when set.",
    )
    parser.add_argument("--channels", type=int, nargs="*", default=None)
    parser.add_argument("--max_frames", type=int, default=8)
    parser.add_argument("--output_dir", type=str, default="outputs/diff_react_visualization")
    parser.add_argument("--dpi", type=int, default=160)
    parser.add_argument("--make_gif", action="store_true")
    parser.add_argument("--gif_fps", type=float, default=4.0)
    parser.add_argument(
        "--visualize_delta",
        action="store_true",
        help="Also visualize temporal changes x[t+1] - x[t] over the selected window.",
    )
    parser.add_argument(
        "--delta_cmap",
        type=str,
        default="coolwarm",
        help="Matplotlib colormap for signed temporal differences.",
    )
    parser.add_argument(
        "--per_frame_delta_scale",
        action="store_true",
        help="Scale each delta frame independently instead of using one symmetric range.",
    )
    parser.add_argument(
        "--per_frame_scale",
        action="store_true",
        help="Scale each frame independently in overview plots to reveal weak late-time structures.",
    )
    parser.add_argument(
        "--diagnose_transient",
        action="store_true",
        help="Save a comparison plot of spatial variation across selected samples.",
    )
    return parser.parse_args()


def build_dataset(args):
    in_step = getattr(args, "input_steps", None) or getattr(args, "in_step", 20)
    out_step = getattr(args, "pred_steps", None) or getattr(args, "out_step", 20)
    return ShallowWaterDataset(
        dataset_name=args.dataset_name,
        dataset_root=args.dataset_root,
        dataset_type=getattr(args, "train_data_type", "numerical"),
        mode=args.mode,
        in_step=in_step,
        out_step=out_step,
        interval=args.interval,
        train_ratio=args.train_ratio,
        val_ratio=args.val_ratio,
        test_ratio=args.test_ratio,
        mat_file=args.mat_file,
        sub_s=args.sub_s,
    )


def select_frame_indices(n_frames, max_frames):
    if max_frames <= 0 or max_frames >= n_frames:
        return list(range(n_frames))
    return np.linspace(0, n_frames - 1, max_frames, dtype=int).tolist()


def channel_label(channel):
    if channel < len(CHANNEL_NAMES):
        return CHANNEL_NAMES[channel]
    return f"channel_{channel}"


def save_overview(
    sequence,
    in_step,
    channels,
    frame_indices,
    sample_meta,
    output_path,
    dpi,
    per_frame_scale=False,
):
    n_rows = len(channels)
    n_cols = len(frame_indices)
    fig, axes = plt.subplots(
        n_rows,
        n_cols,
        figsize=(2.25 * n_cols, 2.35 * n_rows),
        squeeze=False,
        constrained_layout=True,
    )

    for row, channel in enumerate(channels):
        values = sequence[..., channel]
        global_vmin = float(values.min())
        global_vmax = float(values.max())
        for col, frame_idx in enumerate(frame_indices):
            ax = axes[row, col]
            if per_frame_scale:
                vmin = float(values[frame_idx].min())
                vmax = float(values[frame_idx].max())
            else:
                vmin = global_vmin
                vmax = global_vmax
            im = ax.imshow(values[frame_idx], origin="lower", cmap="viridis", vmin=vmin, vmax=vmax)
            stage = "input" if frame_idx < in_step else "target"
            ax.set_title(f"{channel_label(channel)} | {stage} t={frame_idx}", fontsize=8)
            ax.set_xticks([])
            ax.set_yticks([])
            fig.colorbar(im, ax=ax, fraction=0.046, pad=0.02)

    fig.suptitle(sample_meta, fontsize=11)
    fig.savefig(output_path, dpi=dpi)
    plt.close(fig)


def symmetric_limits(values):
    vmax = float(np.max(np.abs(values)))
    if vmax == 0.0:
        vmax = 1.0
    return -vmax, vmax


def save_delta_overview(
    delta_sequence,
    in_step,
    channels,
    frame_indices,
    sample_meta,
    output_path,
    dpi,
    cmap="coolwarm",
    per_frame_scale=False,
):
    n_rows = len(channels)
    n_cols = len(frame_indices)
    fig, axes = plt.subplots(
        n_rows,
        n_cols,
        figsize=(2.35 * n_cols, 2.45 * n_rows),
        squeeze=False,
        constrained_layout=True,
    )

    for row, channel in enumerate(channels):
        values = delta_sequence[..., channel]
        global_vmin, global_vmax = symmetric_limits(values)
        for col, frame_idx in enumerate(frame_indices):
            ax = axes[row, col]
            if per_frame_scale:
                vmin, vmax = symmetric_limits(values[frame_idx])
            else:
                vmin, vmax = global_vmin, global_vmax
            im = ax.imshow(values[frame_idx], origin="lower", cmap=cmap, vmin=vmin, vmax=vmax)
            source_t = frame_idx
            target_t = frame_idx + 1
            stage = "input" if target_t < in_step else "target"
            if source_t < in_step <= target_t:
                stage = "split"
            ax.set_title(
                f"d{channel_label(channel)} | {stage} t={source_t}->{target_t}",
                fontsize=8,
            )
            ax.set_xticks([])
            ax.set_yticks([])
            fig.colorbar(im, ax=ax, fraction=0.046, pad=0.02)

    fig.suptitle(sample_meta, fontsize=11)
    fig.savefig(output_path, dpi=dpi)
    plt.close(fig)


def save_delta_stats(delta_sequence, in_step, channels, sample_meta, output_path, dpi):
    time_axis = np.arange(delta_sequence.shape[0])
    fig, axes = plt.subplots(
        len(channels),
        1,
        figsize=(9.5, 2.9 * len(channels)),
        squeeze=False,
        constrained_layout=True,
    )

    for row, channel in enumerate(channels):
        values = delta_sequence[..., channel]
        abs_values = np.abs(values)
        mean_abs = abs_values.mean(axis=(1, 2))
        rms = np.sqrt(np.mean(values**2, axis=(1, 2)))
        p95_abs = np.percentile(abs_values, 95, axis=(1, 2))
        ax = axes[row, 0]
        ax.plot(time_axis, mean_abs, linewidth=1.8, label="mean |delta|")
        ax.plot(time_axis, rms, linewidth=1.8, label="rms delta")
        ax.plot(time_axis, p95_abs, linewidth=1.5, label="p95 |delta|")
        ax.axvline(in_step - 1.5, color="#d62728", linestyle="--", linewidth=1.2, label="input/target split")
        ax.set_title(f"d{channel_label(channel)} temporal change magnitude")
        ax.set_xlabel("delta frame t -> t+1")
        ax.set_ylabel("change magnitude")
        ax.grid(alpha=0.25)
        ax.legend(loc="best", fontsize=8)

    fig.suptitle(sample_meta, fontsize=11)
    fig.savefig(output_path, dpi=dpi)
    plt.close(fig)


def save_transient_diagnosis(sample_records, channels, output_path, dpi):
    fig, axes = plt.subplots(
        len(channels),
        1,
        figsize=(9.5, 2.9 * len(channels)),
        squeeze=False,
        constrained_layout=True,
    )

    for row, channel in enumerate(channels):
        ax = axes[row, 0]
        for record in sample_records:
            sequence = record["sequence"]
            values = sequence[..., channel]
            spread = np.percentile(values, 95, axis=(1, 2)) - np.percentile(values, 5, axis=(1, 2))
            label = (
                f"sample={record['sample_idx']}, sim={record['sim_id']}, "
                f"time={record['time_id']}"
            )
            ax.plot(np.arange(sequence.shape[0]), spread, linewidth=1.8, label=label)

        ax.set_title(f"{channel_label(channel)} spatial spread over window")
        ax.set_xlabel("window frame")
        ax.set_ylabel("p95 - p05")
        ax.grid(alpha=0.25)
        ax.legend(loc="best", fontsize=8)

    fig.suptitle("diff-react transient diagnosis", fontsize=12)
    fig.savefig(output_path, dpi=dpi)
    plt.close(fig)


def load_sample(dataset, sample_idx):
    if sample_idx < 0 or sample_idx >= len(dataset):
        raise IndexError(f"sample_idx must be in [0, {len(dataset) - 1}], got {sample_idx}.")
    inputs, targets = dataset[sample_idx]
    sequence = torch.cat((inputs, targets), dim=0).cpu().numpy()
    sim_id, time_id = dataset.samples[sample_idx]
    return {
        "sample_idx": sample_idx,
        "inputs": inputs,
        "targets": targets,
        "sequence": sequence,
        "sim_id": sim_id,
        "time_id": time_id,
    }


def save_channel_stats(sequence, in_step, channels, sample_meta, output_path, dpi):
    time_axis = np.arange(sequence.shape[0])
    fig, axes = plt.subplots(
        len(channels),
        1,
        figsize=(9, 2.6 * len(channels)),
        squeeze=False,
        constrained_layout=True,
    )

    for row, channel in enumerate(channels):
        values = sequence[..., channel]
        mean = values.mean(axis=(1, 2))
        p05 = np.percentile(values, 5, axis=(1, 2))
        p95 = np.percentile(values, 95, axis=(1, 2))
        ax = axes[row, 0]
        ax.plot(time_axis, mean, color="#1f77b4", linewidth=1.8, label="spatial mean")
        ax.fill_between(time_axis, p05, p95, color="#1f77b4", alpha=0.18, label="5%-95%")
        ax.axvline(in_step - 0.5, color="#d62728", linestyle="--", linewidth=1.2, label="input/target split")
        ax.set_title(channel_label(channel))
        ax.set_xlabel("window frame")
        ax.set_ylabel("value")
        ax.grid(alpha=0.25)
        ax.legend(loc="best", fontsize=8)

    fig.suptitle(sample_meta, fontsize=11)
    fig.savefig(output_path, dpi=dpi)
    plt.close(fig)


def save_gif(sequence, in_step, channels, output_dir, stem, fps):
    try:
        import imageio.v2 as imageio
    except ImportError as exc:
        raise RuntimeError("Install imageio or run without --make_gif.") from exc

    for channel in channels:
        values = sequence[..., channel]
        vmin = float(values.min())
        vmax = float(values.max())
        frames = []
        for frame_idx in range(sequence.shape[0]):
            fig, ax = plt.subplots(figsize=(4, 4), constrained_layout=True)
            ax.imshow(values[frame_idx], origin="lower", cmap="viridis", vmin=vmin, vmax=vmax)
            stage = "input" if frame_idx < in_step else "target"
            ax.set_title(f"{channel_label(channel)} | {stage} t={frame_idx}")
            ax.set_xticks([])
            ax.set_yticks([])
            fig.canvas.draw()
            image = np.asarray(fig.canvas.buffer_rgba())[..., :3].copy()
            frames.append(image)
            plt.close(fig)

        gif_path = output_dir / f"{stem}_{channel_label(channel)}.gif"
        imageio.mimsave(gif_path, frames, fps=fps)


def save_delta_gif(delta_sequence, in_step, channels, output_dir, stem, fps, cmap):
    try:
        import imageio.v2 as imageio
    except ImportError as exc:
        raise RuntimeError("Install imageio or run without --make_gif.") from exc

    for channel in channels:
        values = delta_sequence[..., channel]
        vmin, vmax = symmetric_limits(values)
        frames = []
        for frame_idx in range(delta_sequence.shape[0]):
            fig, ax = plt.subplots(figsize=(4, 4), constrained_layout=True)
            ax.imshow(values[frame_idx], origin="lower", cmap=cmap, vmin=vmin, vmax=vmax)
            target_t = frame_idx + 1
            stage = "input" if target_t < in_step else "target"
            if frame_idx < in_step <= target_t:
                stage = "split"
            ax.set_title(f"d{channel_label(channel)} | {stage} t={frame_idx}->{target_t}")
            ax.set_xticks([])
            ax.set_yticks([])
            fig.canvas.draw()
            image = np.asarray(fig.canvas.buffer_rgba())[..., :3].copy()
            frames.append(image)
            plt.close(fig)

        gif_path = output_dir / f"{stem}_delta_{channel_label(channel)}.gif"
        imageio.mimsave(gif_path, frames, fps=fps)


def main():
    args = parse_args()
    args = add_args_from_config(args)
    args = normalize_project_paths(args)
    set_seed(getattr(args, "seed", 0))

    dataset = build_dataset(args)
    if len(dataset) == 0:
        raise ValueError(f"No samples found for mode={args.mode}.")

    sample_indices = args.sample_indices if args.sample_indices is not None else [args.sample_idx]
    sample_records = [load_sample(dataset, sample_idx) for sample_idx in sample_indices]

    first_record = sample_records[0]
    inputs = first_record["inputs"]
    targets = first_record["targets"]
    sequence = first_record["sequence"]
    in_step = inputs.shape[0]
    n_channels = sequence.shape[-1]
    channels = args.channels if args.channels is not None else list(range(n_channels))
    invalid_channels = [channel for channel in channels if channel < 0 or channel >= n_channels]
    if invalid_channels:
        raise ValueError(f"Invalid channels {invalid_channels}; dataset has {n_channels} channels.")

    output_dir = Path(args.output_dir).expanduser().resolve()
    output_dir.mkdir(parents=True, exist_ok=True)

    saved_paths = []
    for record in sample_records:
        sample_idx = record["sample_idx"]
        sim_id = record["sim_id"]
        time_id = record["time_id"]
        sequence = record["sequence"]
        stem = f"{args.mode}_sample{sample_idx}_sim{sim_id}_t{time_id}"
        sample_meta = (
            f"diff-react {args.mode} sample={sample_idx}, sim={sim_id}, "
            f"time={time_id}, shape={tuple(sequence.shape)}"
        )
        frame_indices = select_frame_indices(sequence.shape[0], args.max_frames)
        delta_sequence = sequence[1:] - sequence[:-1]
        delta_frame_indices = select_frame_indices(delta_sequence.shape[0], args.max_frames)

        overview_path = output_dir / f"{stem}_overview.png"
        stats_path = output_dir / f"{stem}_stats.png"
        save_overview(
            sequence,
            in_step,
            channels,
            frame_indices,
            sample_meta,
            overview_path,
            args.dpi,
            per_frame_scale=args.per_frame_scale,
        )
        save_channel_stats(sequence, in_step, channels, sample_meta, stats_path, args.dpi)
        saved_paths.extend([overview_path, stats_path])
        if args.visualize_delta:
            delta_meta = (
                f"diff-react delta {args.mode} sample={sample_idx}, sim={sim_id}, "
                f"time={time_id}, delta_shape={tuple(delta_sequence.shape)}"
            )
            delta_overview_path = output_dir / f"{stem}_delta_overview.png"
            delta_stats_path = output_dir / f"{stem}_delta_stats.png"
            save_delta_overview(
                delta_sequence,
                in_step,
                channels,
                delta_frame_indices,
                delta_meta,
                delta_overview_path,
                args.dpi,
                cmap=args.delta_cmap,
                per_frame_scale=args.per_frame_delta_scale,
            )
            save_delta_stats(delta_sequence, in_step, channels, delta_meta, delta_stats_path, args.dpi)
            saved_paths.extend([delta_overview_path, delta_stats_path])
        if args.make_gif:
            save_gif(sequence, in_step, channels, output_dir, stem, args.gif_fps)
            if args.visualize_delta:
                save_delta_gif(
                    delta_sequence,
                    in_step,
                    channels,
                    output_dir,
                    stem,
                    args.gif_fps,
                    args.delta_cmap,
                )

    print(f"Dataset samples: {len(dataset)}")
    print(f"Input shape: {tuple(first_record['inputs'].shape)}")
    print(f"Target shape: {tuple(first_record['targets'].shape)}")
    for path in saved_paths:
        print(f"Saved: {path}")

    if args.diagnose_transient and len(sample_records) > 1:
        sample_part = "_".join(str(record["sample_idx"]) for record in sample_records)
        diagnosis_path = output_dir / f"{args.mode}_samples{sample_part}_transient_diagnosis.png"
        save_transient_diagnosis(sample_records, channels, diagnosis_path, args.dpi)
        print(f"Saved transient diagnosis: {diagnosis_path}")
    if args.make_gif:
        print(f"Saved GIFs under: {output_dir}")


if __name__ == "__main__":
    main()
