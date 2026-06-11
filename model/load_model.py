import logging
from utils.prediction import validate_pred_mode


# 接受训练数据集、设备（默认CPU）以及关键字参数（通常是从配置/命令行解析出的参数字典）。
def load_model(train_dataset, device="cpu", **kwargs):
    # 获取模型名称，并检查是否为支持的类型，否则报错。
    model_name = kwargs["model_name"]
    if model_name not in ("unet", "gunet", "transolver", "wdno"):
        raise ValueError(
            "Unsupported model. Set `model_name` to `unet`, `gunet`, `transolver`, or `wdno` in the config."
        )
    # 取数据集的第一个样本，获取输入和目标的形状。注释表明形状为 (T, S, S, C) 即时间步、空间分辨率、通道数。
    input, target = train_dataset[0]  # T, S, S, C
    input_shape = input.shape
    output_shape = target.shape
    # 从关键字参数中获取预测模式，如果未指定则默认 'direct'，然后调用验证函数检查模式是否合法。
    pred_mode = kwargs.get("predict_mode") or kwargs.get("pred_mode") or "direct"
    validate_pred_mode(pred_mode)

    # 定义门控模式和包含时间差分的模式列表，用于后续逻辑。
    gated_modes = ("gated_td_residual", "typed_gated_td_residual")
    temporal_difference_modes = (*gated_modes, "flow_warp_residual")
    # 限制某些高级预测模式（门控、光流扭曲）只能用于 U-Net 模型，其他模型不支持。
    if model_name not in ("unet",) and pred_mode in gated_modes:
        raise ValueError(f"{pred_mode} is currently implemented for U-Net only.")
    if model_name not in ("unet",) and pred_mode == "flow_warp_residual":
        raise ValueError(f"{pred_mode} is currently implemented for U-Net only.")
    # 接下来决定输入通道数 channels，这取决于预测模式：
    # 对于时间差分模式（包括 td_residual、门控和 flow_warp_residual），输入通道数会翻倍（可能因为拼接了当前帧和差分帧）。
    #   td2_residual 模式则计算一个更复杂的通道数（看起来是二阶差分相关）。否则通道数就是原始输入通道数。
    if pred_mode in ("td_residual", *temporal_difference_modes):
        channels = input_shape[-1] * 2
    elif pred_mode == "td2_residual":
        channels = input_shape[-1] * (
            input_shape[0] + input_shape[0] - 1 + input_shape[0] - 2
        )
    else:
        channels = input_shape[-1]
    # 记录日志。
    logging.info(
        f"Loading model {model_name} with input shape {input_shape} and output shape {output_shape}"
    )
    # input: [bz, t, x, y, c_in]
    # output: [bz, t, x, y, c_out]
    # 根据 model_name 分支构建模型：
    # 1\WDNO 是一种小波扩散模型，只支持直接预测。要求输出时间步数是输入时间步数的整数倍。
    # 计算 WDNO 的 状态通道数。输入通道 + 每个输入时间步对应的输出通道总和，然后乘以8作为 denoiser 的通道数
    # 构建一个 U-Net 3D 作为去噪器（这里用的 Unet3d 是从 model.wdno_libs.unet 导入的，可能和标准 U-Net 不同，专门用于 WDNO）。
    if model_name == "wdno":
        if pred_mode != "direct":
            raise ValueError("`wdno` only supports `pred_mode: direct`.")
        from model.wdno import WDNO
        from model.wdno_libs.unet import Unet3d

        if output_shape[0] % input_shape[0] != 0:
            raise ValueError(
                "`wdno` expects output time steps to be a multiple of input time steps "
                f"for the original packing logic, got {input_shape[0]} -> {output_shape[0]}."
            )
        wdno_state_channels = (
            input_shape[-1] + output_shape[-1] * output_shape[0] // input_shape[0]
        )
        wdno_channels = wdno_state_channels * 8
        denoiser = Unet3d(
            dim=kwargs.get("dim", 256),
            out_channels=wdno_channels,
            dim_mults=kwargs.get("dim_mults", (1, 2)),
            channels=wdno_channels,
        ).to(device)
        model = WDNO(
            denoiser,
            train_dataset=train_dataset,
            dataset_root=kwargs["dataset_root"],
            dataset_name=kwargs["dataset_name"],
            wave_type=kwargs.get("wave_type", "bior1.3"),
            pad_mode=kwargs.get("pad_mode", "zero"),
            loss_type=kwargs.get("loss_type", "l2"),
            timesteps=kwargs.get("timesteps", 1000),
            beta_schedule=kwargs.get("beta_schedule", "sigmoid"),
            sampling_timesteps=kwargs.get("sampling_timesteps", None),
            ddim_sampling_eta=kwargs.get("ddim_sampling_eta", 0.0),
        ).to(device)
    # 2. unet 或 gunet 模型：
    # gunet 是另一种 U-Net 实现，只支持 direct 预测。标准 unet 支持其他模式。
    elif model_name in ("unet", "gunet"):
        if model_name == "gunet":
            from model.gunet import Unet3d
        else:
            from model.unet import Unet3d

        if model_name == "gunet" and pred_mode != "direct":
            raise ValueError(
                "`gunet` mirrors the RealPDEBench U-Net and only supports `pred_mode: direct`."
            )

        model_kwargs = {
            "dim": input_shape[1],
            "out_channels": output_shape[-1],
            "dim_mults": kwargs["dim_mults"],
            "channels": channels,
            "in_time": input_shape[0],
            "out_time": output_shape[0],
        }
        if model_name != "gunet":
            model_kwargs.update(
                {
                    "pred_mode": pred_mode,
                    "gate_channels": kwargs.get("gate_channels", 1),
                    "return_gate": kwargs.get("return_gate", False),
                    "gate_bias_init": kwargs.get("gate_bias_init", 1.0),
                    "use_temporal_difference": kwargs.get(
                        "use_temporal_difference",
                        pred_mode in ("td_residual", *temporal_difference_modes),
                    ),
                    "fixed_gate_value": kwargs.get("fixed_gate_value", None),
                }
            )

        model = Unet3d(**model_kwargs).to(device)

    # 3. transolver 模型：
    # Transolver3D 是另一种模型，参数包括输入输出通道、时间步、空间尺寸、网络层数、隐藏维度等。
    else:
        from model.transolver import Transolver3D

        model = Transolver3D(
            in_channels=channels,
            out_channels=output_shape[-1],
            in_time=input_shape[0],
            out_time=output_shape[0],
            height=input_shape[1],
            width=input_shape[2],
            n_layers=kwargs.get("transolver_layers", 5),
            n_hidden=kwargs.get("transolver_hidden", 256),
            dropout=kwargs.get("transolver_dropout", 0.0),
            n_head=kwargs.get("transolver_heads", 8),
            time_input=kwargs.get("transolver_time_input", False),
            act=kwargs.get("transolver_act", "gelu"),
            mlp_ratio=kwargs.get("transolver_mlp_ratio", 1),
            slice_num=kwargs.get("transolver_slice_num", 32),
            ref=kwargs.get("transolver_ref", 8),
            unified_pos=kwargs.get("transolver_unified_pos", False),
        ).to(device)
    model.pred_mode = pred_mode
    return model
