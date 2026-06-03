import logging

from utils.prediction import validate_pred_mode


def load_model(train_dataset, device='cpu', **kwargs):
    model_name = kwargs['model_name']
    if model_name not in ('unet', 'gunet', 'transolver'):
        raise ValueError("Unsupported model. Set `model_name` to `unet`, `gunet`, or `transolver` in the config.")

    input, target = train_dataset[0] # T, S, S, C
    input_shape = input.shape
    output_shape = target.shape
    pred_mode = kwargs.get('predict_mode') or kwargs.get('pred_mode') or 'direct'
    validate_pred_mode(pred_mode)
    if model_name not in ('unet',) and pred_mode == 'gated_td_residual':
        raise ValueError(f"{pred_mode} is currently implemented for U-Net only.")
    if pred_mode in ('td_residual', 'gated_td_residual'):
        channels = input_shape[-1] * 2
    elif pred_mode == 'td2_residual':
        channels = input_shape[-1] * (
            input_shape[0] + input_shape[0] - 1 + input_shape[0] - 2
        )
    else:
        channels = input_shape[-1]

    logging.info(f"Loading model {model_name} with input shape {input_shape} and output shape {output_shape}")
    # input: [bz, t, x, y, c_in]
    # output: [bz, t, x, y, c_out]
    if model_name in ('unet', 'gunet'):
        if model_name == 'gunet':
            from model.gunet import Unet3d
        else:
            from model.unet import Unet3d

        if model_name == 'gunet' and pred_mode != 'direct':
            raise ValueError("`gunet` mirrors the RealPDEBench U-Net and only supports `pred_mode: direct`.")

        model_kwargs = {
            'dim': input_shape[1],
            'out_channels': output_shape[-1],
            'dim_mults': kwargs['dim_mults'],
            'channels': channels,
            'in_time': input_shape[0],
            'out_time': output_shape[0],
        }
        if model_name == 'gunet':
            model_kwargs['block_type'] = kwargs.get('block_type', 'resnet')
            model_kwargs['convnext_expansion'] = kwargs.get('convnext_expansion', 4)
            model_kwargs['convnext_kernel_size'] = kwargs.get('convnext_kernel_size', (3, 7, 7))
            model_kwargs['use_difference_branch'] = kwargs.get('use_difference_branch', False)
            model_kwargs['difference_fusion'] = kwargs.get('difference_fusion', 'gated')
        else:
            model_kwargs.update({
                'pred_mode': pred_mode,
                'gate_channels': kwargs.get('gate_channels', 1),
                'return_gate': kwargs.get('return_gate', False),
                'gate_bias_init': kwargs.get('gate_bias_init', 1.0),
                'use_temporal_difference': kwargs.get(
                    'use_temporal_difference',
                    pred_mode in ('td_residual', 'gated_td_residual'),
                ),
                'fixed_gate_value': kwargs.get('fixed_gate_value', None),
            })

        model = Unet3d(**model_kwargs).to(device)
    else:
        from model.transolver import Transolver3D
        model = Transolver3D(
            in_channels=channels,
            out_channels=output_shape[-1],
            in_time=input_shape[0],
            out_time=output_shape[0],
            height=input_shape[1],
            width=input_shape[2],
            n_layers=kwargs.get('transolver_layers', 5),
            n_hidden=kwargs.get('transolver_hidden', 256),
            dropout=kwargs.get('transolver_dropout', 0.0),
            n_head=kwargs.get('transolver_heads', 8),
            time_input=kwargs.get('transolver_time_input', False),
            act=kwargs.get('transolver_act', 'gelu'),
            mlp_ratio=kwargs.get('transolver_mlp_ratio', 1),
            slice_num=kwargs.get('transolver_slice_num', 32),
            ref=kwargs.get('transolver_ref', 8),
            unified_pos=kwargs.get('transolver_unified_pos', False),
        ).to(device)
    model.pred_mode = pred_mode
    return model
