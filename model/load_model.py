import logging


def load_model(train_dataset, device='cpu', **kwargs):
    model_name = kwargs['model_name']
    if model_name != 'unet':
        raise ValueError("Only the U-Net model is supported. Set `model_name: unet` in the config.")

    input, target = train_dataset[0] # T, S, S, C
    input_shape = input.shape
    output_shape = target.shape

    logging.info(f"Loading model {model_name} with input shape {input_shape} and output shape {output_shape}")
    # input: [bz, t, x, y, c_in]
    # output: [bz, t, x, y, c_out]
    from model.unet import Unet3d
    model = Unet3d(
        dim=input_shape[1],
        out_channels=output_shape[-1],
        dim_mults=kwargs['dim_mults'],
        channels=input_shape[-1],
        in_time=input_shape[0],
        out_time=output_shape[0],
    ).to(device)
    return model
