import logging

import torch

from utils.metrics import mse_loss


VALID_PRED_MODES = (
    "direct",
    "residual",
    "td_residual",
    "td2_residual",
    "gated_td_residual",
    "typed_gated_td_residual",
    "flow_warp_residual",
    "feature_warp_residual",
    
)


def validate_pred_mode(pred_mode):
    if pred_mode not in VALID_PRED_MODES:
        raise ValueError(f"Invalid pred_mode {pred_mode}. Choose from {VALID_PRED_MODES}.")


def build_model_input(input_seq, pred_mode, debug=False):
    """Build model input using the repository tensor layout [B, T, H, W, C]."""
    validate_pred_mode(pred_mode)
    diffs = None
    accels = None
    if pred_mode not in (
        "td_residual",
        "td2_residual",
        "gated_td_residual",
        "typed_gated_td_residual",
        "flow_warp_residual",
        "feature_warp_residual",
    ):
        model_input = input_seq
    elif pred_mode in (
        "td_residual",
        "gated_td_residual",
        "typed_gated_td_residual",
        "flow_warp_residual",
        "feature_warp_residual",
    ):
        diffs = input_seq[:, 1:] - input_seq[:, :-1]
        zero_diff = torch.zeros_like(input_seq[:, :1])
        diffs = torch.cat([zero_diff, diffs], dim=1)
        model_input = torch.cat([input_seq, diffs], dim=-1)
    else:
        diffs = input_seq[:, 1:] - input_seq[:, :-1]
        accels = diffs[:, 1:] - diffs[:, :-1]

        def flatten_time_channels(seq):
            b, t, h, w, c = seq.shape
            return seq.permute(0, 2, 3, 1, 4).reshape(b, 1, h, w, t * c)

        model_input = torch.cat(
            [
                flatten_time_channels(input_seq),
                flatten_time_channels(diffs),
                flatten_time_channels(accels),
            ],
            dim=-1,
        )

    if debug:
        logging.info(
            "Prediction shapes: input_seq=%s, diffs=%s, accels=%s, model_input=%s",
            tuple(input_seq.shape),
            None if diffs is None else tuple(diffs.shape),
            None if accels is None else tuple(accels.shape),
            tuple(model_input.shape),
        )
    return model_input


def residual_to_states(delta_pred, input_seq):
    last_u = input_seq[:, -1:, ..., : delta_pred.shape[-1]]
    return last_u + torch.cumsum(delta_pred, dim=1)


def predict_sequence(model, input_seq, pred_mode="direct", debug=False, return_aux=False):
    """Predict the full future sequence without autoregressive feedback."""
    model_input = build_model_input(input_seq, pred_mode, debug=debug)
    model_output = model(model_input)
    aux_output = {}
    if isinstance(model_output, dict):
        aux_output = {
            key: value
            for key, value in model_output.items()
            if key != "pred"
        }
        model_output = model_output["pred"]

    if pred_mode in (
        "direct",
        "gated_td_residual",
        "typed_gated_td_residual",
        "flow_warp_residual",
        "feature_warp_residual",
    ):
        pred_seq = model_output
    elif pred_mode in ("residual", "td_residual", "td2_residual"):
        pred_seq = residual_to_states(model_output, input_seq)
    else:
        validate_pred_mode(pred_mode)

    if debug:
        logging.info(
            "Prediction shapes: model_output=%s, pred_seq=%s",
            tuple(model_output.shape),
            tuple(pred_seq.shape),
        )
        if aux_output:
            logging.info(
                "Gated TD-Residual aux shapes: %s",
                {
                    key: tuple(value.shape)
                    for key, value in aux_output.items()
                    if torch.is_tensor(value)
                },
            )
    if return_aux:
        return {"pred": pred_seq, **aux_output}
    return pred_seq


def prediction_loss(model, input_seq, target_seq, pred_mode="direct", c=None, debug=False):
    pred_seq = predict_sequence(model, input_seq, pred_mode=pred_mode, debug=debug)
    assert pred_seq.shape == target_seq.shape, (
        f"Prediction shape {tuple(pred_seq.shape)} must match target shape "
        f"{tuple(target_seq.shape)}."
    )
    if c is None:
        return mse_loss(pred_seq, target_seq)
    return mse_loss(pred_seq[..., :c], target_seq[..., :c])
