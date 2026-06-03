import torch
from torch import nn

from model.model import Model
from model.TRANSOLVER_libs.Transolver_Structured_Mesh_3D import Model as StructuredTransolver3D
from utils.prediction import prediction_loss


class Transolver3D(Model):
    """Adapter from project tensors [B, T, H, W, C] to Transolver structured 3D mesh."""

    def __init__(
        self,
        in_channels,
        out_channels,
        in_time,
        out_time,
        height,
        width,
        space_dim=3,
        n_layers=5,
        n_hidden=256,
        dropout=0.0,
        n_head=8,
        time_input=False,
        act="gelu",
        mlp_ratio=1,
        slice_num=32,
        ref=8,
        unified_pos=False,
    ):
        super().__init__()
        if space_dim != 3:
            raise ValueError("Transolver3D adapter expects space_dim=3 for [x, y, t] coordinates.")

        self.in_time = in_time
        self.out_time = out_time
        self.height = height
        self.width = width
        self.out_channels = out_channels
        self.time_input = time_input

        self.transolver = StructuredTransolver3D(
            space_dim=space_dim,
            n_layers=n_layers,
            n_hidden=n_hidden,
            dropout=dropout,
            n_head=n_head,
            Time_Input=time_input,
            act=act,
            mlp_ratio=mlp_ratio,
            fun_dim=in_channels,
            out_dim=out_channels,
            slice_num=slice_num,
            ref=ref,
            unified_pos=unified_pos,
            H=height,
            W=width,
            D=in_time,
        )
        self.time_project = (
            nn.Identity() if in_time == out_time else nn.Linear(in_time, out_time)
        )

    def _coords(self, batch_size, device, dtype):
        y = torch.linspace(0, 1, self.height, device=device, dtype=dtype)
        x = torch.linspace(0, 1, self.width, device=device, dtype=dtype)
        t = torch.linspace(0, 1, self.in_time, device=device, dtype=dtype)
        yy, xx, tt = torch.meshgrid(y, x, t, indexing="ij")
        coords = torch.stack((yy, xx, tt), dim=-1)
        return coords.unsqueeze(0).expand(batch_size, -1, -1, -1, -1)

    def forward(self, x):
        # x: [B, T, H, W, C]
        if x.ndim != 5:
            raise ValueError(f"Expected input shape [B, T, H, W, C], got {tuple(x.shape)}")
        b, t, h, w, c = x.shape
        if (t, h, w) != (self.in_time, self.height, self.width):
            raise ValueError(
                "Transolver3D was initialized for "
                f"[T={self.in_time}, H={self.height}, W={self.width}], "
                f"but got [T={t}, H={h}, W={w}]."
            )

        coords = self._coords(b, x.device, x.dtype)
        fx = x.permute(0, 2, 3, 1, 4).reshape(b, h * w * t, c)
        time = None
        if self.time_input:
            time = torch.zeros(b, device=x.device, dtype=x.dtype)

        y = self.transolver(coords, fx=fx, T=time)
        y = y.permute(0, 3, 1, 2, 4)  # [B, T, H, W, C]

        if self.in_time != self.out_time:
            y = y.permute(0, 2, 3, 4, 1)
            y = self.time_project(y)
            y = y.permute(0, 4, 1, 2, 3)
        return y

    def train_loss(self, input, target):
        return prediction_loss(self, input, target, getattr(self, "pred_mode", "direct"))
