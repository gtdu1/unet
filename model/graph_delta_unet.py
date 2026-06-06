import torch
from torch import nn
import torch.nn.functional as F

from model.model import Model
from model.unet import Unet3d
from utils.metrics import mse_loss


def _make_laplacian_kernel(channels, device, dtype):
    kernel = torch.tensor(
        [[0.0, 1.0, 0.0], [1.0, -4.0, 1.0], [0.0, 1.0, 0.0]],
        device=device,
        dtype=dtype,
    )
    return kernel.view(1, 1, 3, 3).repeat(channels, 1, 1, 1)


def grid_laplacian(x):
    """Apply a fixed 4-neighbor graph Laplacian on [B, T, H, W, C]."""
    b, t, h, w, c = x.shape
    y = x.permute(0, 1, 4, 2, 3).reshape(b * t, c, h, w)
    kernel = _make_laplacian_kernel(c, y.device, y.dtype)
    y = F.pad(y, (1, 1, 1, 1), mode="replicate")
    y = F.conv2d(y, kernel, groups=c)
    return y.reshape(b, t, c, h, w).permute(0, 1, 3, 4, 2)


class Conv3dResBlock(nn.Module):
    def __init__(self, channels):
        super().__init__()
        self.net = nn.Sequential(
            nn.GroupNorm(min(8, channels), channels),
            nn.SiLU(),
            nn.Conv3d(channels, channels, 3, padding=1),
            nn.GroupNorm(min(8, channels), channels),
            nn.SiLU(),
            nn.Conv3d(channels, channels, 3, padding=1),
        )

    def forward(self, x):
        return x + self.net(x)


def _default_attention_heads(channels, max_heads=4):
    for heads in range(min(max_heads, channels), 0, -1):
        if channels % heads == 0:
            return heads
    return 1


class PatchSimilarityGraphBlock(nn.Module):
    """Time-aware region graph block with local and top-k similarity edges."""

    def __init__(self, channels, patch_size=8, topk=6, num_layers=2):
        super().__init__()
        self.patch_size = patch_size
        self.topk = topk
        self.num_layers = num_layers
        self.query = nn.Linear(channels, channels, bias=False)
        self.key = nn.Linear(channels, channels, bias=False)
        self.value = nn.Linear(channels, channels, bias=False)
        self.local_proj = nn.Linear(channels, channels, bias=False)
        self.out = nn.Sequential(
            nn.Linear(channels * 3, channels),
            nn.SiLU(),
            nn.Linear(channels, channels),
        )
        self.norm = nn.LayerNorm(channels)
        self.temporal_norm = nn.LayerNorm(channels)
        self.temporal_attn = nn.MultiheadAttention(
            channels,
            num_heads=_default_attention_heads(channels),
            batch_first=True,
        )

    def _local_message(self, tokens, ph, pw):
        b, n, c = tokens.shape
        grid = tokens.reshape(b, ph, pw, c)
        acc = torch.zeros_like(grid)
        count = torch.zeros(b, ph, pw, 1, device=tokens.device, dtype=tokens.dtype)
        if ph > 1:
            acc[:, 1:] += grid[:, :-1]
            acc[:, :-1] += grid[:, 1:]
            count[:, 1:] += 1
            count[:, :-1] += 1
        if pw > 1:
            acc[:, :, 1:] += grid[:, :, :-1]
            acc[:, :, :-1] += grid[:, :, 1:]
            count[:, :, 1:] += 1
            count[:, :, :-1] += 1
        msg = acc / count.clamp_min(1.0)
        return msg.reshape(b, n, c)

    def _nonlocal_message(self, tokens):
        b, n, _ = tokens.shape
        q = F.normalize(self.query(tokens), dim=-1)
        k = F.normalize(self.key(tokens), dim=-1)
        v = self.value(tokens)
        sim = torch.matmul(q, k.transpose(1, 2))
        sim = sim.masked_fill(
            torch.eye(n, device=tokens.device, dtype=torch.bool).unsqueeze(0),
            -torch.finfo(sim.dtype).max,
        )
        k_top = min(self.topk, max(n - 1, 1))
        values, indices = torch.topk(sim, k=k_top, dim=-1)
        weights = torch.softmax(values, dim=-1)
        gather_index = indices.unsqueeze(-1).expand(-1, -1, -1, v.shape[-1])
        neighbors = torch.gather(
            v.unsqueeze(1).expand(-1, n, -1, -1), 2, gather_index
        )
        return (weights.unsqueeze(-1) * neighbors).sum(dim=2)

    def forward(self, x):
        b, c, t, h, w = x.shape
        if h % self.patch_size != 0 or w % self.patch_size != 0:
            raise ValueError(
                f"patch_size={self.patch_size} must divide feature map {(h, w)}."
            )
        ph, pw = h // self.patch_size, w // self.patch_size
        pooled = F.avg_pool3d(
            x,
            kernel_size=(1, self.patch_size, self.patch_size),
            stride=(1, self.patch_size, self.patch_size),
        )
        tokens = pooled.permute(0, 2, 3, 4, 1).reshape(b * t, ph * pw, c)
        for _ in range(self.num_layers):
            local_msg = self.local_proj(self._local_message(tokens, ph, pw))
            nonlocal_msg = self._nonlocal_message(tokens)
            update = self.out(torch.cat([tokens, local_msg, nonlocal_msg], dim=-1))
            tokens = self.norm(tokens + update)

        tokens = tokens.reshape(b, t, ph * pw, c)
        temporal_tokens = tokens.permute(0, 2, 1, 3).reshape(b * ph * pw, t, c)
        temporal_update, _ = self.temporal_attn(
            temporal_tokens, temporal_tokens, temporal_tokens, need_weights=False
        )
        temporal_tokens = self.temporal_norm(temporal_tokens + temporal_update)
        tokens = temporal_tokens.reshape(b, ph * pw, t, c).permute(0, 2, 1, 3)

        patch_grid = tokens.reshape(b, t, ph, pw, c).permute(0, 4, 1, 2, 3)
        return F.interpolate(
            patch_grid,
            size=(t, h, w),
            mode="trilinear",
            align_corners=False,
        )


class DeltaGraphBranch(nn.Module):
    def __init__(
        self,
        in_channels,
        out_channels,
        hidden_channels=64,
        patch_size=8,
        similarity_topk=6,
        graph_layers=2,
        res_blocks=3,
        laplacian_order=2,
    ):
        super().__init__()
        self.laplacian_order = laplacian_order
        graph_in_channels = in_channels * (1 + laplacian_order)
        self.stem = nn.Conv3d(graph_in_channels, hidden_channels, 3, padding=1)
        self.blocks = nn.Sequential(
            *[Conv3dResBlock(hidden_channels) for _ in range(res_blocks)]
        )
        self.graph = PatchSimilarityGraphBlock(
            hidden_channels,
            patch_size=patch_size,
            topk=similarity_topk,
            num_layers=graph_layers,
        )
        self.fuse = nn.Sequential(
            nn.Conv3d(hidden_channels * 2, hidden_channels, 1),
            nn.SiLU(),
            Conv3dResBlock(hidden_channels),
        )
        self.head = nn.Conv3d(hidden_channels, out_channels, 1)

    def forward(self, input_seq):
        diffs = input_seq[:, 1:] - input_seq[:, :-1]
        diffs = torch.cat([torch.zeros_like(input_seq[:, :1]), diffs], dim=1)
        features = [diffs]
        lap = diffs
        for _ in range(self.laplacian_order):
            lap = grid_laplacian(lap)
            features.append(lap)
        x = torch.cat(features, dim=-1).permute(0, 4, 1, 2, 3)
        x = self.blocks(self.stem(x))
        graph_feature = self.graph(x)
        x = self.fuse(torch.cat([x, graph_feature], dim=1))
        delta_pred = self.head(x).permute(0, 2, 3, 4, 1)
        return delta_pred, graph_feature.permute(0, 2, 3, 4, 1)


class GraphDeltaUnet(Model):
    """State U-Net plus a graph-informed branch over temporal differences."""

    def __init__(
        self,
        dim,
        out_channels,
        dim_mults,
        channels,
        in_time,
        out_time,
        gate_channels=1,
        delta_hidden=64,
        patch_size=8,
        similarity_topk=6,
        graph_layers=2,
        delta_res_blocks=3,
        laplacian_order=2,
        gate_bias_init=-1.0,
    ):
        super().__init__()
        self.pred_mode = "graph_delta"
        self.in_time = in_time
        self.out_time = out_time
        self.state_unet = Unet3d(
            dim=dim,
            out_channels=out_channels,
            dim_mults=dim_mults,
            channels=channels,
            in_time=in_time,
            out_time=out_time,
            pred_mode="direct",
        )
        self.delta_branch = DeltaGraphBranch(
            in_channels=channels,
            out_channels=out_channels,
            hidden_channels=delta_hidden,
            patch_size=patch_size,
            similarity_topk=similarity_topk,
            graph_layers=graph_layers,
            res_blocks=delta_res_blocks,
            laplacian_order=laplacian_order,
        )
        self.gate = nn.Sequential(
            nn.Conv3d(out_channels * 2 + delta_hidden, delta_hidden, 1),
            nn.SiLU(),
            nn.Conv3d(delta_hidden, gate_channels, 1),
        )
        nn.init.constant_(self.gate[-1].bias, gate_bias_init)

    def forward(self, input_seq):
        direct_pred = self.state_unet(input_seq)
        delta_pred, graph_feature = self.delta_branch(input_seq)
        if delta_pred.shape[1] != direct_pred.shape[1]:
            target_size = (
                direct_pred.shape[1],
                direct_pred.shape[2],
                direct_pred.shape[3],
            )
            delta_pred = F.interpolate(
                delta_pred.permute(0, 4, 1, 2, 3),
                size=target_size,
                mode="trilinear",
                align_corners=False,
            ).permute(0, 2, 3, 4, 1)
            graph_feature = F.interpolate(
                graph_feature.permute(0, 4, 1, 2, 3),
                size=target_size,
                mode="trilinear",
                align_corners=False,
            ).permute(0, 2, 3, 4, 1)
        last_frame = input_seq[:, -1:, ..., : direct_pred.shape[-1]]
        residual_pred = last_frame + delta_pred
        gate_input = torch.cat(
            [direct_pred, residual_pred, graph_feature[..., : graph_feature.shape[-1]]],
            dim=-1,
        ).permute(0, 4, 1, 2, 3)
        gate = torch.sigmoid(self.gate(gate_input)).permute(0, 2, 3, 4, 1)
        pred = gate * residual_pred + (1.0 - gate) * direct_pred
        return {
            "pred": pred,
            "direct_pred": direct_pred,
            "residual_pred": residual_pred,
            "delta_pred": delta_pred,
            "gate": gate,
        }

    def train_loss(self, input, target):
        return mse_loss(self(input)["pred"], target)
