import math
import copy
import torch
from torch import nn, einsum
import torch.nn.functional as F
from functools import partial

from torch.utils import data
from pathlib import Path
from torch.optim import Adam
from torchvision import transforms as T, utils
from torch.cuda.amp import autocast, GradScaler
from PIL import Image

from tqdm import tqdm
from einops import rearrange
from einops_exts import check_shape, rearrange_many

from rotary_embedding_torch import RotaryEmbedding

from model.model import Model
from utils.metrics import mse_loss
from utils.prediction import prediction_loss


# from model.video_diffusion_pytorch.text import tokenize, bert_embed, BERT_MODEL_DIM
BERT_MODEL_DIM = None
import inspect

# import sys, os
# sys.path.append(os.path.join(os.path.dirname("__file__"), '..'))
# sys.path.append(os.path.join(os.path.dirname("__file__"), '..', '..'))

# from video_diffusion_pytorch.gpu_mem_track import  MemTracker
# helpers functions

def exists(x):
    return x is not None

def noop(*args, **kwargs):
    pass

def is_odd(n):
    return (n % 2) == 1

def default(val, d):
    if exists(val):
        return val
    return d() if callable(d) else d

def cycle(dl):
    while True:
        for data in dl:
            yield data

def num_to_groups(num, divisor):
    groups = num // divisor
    remainder = num % divisor
    arr = [divisor] * groups
    if remainder > 0:
        arr.append(remainder)
    return arr

def prob_mask_like(shape, prob, device):
    if prob == 1:
        return torch.ones(shape, device = device, dtype = torch.bool)
    elif prob == 0:
        return torch.zeros(shape, device = device, dtype = torch.bool)
    else:
        return torch.zeros(shape, device = device).float().uniform_(0, 1) < prob

def is_list_str(x):
    if not isinstance(x, (list, tuple)):
        return False
    return all([type(el) == str for el in x])

# relative positional bias

class RelativePositionBias(nn.Module):
    def __init__(
        self,
        heads = 8,
        num_buckets = 32,
        max_distance = 128
    ):
        super().__init__()
        self.num_buckets = num_buckets
        self.max_distance = max_distance
        self.relative_attention_bias = nn.Embedding(num_buckets, heads)

    @staticmethod
    def _relative_position_bucket(relative_position, num_buckets = 32, max_distance = 128):
        ret = 0
        n = -relative_position

        num_buckets //= 2
        ret += (n < 0).long() * num_buckets
        n = torch.abs(n)

        max_exact = num_buckets // 2
        is_small = n < max_exact

        val_if_large = max_exact + (
            torch.log(n.float() / max_exact) / math.log(max_distance / max_exact) * (num_buckets - max_exact)
        ).long()
        val_if_large = torch.min(val_if_large, torch.full_like(val_if_large, num_buckets - 1))

        ret += torch.where(is_small, n, val_if_large)
        return ret

    def forward(self, n, device):
        q_pos = torch.arange(n, dtype = torch.long, device = device)
        k_pos = torch.arange(n, dtype = torch.long, device = device)
        rel_pos = rearrange(k_pos, 'j -> 1 j') - rearrange(q_pos, 'i -> i 1')
        rp_bucket = self._relative_position_bucket(rel_pos, num_buckets = self.num_buckets, max_distance = self.max_distance)
        values = self.relative_attention_bias(rp_bucket)
        return rearrange(values, 'i j h -> h i j')

# small helper modules

class EMA():
    def __init__(self, beta):
        super().__init__()
        self.beta = beta

    def update_model_average(self, ma_model, current_model):
        for current_params, ma_params in zip(current_model.parameters(), ma_model.parameters()):
            old_weight, up_weight = ma_params.data, current_params.data
            ma_params.data = self.update_average(old_weight, up_weight)

    def update_average(self, old, new):
        if old is None:
            return new
        return old * self.beta + (1 - self.beta) * new

class Residual(nn.Module):
    def __init__(self, fn):
        super().__init__()
        self.fn = fn

    def forward(self, x, *args, **kwargs):
        return self.fn(x, *args, **kwargs) + x

class SinusoidalPosEmb(nn.Module):
    def __init__(self, dim):
        super().__init__()
        self.dim = dim

    def forward(self, x):
        device = x.device
        half_dim = self.dim // 2
        emb = math.log(10000) / (half_dim - 1)
        emb = torch.exp(torch.arange(half_dim, device=device) * -emb)
        emb = x[:, None] * emb[None, :]
        emb = torch.cat((emb.sin(), emb.cos()), dim=-1)
        return emb

# def Upsample(dim):
#     return nn.ConvTranspose3d(dim, dim, (4, 4, 4), (2, 2, 2), (1, 1, 1))

# def Downsample(dim):
#     return nn.Conv3d(dim, dim, (4, 4, 4), (2, 2, 2), (1, 1, 1))

def Upsample(dim):
    return nn.ConvTranspose3d(dim, dim, (1, 4, 4), (1, 2, 2), (0, 1, 1))

def Downsample(dim):
    return nn.Conv3d(dim, dim, (1, 4, 4), (1, 2, 2), (0, 1, 1))


class LayerNorm(nn.Module):
    def __init__(self, dim, eps = 1e-5):
        super().__init__()
        self.eps = eps
        self.gamma = nn.Parameter(torch.ones(1, dim, 1, 1, 1))

    def forward(self, x):
        var = torch.var(x, dim = 1, unbiased = False, keepdim = True)
        mean = torch.mean(x, dim = 1, keepdim = True)
        return (x - mean) / (var + self.eps).sqrt() * self.gamma

class PreNorm(nn.Module):
    def __init__(self, dim, fn):
        super().__init__()
        self.fn = fn
        self.norm = LayerNorm(dim)

    def forward(self, x, **kwargs):
        x = self.norm(x)
        return self.fn(x, **kwargs)

# building block modules


class Block(nn.Module):
    def __init__(self, dim, dim_out, groups = 8):
        super().__init__()
        self.proj = nn.Conv3d(dim, dim_out, (3, 3, 3), padding = (1, 1, 1))
        self.norm = nn.GroupNorm(groups, dim_out)
        self.act = nn.SiLU()

    def forward(self, x, scale_shift = None):
        x = self.proj(x)
        x = self.norm(x)

        if exists(scale_shift):
            scale, shift = scale_shift
            x = x * (scale + 1) + shift

        return self.act(x)

class ResnetBlock(nn.Module):
    def __init__(self, dim, dim_out, *, time_emb_dim = None, groups = 8):
        super().__init__()
        self.mlp = nn.Sequential(
            nn.SiLU(),
            nn.Linear(time_emb_dim, dim_out * 2)
        ) if exists(time_emb_dim) else None

        self.block1 = Block(dim, dim_out, groups = groups)
        self.block2 = Block(dim_out, dim_out, groups = groups)
        self.res_conv = nn.Conv3d(dim, dim_out, 1) if dim != dim_out else nn.Identity()

    def forward(self, x, time_emb = None):

        scale_shift = None
        if exists(self.mlp):
            assert exists(time_emb), 'time emb must be passed in'
            time_emb = self.mlp(time_emb)
            time_emb = rearrange(time_emb, 'b c -> b c 1 1 1')
            scale_shift = time_emb.chunk(2, dim = 1)

        h = self.block1(x, scale_shift = scale_shift)

        h = self.block2(h)
        return h + self.res_conv(x)

class SpatialLinearAttention(nn.Module):
    def __init__(self, dim, heads = 4, dim_head = 32):
        super().__init__()
        self.scale = dim_head ** -0.5
        self.heads = heads
        hidden_dim = dim_head * heads
        self.to_qkv = nn.Conv2d(dim, hidden_dim * 3, 1, bias = False)
        self.to_out = nn.Conv2d(hidden_dim, dim, 1)

    def forward(self, x):
        b, c, f, h, w = x.shape
        x = rearrange(x, 'b c f h w -> (b f) c h w')

        qkv = self.to_qkv(x).chunk(3, dim = 1)
        q, k, v = rearrange_many(qkv, 'b (h c) x y -> b h c (x y)', h = self.heads)

        q = q.softmax(dim = -2)
        k = k.softmax(dim = -1)

        q = q * self.scale
        context = torch.einsum('b h d n, b h e n -> b h d e', k, v)

        out = torch.einsum('b h d e, b h d n -> b h e n', context, q)
        out = rearrange(out, 'b h c (x y) -> b (h c) x y', h = self.heads, x = h, y = w)
        out = self.to_out(out)
        return rearrange(out, '(b f) c h w -> b c f h w', b = b)

# attention along space and time

class EinopsToAndFrom(nn.Module):
    def __init__(self, from_einops, to_einops, fn):
        super().__init__()
        self.from_einops = from_einops
        self.to_einops = to_einops
        self.fn = fn

    def forward(self, x, **kwargs):
        shape = x.shape
        reconstitute_kwargs = dict(tuple(zip(self.from_einops.split(' '), shape)))
        x = rearrange(x, f'{self.from_einops} -> {self.to_einops}')
        x = self.fn(x, **kwargs)
        x = rearrange(x, f'{self.to_einops} -> {self.from_einops}', **reconstitute_kwargs)
        return x

class Attention(nn.Module):
    def __init__(
        self,
        dim,
        heads = 4,
        dim_head = 32,
        rotary_emb = None
    ):
        super().__init__()
        self.scale = dim_head ** -0.5
        self.heads = heads
        hidden_dim = dim_head * heads

        self.rotary_emb = rotary_emb
        self.to_qkv = nn.Linear(dim, hidden_dim * 3, bias = False)
        self.to_out = nn.Linear(hidden_dim, dim, bias = False)

    def forward(
        self,
        x,
        pos_bias = None,
        focus_present_mask = None
    ):
        n, device = x.shape[-2], x.device

        qkv = self.to_qkv(x).chunk(3, dim = -1)

        if exists(focus_present_mask) and focus_present_mask.all():
            # if all batch samples are focusing on present
            # it would be equivalent to passing that token's values through to the output
            values = qkv[-1]
            return self.to_out(values)

        # split out heads

        q, k, v = rearrange_many(qkv, '... n (h d) -> ... h n d', h = self.heads)

        # scale

        q = q * self.scale

        # rotate positions into queries and keys for time attention

        if exists(self.rotary_emb):
            q = self.rotary_emb.rotate_queries_or_keys(q)
            k = self.rotary_emb.rotate_queries_or_keys(k)

        # similarity

        sim = einsum('... h i d, ... h j d -> ... h i j', q, k) 
        # relative positional bias

        if exists(pos_bias):
            sim = sim + pos_bias

        if exists(focus_present_mask) and not (~focus_present_mask).all():
            attend_all_mask = torch.ones((n, n), device = device, dtype = torch.bool)
            attend_self_mask = torch.eye(n, device = device, dtype = torch.bool)

            mask = torch.where(
                rearrange(focus_present_mask, 'b -> b 1 1 1 1'),
                rearrange(attend_self_mask, 'i j -> 1 1 1 i j'),
                rearrange(attend_all_mask, 'i j -> 1 1 1 i j'),
            )

            sim = sim.masked_fill(~mask, -torch.finfo(sim.dtype).max)

        # numerical stability

        sim = sim - sim.amax(dim = -1, keepdim = True).detach()
        attn = sim.softmax(dim = -1)

        # aggregate values

        out = einsum('... h i j, ... h j d -> ... h i d', attn, v)
        out = rearrange(out, '... h n d -> ... n (h d)')
        return self.to_out(out)

# model

class Unet3d(Model):
    def __init__(
        self,
        dim,
        cond_dim = None,
        out_channels = None,
        dim_mults=(1, 2, 4, 8),
        channels = 6,
        attn_heads = 4,
        attn_dim_head = 32,
        use_bert_text_cond = False,
        init_dim = None,
        init_kernel_size = 7,
        use_sparse_linear_attn = True,
        block_type = 'resnet',
        resnet_groups = 8,
        out_channel = -1,
        in_time = 10,
        out_time = 10,
        pred_mode = "direct",
        gate_channels = None,
        return_gate = False,
        gate_bias_init = 1.0,
        use_temporal_difference = None,
        fixed_gate_value = None,
    ):
        super().__init__()
        self.channels = channels
        self.self_condition = False
        self.in_time = in_time
        self.out_time = out_time
        self.pred_mode = pred_mode
        self.is_flow_warp_pred_mode = pred_mode == "flow_warp_residual"
        self.is_feature_warp_pred_mode = pred_mode == "feature_warp_residual"
        self.is_gated_pred_mode = pred_mode in (
            "gated_td_residual",
            "typed_gated_td_residual",
        )
        self.is_typed_gated_pred_mode = pred_mode == "typed_gated_td_residual"
        self.gate_channels = gate_channels
        self.return_gate = return_gate
        self.use_temporal_difference = (
            pred_mode in (
                "td_residual",
                "gated_td_residual",
                "typed_gated_td_residual",
                "flow_warp_residual",
                "feature_warp_residual",
            )
            if use_temporal_difference is None
            else use_temporal_difference
        )
        self.fixed_gate_value = fixed_gate_value
        if self.is_typed_gated_pred_mode:
            if channels % 2 != 0:
                raise ValueError(
                    "typed_gated_td_residual expects concatenated [state, delta] "
                    f"channels, got channels={channels}."
                )
            self.type_group_channels = channels // 2
            self.type_scale = nn.Parameter(torch.ones(2, self.type_group_channels))
            self.type_shift = nn.Parameter(torch.zeros(2, self.type_group_channels))
        else:
            self.type_group_channels = None

        # temporal attention and its relative positional encoding

        rotary_emb = RotaryEmbedding(min(32, attn_dim_head))

        temporal_attn = lambda dim: EinopsToAndFrom('b c f h w', 'b (h w) f c', Attention(dim, heads = attn_heads, dim_head = attn_dim_head, rotary_emb = rotary_emb))

        self.time_rel_pos_bias = RelativePositionBias(heads = attn_heads, max_distance = 32) # realistically will not be able to generate that many frames of video... yet

        # initial conv

        init_dim = default(init_dim, dim)
        assert is_odd(init_kernel_size)

        init_padding = init_kernel_size // 2
        self.transpose_value = out_time // in_time

        # self.init_upsample = nn.ConvTranspose3d(channels, channels, kernel_size=(3,1,1), stride=(transpose_value,1,1))
        self.init_conv = nn.Conv3d(channels, init_dim, (init_kernel_size, init_kernel_size, init_kernel_size), padding = (init_padding, init_padding, init_padding))
        self.init_temporal_attn = Residual(PreNorm(init_dim, temporal_attn(init_dim)))

        out_dim = default(out_channels, channels)

        # dimensions

        dims = [init_dim, *map(lambda m: dim * m, dim_mults)]
        in_out = list(zip(dims[:-1], dims[1:]))

        # time conditioning

        time_dim = dim * 4
        self.time_mlp = nn.Sequential(
            SinusoidalPosEmb(dim),
            nn.Linear(dim, time_dim),
            nn.GELU(),
            nn.Linear(time_dim, time_dim)
        )

        # text conditioning

        self.has_cond = exists(cond_dim) or use_bert_text_cond
        cond_dim = BERT_MODEL_DIM if use_bert_text_cond else cond_dim

        self.null_cond_emb = nn.Parameter(torch.randn(1, cond_dim)) if self.has_cond else None

        cond_dim = time_dim + int(cond_dim or 0)

        # layers

        self.downs = nn.ModuleList([])
        self.ups = nn.ModuleList([])

        num_resolutions = len(in_out)
        

        # block type

        block_klass = partial(ResnetBlock, groups = resnet_groups)
        block_klass_cond = partial(block_klass, time_emb_dim = cond_dim)

        # modules for all layers

        for ind, (dim_in, dim_out) in enumerate(in_out):
            is_last = ind >= (num_resolutions - 1)

            self.downs.append(nn.ModuleList([
                block_klass_cond(dim_in, dim_out),
                block_klass_cond(dim_out, dim_out),
                Residual(PreNorm(dim_out, SpatialLinearAttention(dim_out, heads = attn_heads))) if use_sparse_linear_attn else nn.Identity(),
                Residual(PreNorm(dim_out, temporal_attn(dim_out))),
                Downsample(dim_out) if not is_last else nn.Identity()
            ]))

        mid_dim = dims[-1]
        self.mid_block1 = block_klass_cond(mid_dim, mid_dim)

        spatial_attn = EinopsToAndFrom('b c f h w', 'b f (h w) c', Attention(mid_dim, heads = attn_heads))

        self.mid_spatial_attn = Residual(PreNorm(mid_dim, spatial_attn))
        self.mid_temporal_attn = Residual(PreNorm(mid_dim, temporal_attn(mid_dim)))

        self.mid_block2 = block_klass_cond(mid_dim, mid_dim)
        if self.is_feature_warp_pred_mode:
            self.latent_flow_head = nn.Conv3d(mid_dim, 2, 1)
            self.latent_residual_head = nn.Conv3d(mid_dim, mid_dim, 1)
            self.latent_confidence_head = nn.Conv3d(mid_dim, 1, 1)
            nn.init.zeros_(self.latent_flow_head.weight)
            nn.init.zeros_(self.latent_flow_head.bias)
            nn.init.zeros_(self.latent_residual_head.weight)
            nn.init.zeros_(self.latent_residual_head.bias)
            nn.init.constant_(self.latent_confidence_head.bias, -1.0)

        for ind, (dim_in, dim_out) in enumerate(reversed(in_out)):
            is_last = ind >= (num_resolutions - 1)

            self.ups.append(nn.ModuleList([
                block_klass_cond(dim_out * 2, dim_in),
                block_klass_cond(dim_in, dim_in),
                Residual(PreNorm(dim_in, SpatialLinearAttention(dim_in, heads = attn_heads))) if use_sparse_linear_attn else nn.Identity(),
                Residual(PreNorm(dim_in, temporal_attn(dim_in))),
                Upsample(dim_in) if not is_last else nn.Identity()
            ]))

        if self.is_gated_pred_mode:
            self.final_block = block_klass(dim * 2, dim)
            self.residual_head = nn.Conv3d(dim, out_dim, 1)
            self.direct_head = nn.Conv3d(dim, out_dim, 1)
            gate_channels = default(gate_channels, out_dim)
            self.gate_head = nn.Conv3d(dim, gate_channels, 1)
            if gate_bias_init is not None:
                nn.init.constant_(self.gate_head.bias, gate_bias_init)
        elif self.is_flow_warp_pred_mode:
            self.final_block = block_klass(dim * 2, dim)
            self.flow_head = nn.Conv3d(dim, 2, 1)
            self.residual_head = nn.Conv3d(dim, out_dim, 1)
            self.confidence_head = nn.Conv3d(dim, 1, 1)
            nn.init.zeros_(self.flow_head.weight)
            nn.init.zeros_(self.flow_head.bias)
            nn.init.zeros_(self.residual_head.weight)
            nn.init.zeros_(self.residual_head.bias)
            nn.init.constant_(self.confidence_head.bias, -1.0)
        else:
            self.final_conv = nn.Sequential(
                block_klass(dim * 2, dim),
                nn.Conv3d(dim, out_dim, 1)
            )

    @staticmethod
    def warp_last_frame(last_frame, flow):
        """Backward-warp a last observed field with per-future-step pixel flow."""
        b, c, _, height, width = last_frame.shape
        _, _, t, flow_height, flow_width = flow.shape
        assert height == flow_height and width == flow_width, (
            f"last_frame spatial shape {(height, width)} must match flow spatial shape "
            f"{(flow_height, flow_width)}."
        )

        source = last_frame.squeeze(2).repeat_interleave(t, dim=0)
        flow = flow.permute(0, 2, 3, 4, 1).reshape(b * t, height, width, 2)

        y = torch.linspace(-1.0, 1.0, height, device=flow.device, dtype=flow.dtype)
        x = torch.linspace(-1.0, 1.0, width, device=flow.device, dtype=flow.dtype)
        yy, xx = torch.meshgrid(y, x)
        base_grid = torch.stack((xx, yy), dim=-1).unsqueeze(0)

        norm_x = 2.0 / max(width - 1, 1)
        norm_y = 2.0 / max(height - 1, 1)
        norm_flow = torch.stack(
            (flow[..., 0] * norm_x, flow[..., 1] * norm_y),
            dim=-1,
        )
        grid = base_grid + norm_flow
        warped = F.grid_sample(
            source,
            grid,
            mode="bilinear",
            padding_mode="border",
            align_corners=True,
        )
        return warped.reshape(b, t, c, height, width).permute(0, 2, 1, 3, 4)

    def forward_with_cond_scale(
        self,
        *args,
        cond_scale = 2.,
        **kwargs
    ):
        logits = self.forward(*args, null_cond_prob = 0., **kwargs)
        if cond_scale == 1 or not self.has_cond:
            return logits

        null_logits = self.forward(*args, null_cond_prob = 1., **kwargs)
        return null_logits + (logits - null_logits) * cond_scale

    def forward(
        self,
        x,
        cond = None,
        null_cond_prob = 0.,
        focus_present_mask = None,
        prob_focus_present = 0.  # probability at which a given batch sample will focus on the present (0. is all off, 1. is completely arrested attention across time)
    ):

        # x: [bz, t, x, y, c]

        assert not (self.has_cond and not exists(cond)), 'cond must be passed in if cond_dim specified'
        batch, device = x.shape[0], x.device
        input_seq = x

        x = x.permute(0, 4, 1, 2, 3)  # [bz, c, t, x, y]
        if self.is_typed_gated_pred_mode:
            state, delta = x.split(self.type_group_channels, dim=1)
            state = (
                state
                * self.type_scale[0].view(1, -1, 1, 1, 1)
                + self.type_shift[0].view(1, -1, 1, 1, 1)
            )
            delta = (
                delta
                * self.type_scale[1].view(1, -1, 1, 1, 1)
                + self.type_shift[1].view(1, -1, 1, 1, 1)
            )
            x = torch.cat((state, delta), dim=1)

        time = torch.zeros(x.shape[0]).to(x.device)

        focus_present_mask = default(focus_present_mask, lambda: prob_mask_like((batch,), prob_focus_present, device = device))

        time_rel_pos_bias = self.time_rel_pos_bias(self.out_time, device = x.device)

        # x = self.init_upsample(x)
        x = x.repeat(1, 1, self.out_time // x.size(2), 1, 1) if self.out_time > x.size(2) else x

        x = self.init_conv(x)

        x = self.init_temporal_attn(x, pos_bias = time_rel_pos_bias)

        r = x.clone()

        t = self.time_mlp(time) if exists(self.time_mlp) else None

        if self.has_cond:
            batch, device = x.shape[0], x.device
            mask = prob_mask_like((batch,), null_cond_prob, device = device)
            cond = torch.where(rearrange(mask, 'b -> b 1'), self.null_cond_emb, cond)
            t = torch.cat((t, cond), dim = -1)

        h = []

        i = 0
        for block1, block2, spatial_attn, temporal_attn, downsample in self.downs:
            x = block1(x, t)
            x = block2(x, t)
            x = spatial_attn(x)

            x = temporal_attn(x, pos_bias = time_rel_pos_bias, focus_present_mask = focus_present_mask)
            h.append(x)
            x = downsample(x)

        x = self.mid_block1(x, t)
        x = self.mid_spatial_attn(x)
        x = self.mid_temporal_attn(x, pos_bias = time_rel_pos_bias, focus_present_mask = focus_present_mask)
        x = self.mid_block2(x, t)
        feature_warp_output = None
        if self.is_feature_warp_pred_mode:
            latent_flow = self.latent_flow_head(x)
            latent_residual = self.latent_residual_head(x)
            latent_confidence = torch.sigmoid(self.latent_confidence_head(x))
            last_latent = x[:, :, -1:]
            latent_warped = self.warp_last_frame(last_latent, latent_flow)
            x = latent_warped + latent_confidence * latent_residual
            feature_warp_output = {
                "latent_flow": latent_flow.permute(0, 2, 3, 4, 1),
                "latent_residual": latent_residual.permute(0, 2, 3, 4, 1),
                "latent_confidence": latent_confidence.permute(0, 2, 3, 4, 1),
                "latent_warped": latent_warped.permute(0, 2, 3, 4, 1),
            }

        for block1, block2, spatial_attn, temporal_attn, upsample in self.ups:
            x = torch.cat((x, h.pop()), dim = 1)
            x = block1(x, t)
            x = block2(x, t)
            x = spatial_attn(x)
            x = temporal_attn(x, pos_bias = time_rel_pos_bias, focus_present_mask = focus_present_mask)
            x = upsample(x)

        x = torch.cat((x, r), dim = 1)

        if self.is_gated_pred_mode:
            # Internal U-Net layout: [B, C, T, H, W].
            x = self.final_block(x)
            delta_pred = self.residual_head(x)
            direct_pred = self.direct_head(x)
            if self.fixed_gate_value is None:
                gate = torch.sigmoid(self.gate_head(x))
            else:
                gate = torch.full_like(direct_pred, float(self.fixed_gate_value))

            assert delta_pred.shape == direct_pred.shape, (
                f"delta_pred shape {tuple(delta_pred.shape)} must match direct_pred shape "
                f"{tuple(direct_pred.shape)}."
            )
            assert gate.shape[0] == direct_pred.shape[0] and gate.shape[2:] == direct_pred.shape[2:], (
                f"gate shape {tuple(gate.shape)} must broadcast over prediction shape "
                f"{tuple(direct_pred.shape)}."
            )
            assert gate.shape[1] in (1, direct_pred.shape[1]), (
                f"gate channel dimension must be 1 or {direct_pred.shape[1]}, got {gate.shape[1]}."
            )

            # input_seq uses repository layout [B, T, H, W, C]. Gated mode uses
            # the leading output channels as physical fields and the appended
            # channels as temporal-difference features.
            last_frame = input_seq[:, -1:, ..., : direct_pred.shape[1]]
            last_frame = last_frame.permute(0, 4, 1, 2, 3)  # [B, C, 1, H, W]
            residual_pred = last_frame + delta_pred
            pred = gate * residual_pred + (1.0 - gate) * direct_pred

            assert pred.shape == direct_pred.shape, (
                f"pred shape {tuple(pred.shape)} must match direct_pred shape "
                f"{tuple(direct_pred.shape)}."
            )
            assert residual_pred.shape == direct_pred.shape, (
                f"residual_pred shape {tuple(residual_pred.shape)} must match direct_pred shape "
                f"{tuple(direct_pred.shape)}."
            )

            output = {
                "pred": pred.permute(0, 2, 3, 4, 1),
                "direct_pred": direct_pred.permute(0, 2, 3, 4, 1),
                "residual_pred": residual_pred.permute(0, 2, 3, 4, 1),
                "delta_pred": delta_pred.permute(0, 2, 3, 4, 1),
                "gate": gate.permute(0, 2, 3, 4, 1),
            }
            return output

        if self.is_flow_warp_pred_mode:
            x = self.final_block(x)
            flow = self.flow_head(x)
            residual = self.residual_head(x)
            confidence = torch.sigmoid(self.confidence_head(x))

            last_frame = input_seq[:, -1:, ..., : residual.shape[1]]
            last_frame = last_frame.permute(0, 4, 1, 2, 3)
            warped = self.warp_last_frame(last_frame, flow)
            pred = warped + confidence * residual

            assert pred.shape == residual.shape, (
                f"pred shape {tuple(pred.shape)} must match residual shape "
                f"{tuple(residual.shape)}."
            )

            return {
                "pred": pred.permute(0, 2, 3, 4, 1),
                "warped_pred": warped.permute(0, 2, 3, 4, 1),
                "residual_pred": residual.permute(0, 2, 3, 4, 1),
                "flow": flow.permute(0, 2, 3, 4, 1),
                "confidence": confidence.permute(0, 2, 3, 4, 1),
            }

        x = self.final_conv(x)

        x = x.permute(0,2,3,4,1)

        if self.is_feature_warp_pred_mode:
            return {"pred": x, **feature_warp_output}

        return x

    def train_loss(self, input, target):
        return prediction_loss(self, input, target, getattr(self, "pred_mode", "direct"))
