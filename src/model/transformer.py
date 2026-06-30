import torch
import torch.nn as nn
import torch.nn.functional as F


class WindowAttention(nn.Module):
    """Local window multi-head self-attention for BEV feature maps."""

    def __init__(self, dim: int, window_size: int = 7, num_heads: int = 4):
        super().__init__()
        self.dim = dim
        self.ws = window_size
        self.num_heads = num_heads
        self.head_dim = dim // num_heads
        self.scale = self.head_dim ** -0.5

        self.qkv = nn.Linear(dim, dim * 3)
        self.proj = nn.Linear(dim, dim)
        self.norm = nn.LayerNorm(dim)

    def forward(self, x: torch.Tensor, attn_mask: torch.Tensor = None) -> torch.Tensor:
        """
        Args:
            x:         [B, C, H, W] BEV feature map
            attn_mask: [nH*nW, ws*ws, ws*ws] additive mask (0 = allow, -100 = block)
                       used for shifted-window attention; None for standard windows
        Returns:
            x: [B, C, H, W]  — attention output WITHOUT residual (residual added by caller)
        """
        B, C, H, W = x.shape
        ws = self.ws

        # Pad to multiple of window_size
        pad_h = (ws - H % ws) % ws
        pad_w = (ws - W % ws) % ws
        x_pad = F.pad(x, (0, pad_w, 0, pad_h))
        _, _, Hp, Wp = x_pad.shape

        # Reshape to windows: [B*nH*nW, ws*ws, C]
        x_win = x_pad.view(B, C, Hp // ws, ws, Wp // ws, ws)
        x_win = x_win.permute(0, 2, 4, 3, 5, 1).contiguous()
        nH, nW = Hp // ws, Wp // ws
        x_win = x_win.view(B * nH * nW, ws * ws, C)

        # Self-attention
        x_norm = self.norm(x_win)
        qkv = self.qkv(x_norm).chunk(3, dim=-1)
        q, k, v = [t.view(B * nH * nW, ws * ws, self.num_heads, self.head_dim).transpose(1, 2)
                   for t in qkv]
        attn = (q @ k.transpose(-2, -1)) * self.scale   # [B*nW*nH, heads, ws*ws, ws*ws]

        if attn_mask is not None:
            # attn_mask: [nH*nW, ws*ws, ws*ws] → tile for batch, add head dim
            attn = attn + attn_mask.repeat(B, 1, 1).unsqueeze(1)

        attn = attn.softmax(dim=-1)
        out = (attn @ v).transpose(1, 2).reshape(B * nH * nW, ws * ws, C)
        out = self.proj(out)                             # pure attention output, no residual

        # Reshape back to [B, C, Hp, Wp] then strip padding
        out = out.view(B, nH, nW, ws, ws, C).permute(0, 5, 1, 3, 2, 4).contiguous()
        out = out.view(B, C, Hp, Wp)
        return out[:, :, :H, :W]


class BEVTransformerBlock(nn.Module):
    """Window attention + FFN block, with optional shifted-window attention."""

    def __init__(self, dim: int, window_size: int = 7, num_heads: int = 4,
                 mlp_ratio: float = 4.0, shift: bool = False):
        super().__init__()
        self.shift = shift
        self.shift_size = window_size // 2 if shift else 0
        self.ws = window_size

        self.attn = WindowAttention(dim, window_size, num_heads)
        self.norm2 = nn.GroupNorm(1, dim)
        hidden = int(dim * mlp_ratio)
        self.ffn = nn.Sequential(
            nn.Conv2d(dim, hidden, 1),
            nn.GELU(),
            nn.Conv2d(hidden, dim, 1),
        )

    def _get_attn_mask(self, H: int, W: int, device) -> torch.Tensor:
        """Build the additive attention mask for shifted-window attention."""
        ws, ss = self.ws, self.shift_size
        Hp = H + (ws - H % ws) % ws
        Wp = W + (ws - W % ws) % ws

        img_mask = torch.zeros(Hp, Wp, device=device)
        for i, h_s in enumerate([slice(0, -ws), slice(-ws, -ss), slice(-ss, None)]):
            for j, w_s in enumerate([slice(0, -ws), slice(-ws, -ss), slice(-ss, None)]):
                img_mask[h_s, w_s] = i * 3 + j

        nH, nW = Hp // ws, Wp // ws
        mw = img_mask.view(nH, ws, nW, ws).permute(0, 2, 1, 3).reshape(nH * nW, ws * ws)
        mask = mw.unsqueeze(1) - mw.unsqueeze(2)             # [nH*nW, ws*ws, ws*ws]
        mask = mask.masked_fill(mask != 0, -100.0).masked_fill(mask == 0, 0.0)
        return mask

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        B, C, H, W = x.shape

        if self.shift and self.shift_size > 0:
            x_in = torch.roll(x, shifts=(-self.shift_size, -self.shift_size), dims=(2, 3))
            mask = self._get_attn_mask(H, W, x.device)
            x_attn = self.attn(x_in, attn_mask=mask)
            x_attn = torch.roll(x_attn, shifts=(self.shift_size, self.shift_size), dims=(2, 3))
        else:
            x_attn = self.attn(x, attn_mask=None)

        x = x_attn + x
        x = self.ffn(self.norm2(x)) + x
        return x


class BEVTransformerBackbone(nn.Module):
    """
    4-stage hierarchical BEV transformer backbone.
    Alternates between regular and shifted-window attention blocks
    so features can flow across window boundaries.
    """

    def __init__(
        self,
        in_channels: int = 128,
        dims: tuple = (128, 256, 256, 512),
        depths: tuple = (2, 2, 4, 2),
        window_size: int = 7,
        num_heads: tuple = (4, 4, 8, 8),
    ):
        super().__init__()
        self.stages = nn.ModuleList()
        self.downsamples = nn.ModuleList()

        in_ch = in_channels
        for i, (dim, depth, heads) in enumerate(zip(dims, depths, num_heads)):
            self.downsamples.append(
                nn.Sequential(
                    nn.Conv2d(in_ch, dim, kernel_size=3, stride=2 if i > 0 else 1, padding=1),
                    nn.GroupNorm(1, dim),
                    nn.GELU(),
                )
            )
            # Alternate shift per block within each stage
            blocks = nn.Sequential(*[
                BEVTransformerBlock(dim, window_size, heads, shift=(j % 2 == 1))
                for j in range(depth)
            ])
            self.stages.append(blocks)
            in_ch = dim

        self.out_channels = dims

    def forward(self, x: torch.Tensor) -> list:
        """
        Args:
            x: [B, in_channels, H, W]
        Returns:
            list of [B, dim_i, H_i, W_i] feature maps (4 scales)
        """
        features = []
        for ds, stage in zip(self.downsamples, self.stages):
            x = ds(x)
            x = stage(x)
            features.append(x)
        return features


class FPN(nn.Module):
    """Feature Pyramid Network: upsample and fuse multi-scale features."""

    def __init__(self, in_channels_list: tuple, out_channels: int = 256):
        super().__init__()
        self.laterals = nn.ModuleList([
            nn.Conv2d(c, out_channels, 1) for c in in_channels_list
        ])
        self.outputs = nn.ModuleList([
            nn.Conv2d(out_channels, out_channels, 3, padding=1) for _ in in_channels_list
        ])

    def forward(self, features: list) -> torch.Tensor:
        """Fuse features and return a single upsampled feature map."""
        laterals = [lat(f) for lat, f in zip(self.laterals, features)]

        # Top-down path
        for i in range(len(laterals) - 2, -1, -1):
            laterals[i] += F.interpolate(
                laterals[i + 1], size=laterals[i].shape[-2:], mode="bilinear", align_corners=False
            )

        # Use lowest-level (highest resolution) output
        out = self.outputs[0](laterals[0])
        return out
