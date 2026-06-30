import torch
import torch.nn as nn


class IntraPillarAttention(nn.Module):
    """
    Self-attention across points within a pillar.
    Captures inter-point relationships (e.g. Doppler spread, RCS variation)
    that plain max-pool throws away.
    """

    def __init__(self, dim: int, num_heads: int = 2):
        super().__init__()
        self.num_heads = num_heads
        self.head_dim = dim // num_heads
        self.scale = self.head_dim ** -0.5
        self.norm = nn.LayerNorm(dim)
        self.qkv = nn.Linear(dim, dim * 3)
        self.proj = nn.Linear(dim, dim)

    def forward(self, x: torch.Tensor, padding_mask: torch.Tensor) -> torch.Tensor:
        """
        Args:
            x:            [M, N, dim]  where M = B*P (pillars flattened)
            padding_mask: [M, N] bool  True = padding point (ignore)
        Returns:
            [M, N, dim]
        """
        M, N, D = x.shape
        H = self.num_heads

        res = x
        x = self.norm(x)
        qkv = self.qkv(x).chunk(3, dim=-1)
        q, k, v = [t.view(M, N, H, self.head_dim).transpose(1, 2) for t in qkv]

        attn = (q @ k.transpose(-2, -1)) * self.scale           # [M, H, N, N]
        attn = attn.masked_fill(padding_mask[:, None, None, :], -1e9)
        attn = attn.softmax(dim=-1)
        attn = torch.nan_to_num(attn, nan=0.0)                  # guard all-pad pillars

        out = (attn @ v).transpose(1, 2).reshape(M, N, D)
        return self.proj(out) + res


class PillarFeatureNet(nn.Module):
    """
    Radar-aware pillar encoder with intra-pillar attention.

    Pipeline per pillar:
        raw points [N, C]
        → linear lift [N, 64]
        → intra-pillar self-attention (learn inter-point context)
        → masked max-pool [64]
        → linear projection [out_features]
    """

    def __init__(self, in_features: int = 8, out_features: int = 128):
        super().__init__()
        mid = 64
        self.lift = nn.Linear(in_features, mid)
        self.attn = IntraPillarAttention(mid, num_heads=2)
        self.out = nn.Sequential(
            nn.Linear(mid, out_features),
            nn.BatchNorm1d(out_features),
            nn.ReLU(inplace=True),
        )
        self.out_features = out_features

    def forward(self, pillars: torch.Tensor, mask: torch.Tensor) -> torch.Tensor:
        """
        Args:
            pillars: [B, P, N, C]
            mask:    [B, P, N] bool — True = valid point
        Returns:
            [B, P, out_features]
        """
        B, P, N, C = pillars.shape

        # Lift each point to latent space
        x = self.lift(pillars.view(B * P * N, C))   # [B*P*N, mid]
        x = x.view(B * P, N, -1)                    # [B*P, N, mid]

        # Intra-pillar attention: True = padding = should be ignored
        x = self.attn(x, ~mask.view(B * P, N))      # [B*P, N, mid]

        # Max-pool over valid points only
        valid = mask.view(B * P, N, 1).float()
        x = x * valid + (1.0 - valid) * (-1e9)
        x, _ = x.max(dim=1)                          # [B*P, mid]

        # Project to output dimension
        x = self.out(x)                              # [B*P, out_features]
        return x.view(B, P, self.out_features)


class PillarScatter(nn.Module):
    """Scatter pillar features back to a dense BEV pseudo-image."""

    def __init__(self, bev_h: int, bev_w: int, out_features: int = 128):
        super().__init__()
        self.bev_h = bev_h
        self.bev_w = bev_w
        self.out_features = out_features

    def forward(
        self,
        pillar_features: torch.Tensor,
        pillar_coords: torch.Tensor,
        batch_size: int,
    ) -> torch.Tensor:
        """
        Args:
            pillar_features: [total_pillars, out_features]
            pillar_coords:   [total_pillars, 3] — (batch_idx, row, col)
            batch_size: B
        Returns:
            bev: [B, out_features, bev_h, bev_w]
        """
        bev = torch.zeros(
            batch_size, self.out_features, self.bev_h, self.bev_w,
            device=pillar_features.device, dtype=pillar_features.dtype
        )
        b_idx = pillar_coords[:, 0].long()
        row = pillar_coords[:, 1].long().clamp(0, self.bev_h - 1)
        col = pillar_coords[:, 2].long().clamp(0, self.bev_w - 1)
        bev[b_idx, :, row, col] = pillar_features
        return bev


class VoxelizerConfig:
    x_range: tuple = (-50.0, 50.0)
    y_range: tuple = (0.0, 100.0)
    voxel_size: float = 0.4   # meters per cell (larger = faster)
    max_pts_per_pillar: int = 32
    max_pillars: int = 8000
    in_features: int = 8      # per-point feature dimension


def voxelize(points_batch: list, cfg: VoxelizerConfig):
    """
    Voxelize a batch of point clouds into pillars.

    Args:
        points_batch: list of [N_i, 8] tensors (x, y, vr, rcs, sensor, time, label, track)

    Returns:
        pillars:       [B, max_pillars, max_pts, in_features]
        mask:          [B, max_pillars, max_pts] bool
        coords:        [B, max_pillars, 3] (batch, row, col)
        n_pillars:     [B] number of valid pillars per sample
    """
    x_min, x_max = cfg.x_range
    y_min, y_max = cfg.y_range
    vz = cfg.voxel_size
    bev_w = int((x_max - x_min) / vz)
    bev_h = int((y_max - y_min) / vz)
    B = len(points_batch)

    all_pillars = torch.zeros(B, cfg.max_pillars, cfg.max_pts_per_pillar, cfg.in_features)
    all_mask = torch.zeros(B, cfg.max_pillars, cfg.max_pts_per_pillar, dtype=torch.bool)
    all_coords = torch.zeros(B, cfg.max_pillars, 3, dtype=torch.long)
    n_pillars = torch.zeros(B, dtype=torch.long)

    for b, pts in enumerate(points_batch):
        if isinstance(pts, torch.Tensor):
            pts_np = pts.numpy()
        else:
            pts_np = pts
        import numpy as np
        x, y = pts_np[:, 0], pts_np[:, 1]

        # Filter to range
        in_range = (x >= x_min) & (x < x_max) & (y >= y_min) & (y < y_max)
        pts_np = pts_np[in_range]
        x, y = pts_np[:, 0], pts_np[:, 1]

        col = ((x - x_min) / vz).astype(int)
        row = ((y - y_min) / vz).astype(int)

        pillar_key = row * bev_w + col
        unique_keys, inverse = np.unique(pillar_key, return_inverse=True)

        # Shuffle pillars if too many
        if len(unique_keys) > cfg.max_pillars:
            sel = np.random.choice(len(unique_keys), cfg.max_pillars, replace=False)
            keep = np.isin(inverse, sel)
            pts_np = pts_np[keep]
            inverse = inverse[keep]
            unique_keys = unique_keys[sel]

        p = len(unique_keys)
        n_pillars[b] = p
        all_coords[b, :p, 0] = b
        all_coords[b, :p, 1] = torch.from_numpy((unique_keys // bev_w).astype(np.int64))
        all_coords[b, :p, 2] = torch.from_numpy((unique_keys % bev_w).astype(np.int64))

        for pi, key in enumerate(unique_keys):
            pt_idx = np.where(pillar_key == key)[0][: cfg.max_pts_per_pillar]
            n_pt = len(pt_idx)
            pillar_pts = pts_np[pt_idx]  # [n_pt, 8]

            # Add pillar-center offsets (features 0,1 become offsets)
            cx = (key % bev_w) * vz + x_min + vz / 2
            cy = (key // bev_w) * vz + y_min + vz / 2
            feat = np.zeros((n_pt, cfg.in_features), dtype=np.float32)
            feat[:, 0] = pillar_pts[:, 0] - cx   # x offset from pillar center
            feat[:, 1] = pillar_pts[:, 1] - cy   # y offset from pillar center
            feat[:, 2] = pillar_pts[:, 2]         # vr_compensated
            feat[:, 3] = pillar_pts[:, 3]         # rcs
            feat[:, 4] = pillar_pts[:, 4]         # sensor_id (normalized)
            feat[:, 5] = pillar_pts[:, 5]         # time offset (sweep age)
            feat[:, 6] = cx                       # absolute pillar x
            feat[:, 7] = cy                       # absolute pillar y

            all_pillars[b, pi, :n_pt] = torch.from_numpy(feat)
            all_mask[b, pi, :n_pt] = True

    return all_pillars, all_mask, all_coords, n_pillars, bev_h, bev_w
