import torch
import torch.nn as nn

from .pillar_encoder import PillarFeatureNet, PillarScatter, VoxelizerConfig, voxelize
from .transformer import BEVTransformerBackbone, FPN
from .detection_head import CenterPointHead


class RadarDetector(nn.Module):
    """
    Full radar 3D object detection model.
    Pipeline: point cloud → pillars → BEV transformer → CenterPoint head
    """

    def __init__(self, cfg: VoxelizerConfig = None, num_classes: int = 4,
                 dims=(64, 128, 128, 256), depths=(1, 1, 2, 1),
                 heads=(2, 4, 4, 8), neck_out: int = 128):
        super().__init__()
        if cfg is None:
            cfg = VoxelizerConfig()
        self.cfg = cfg
        self.num_classes = num_classes

        bev_h = int((cfg.y_range[1] - cfg.y_range[0]) / cfg.voxel_size)
        bev_w = int((cfg.x_range[1] - cfg.x_range[0]) / cfg.voxel_size)
        self.bev_h = bev_h
        self.bev_w = bev_w

        pillar_out = dims[0]
        self.pillar_encoder = PillarFeatureNet(cfg.in_features, pillar_out)
        self.scatter = PillarScatter(bev_h, bev_w, pillar_out)

        self.backbone = BEVTransformerBackbone(
            in_channels=pillar_out,
            dims=dims,
            depths=depths,
            window_size=5,
            num_heads=heads,
        )
        self.neck = FPN(dims, neck_out)
        self.head = CenterPointHead(neck_out, num_classes)

    def forward(self, pillars, mask, coords, n_pillars, batch_size):
        """
        Args:
            pillars:   [B, max_P, max_N, C]
            mask:      [B, max_P, max_N] bool
            coords:    [B, max_P, 3]
            n_pillars: [B]
            batch_size: int

        Returns:
            dict of predictions from CenterPointHead
        """
        B, P, N, C = pillars.shape

        # Flatten to (total_valid_pillars, N, C) for batch-norm compatibility
        valid_feats = self.pillar_encoder(pillars, mask)  # [B, P, 128]

        # Flatten and scatter
        flat_feats = valid_feats.view(B * P, -1)
        flat_coords = coords.view(B * P, 3)
        bev = self.scatter(flat_feats, flat_coords, batch_size)  # [B, 128, H, W]

        features = self.backbone(bev)
        fused = self.neck(features)
        preds = self.head(fused)
        return preds

    @torch.no_grad()
    def predict(self, points: "np.ndarray", device="cpu", score_thresh=0.3):
        """Convenience method: raw points → list of bounding box dicts."""
        from .pillar_encoder import voxelize
        from .detection_head import decode_predictions

        pillars, mask, coords, n_pillars, _, _ = voxelize([points], self.cfg)
        pillars = pillars.to(device)
        mask = mask.to(device)
        coords = coords.to(device)

        self.eval()
        preds = self(pillars, mask, coords, n_pillars, batch_size=1)

        return decode_predictions(
            {k: v.cpu() for k, v in preds.items()},
            self.cfg.voxel_size,
            self.cfg.x_range[0],
            self.cfg.y_range[0],
            score_thresh=score_thresh,
        )
