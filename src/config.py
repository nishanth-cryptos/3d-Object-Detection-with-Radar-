from dataclasses import dataclass, field
from .model.pillar_encoder import VoxelizerConfig


@dataclass
class TrainConfig:
    # Dataset
    data_root: str = "data"
    n_sweeps: int = 3
    max_sequences: int = 0        # 0 = use all; set e.g. 5 for fast CPU training

    # BEV voxelization  (covers actual ego-frame data range: X -42~104m, Y -86~78m)
    x_range: tuple = (-50.0, 100.0)
    y_range: tuple = (-80.0, 80.0)
    voxel_size: float = 1.0       # 1.0m → 150x160 BEV grid (CPU-friendly)
    max_pts_per_pillar: int = 20
    max_pillars: int = 3000

    # Model dims (lite for CPU)
    backbone_dims: tuple = (64, 128, 128, 256)
    backbone_depths: tuple = (1, 1, 2, 1)
    backbone_heads: tuple = (1, 2, 2, 4)
    neck_out: int = 128
    num_classes: int = 4

    # Training
    batch_size: int = 2
    num_epochs: int = 20
    lr: float = 2e-4          # lower LR — focal loss scale is large
    weight_decay: float = 1e-4
    warmup_epochs: int = 2
    grad_clip: float = 1.0    # tighter clip to prevent spikes

    # Label generation
    min_pts_per_box: int = 2

    # Checkpointing
    checkpoint_dir: str = "checkpoints"
    save_every: int = 1
    log_every: int = 50

    # Evaluation
    eval_every: int = 5           # run eval every N epochs
    score_thresh: float = 0.25
    iou_thresh: float = 0.3       # lower IoU threshold for sparse radar boxes

    def to_voxelizer_config(self) -> VoxelizerConfig:
        cfg = VoxelizerConfig()
        cfg.x_range = self.x_range
        cfg.y_range = self.y_range
        cfg.voxel_size = self.voxel_size
        cfg.max_pts_per_pillar = self.max_pts_per_pillar
        cfg.max_pillars = self.max_pillars
        return cfg
