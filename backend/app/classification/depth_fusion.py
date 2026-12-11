"""Z-up orthographic projections and a residual depth branch for HW3 E0."""
import torch
from torch import nn


def depth_views(points, size=32, extent=1.4):
    """Return B x (front, side, top) x (occupancy, near-depth) x H x W."""
    x, y, z = points.unbind(-1)
    right = torch.stack((x, y, x), dim=1)
    up = torch.stack((z, z, y), dim=1)
    toward = torch.stack((-y, x, z), dim=1)
    # Pixel 0 is the left/top edge. The common camera box also contains augmented XYZ.
    cols = ((right + extent) * (size / (2 * extent))).floor().long().clamp(0, size - 1)
    rows = ((extent - up) * (size / (2 * extent))).floor().long().clamp(0, size - 1)
    near = (toward + extent) / (2 * extent)
    image = points.new_full((len(points), 3, size * size), -1)
    image.scatter_reduce_(2, rows * size + cols, near, reduce="amax", include_self=True)
    hit = image.ge(0)
    return torch.stack((hit.to(points.dtype), image.clamp_min(0)), dim=2).reshape(-1, 3, 2, size, size)


class DepthFusion(nn.Module):
    def __init__(self, e0, config):
        super().__init__()
        self.e0 = e0
        self.size = config["map_size"]
        self.extent = config["extent"]
        layers = []
        for cin, cout in ((2, 16), (16, 32), (32, 48)):
            layers.extend([nn.Conv2d(cin, cout, 3, stride=2, padding=1, bias=False),
                           nn.BatchNorm2d(cout), nn.ReLU()])
        self.view_encoder = nn.Sequential(*layers, nn.AdaptiveAvgPool2d(2), nn.Flatten(),
                                          nn.Linear(48 * 4, 64), nn.LayerNorm(64), nn.ReLU())
        global_width = e0.head[0].in_features
        self.point_norm = nn.LayerNorm(global_width)
        self.correction = nn.Sequential(nn.Linear(global_width + 3 * 64, 128), nn.LayerNorm(128),
                                        nn.ReLU(), nn.Dropout(0.15), nn.Linear(128, 10))
        nn.init.zeros_(self.correction[-1].weight)
        nn.init.zeros_(self.correction[-1].bias)

    def forward(self, points):
        global_feature = self.e0.pool(self.e0.point_features(points))
        base_logits = self.e0.head(global_feature)
        images = depth_views(points, self.size, self.extent)
        features = self.view_encoder(images.flatten(0, 1)).reshape(len(points), -1)
        return base_logits + self.correction(torch.cat((self.point_norm(global_feature), features), dim=1))

