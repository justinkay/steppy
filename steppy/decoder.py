import math

import torch
from torch import nn


class GaussianFourierDecoder(nn.Module):
    def __init__(self, d_model, hidden_dim, num_frequencies, sigma, seed):
        super().__init__()
        generator = torch.Generator().manual_seed(seed)
        self.register_buffer(
            "fourier_frequencies",
            torch.randn(num_frequencies, 2, generator=generator) * sigma,
        )
        y, x = torch.meshgrid(
            torch.linspace(1, -1, 101), torch.linspace(-1, 1, 101), indexing="ij"
        )
        self.register_buffer(
            "coordinate_xy",
            (torch.stack((x, y), dim=-1).flatten(0, 1) + 1) / 2,
            persistent=False,
        )
        self.query = nn.Linear(d_model, hidden_dim)
        self.coordinate_encoder = nn.Sequential(
            nn.Linear(2 * num_frequencies, hidden_dim),
            nn.GELU(),
            nn.Linear(hidden_dim, hidden_dim, bias=False),
        )

    def coordinate_features(self):
        with torch.autocast(device_type=self.coordinate_xy.device.type, enabled=False):
            phases = (
                2 * math.pi * self.coordinate_xy.float()
            ) @ self.fourier_frequencies.float().T
            return torch.cat((phases.sin(), phases.cos()), dim=-1)

    def forward(self, queries):
        cells = self.coordinate_encoder(self.coordinate_features())
        return self.query(queries) @ cells.T
