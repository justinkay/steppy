import torch
import torch.nn as nn
import torch.nn.functional as F


class LinearCellDecoder(nn.Module):
    def __init__(self, d_model, output_hw):
        super().__init__()
        self.output_hw = tuple(output_hw)
        self.classifier = nn.Linear(d_model, self.output_hw[0] * self.output_hw[1])

    def forward(self, query_hidden):
        logits = self.classifier(query_hidden)
        return logits.reshape(query_hidden.shape[0], 1, *self.output_hw)


class _ConditionedResidualBlock(nn.Module):
    def __init__(self, channels, d_model):
        super().__init__()
        self.norm1 = nn.GroupNorm(32, channels)
        self.film = nn.Linear(d_model, 2 * channels)
        self.conv1 = nn.Conv2d(channels, channels, kernel_size=3, padding=1)
        self.norm2 = nn.GroupNorm(32, channels)
        self.conv2 = nn.Conv2d(channels, channels, kernel_size=3, padding=1)

    def forward(self, x, query_hidden):
        residual = x
        gamma, beta = self.film(query_hidden).chunk(2, dim=-1)
        x = self.norm1(x)
        x = (1 + gamma[:, :, None, None]) * x + beta[:, :, None, None]
        x = self.conv1(F.gelu(x))
        x = self.conv2(F.gelu(self.norm2(x)))
        return residual + x


class _DecoderStage(nn.Module):
    def __init__(self, in_channels, out_channels, skip_channels, d_model):
        super().__init__()
        self.feature_projection = nn.Conv2d(in_channels, out_channels, kernel_size=1)
        self.skip_projection = (
            nn.Conv2d(skip_channels, out_channels, kernel_size=1)
            if skip_channels
            else None
        )
        self.coordinate_projection = nn.Conv2d(2, out_channels, kernel_size=1)
        self.residual = _ConditionedResidualBlock(out_channels, d_model)

    def forward(self, x, query_hidden, coordinates, skip=None):
        if x.shape[-2:] != coordinates.shape[-2:]:
            x = F.interpolate(
                x,
                size=coordinates.shape[-2:],
                mode="bilinear",
                align_corners=False,
            )
        x = self.feature_projection(x) + self.coordinate_projection(coordinates)
        if skip is not None:
            x = x + self.skip_projection(skip)
        return self.residual(x, query_hidden)


class QueryConditionedUNetDecoder(nn.Module):
    def __init__(self, d_model, input_channels, output_hw):
        super().__init__()
        self.output_hw = tuple(output_hw)
        self.bottleneck = _DecoderStage(d_model, 256, 0, d_model)
        self.stage_13 = _DecoderStage(256, 256, 256, d_model)
        self.stage_26 = _DecoderStage(256, 128, 128, d_model)
        self.stage_51 = _DecoderStage(128, 64, 64, d_model)
        self.stage_101 = _DecoderStage(64, 32, input_channels, d_model)
        self.output = nn.Conv2d(32, 1, kernel_size=1)

        north = torch.linspace(1, -1, self.output_hw[0])
        east = torch.linspace(-1, 1, self.output_hw[1])
        north, east = torch.meshgrid(north, east, indexing="ij")
        self.register_buffer(
            "coordinate_grid",
            torch.stack((east, north))[None],
            persistent=False,
        )

    def _coordinates(self, size):
        if tuple(size) == self.output_hw:
            return self.coordinate_grid
        return F.interpolate(
            self.coordinate_grid,
            size=size,
            mode="bilinear",
            align_corners=True,
        )

    def forward(self, image_hidden, query_hidden, image_skips, image):
        skip_2x, skip_4x, skip_8x = image_skips
        x = self.bottleneck(
            image_hidden,
            query_hidden,
            self._coordinates(image_hidden.shape[-2:]),
        )
        x = self.stage_13(
            x, query_hidden, self._coordinates(skip_8x.shape[-2:]), skip_8x
        )
        x = self.stage_26(
            x, query_hidden, self._coordinates(skip_4x.shape[-2:]), skip_4x
        )
        x = self.stage_51(
            x, query_hidden, self._coordinates(skip_2x.shape[-2:]), skip_2x
        )
        x = self.stage_101(x, query_hidden, self.coordinate_grid, image)
        return self.output(x)
