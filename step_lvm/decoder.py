import math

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


class MovementKernelDecoder(nn.Module):
    def __init__(self, d_model, output_hw, num_filters=4):
        super().__init__()
        self.output_hw = tuple(output_hw)
        self.num_filters = int(num_filters)
        self.parameter_head = nn.Linear(d_model, 5 * self.num_filters)

        height, width = self.output_hw
        north = (height - 1) / 2 - torch.arange(height, dtype=torch.float32)
        east = torch.arange(width, dtype=torch.float32) - (width - 1) / 2
        north, east = torch.meshgrid(north, east, indexing="ij")
        east_offsets = torch.tensor([-0.25, -0.25, 0.25, 0.25])
        north_offsets = torch.tensor([-0.25, 0.25, -0.25, 0.25])
        subcell_east = east[None] + east_offsets[:, None, None]
        subcell_north = north[None] + north_offsets[:, None, None]
        self.register_buffer(
            "subcell_radius",
            torch.sqrt(subcell_east.square() + subcell_north.square()),
            persistent=False,
        )
        self.register_buffer(
            "subcell_bearing",
            torch.atan2(subcell_east, subcell_north),
            persistent=False,
        )

        if self.num_filters == 1:
            mean_lengths = torch.ones(1)
        else:
            max_mean = (min(height, width) - 1) / 4
            mean_lengths = torch.logspace(
                0,
                math.log10(max_mean),
                self.num_filters,
            )
        bias = torch.stack(
            [
                torch.zeros(self.num_filters),
                torch.log(torch.expm1(mean_lengths - 1e-4)),
                torch.full(
                    (self.num_filters,),
                    math.log(math.expm1(2.0 - 1e-4)),
                ),
                torch.zeros(self.num_filters),
                torch.full(
                    (self.num_filters,),
                    math.log(math.expm1(1.0)),
                ),
            ],
            dim=1,
        )
        nn.init.normal_(self.parameter_head.weight, std=0.01)
        with torch.no_grad():
            self.parameter_head.bias.copy_(bias.flatten())

    def _transform_parameters(self, query_hidden):
        raw = self.parameter_head(query_hidden.float()).reshape(
            -1,
            self.num_filters,
            5,
        )
        return (
            F.log_softmax(raw[..., 0], dim=-1),
            F.softplus(raw[..., 1]) + 1e-4,
            F.softplus(raw[..., 2]) + 1e-4,
            raw[..., 3],
            F.softplus(raw[..., 4]),
        )

    def forward(self, query_hidden, movement_features):
        with torch.autocast(
            device_type=query_hidden.device.type,
            enabled=False,
        ):
            (
                log_mixture,
                gamma_mean,
                gamma_shape,
                mean_turn,
                concentration,
            ) = self._transform_parameters(query_hidden.float())
            start_bearing = torch.atan2(
                movement_features[..., 0].float(),
                movement_features[..., 1].float(),
            )

            radius = self.subcell_radius[None, None]
            bearing = self.subcell_bearing[None, None]
            scale = gamma_mean / gamma_shape
            shape = gamma_shape[..., None, None, None]
            scale = scale[..., None, None, None]
            log_radius = radius.log()
            log_gamma = (
                (shape - 1) * log_radius
                - radius / scale
                - torch.lgamma(shape)
                - shape * scale.log()
            )

            turn = (
                bearing
                - start_bearing[:, None, None, None, None]
                - mean_turn[..., None, None, None]
            )
            concentration = concentration[..., None, None, None]
            log_i0 = (
                torch.special.i0e(concentration).log()
                + concentration.abs()
            )
            log_von_mises = (
                concentration * turn.cos()
                - math.log(2 * math.pi)
                - log_i0
            )
            log_density = log_gamma + log_von_mises - log_radius
            log_subcells = torch.logsumexp(
                log_mixture[..., None, None, None] + log_density,
                dim=1,
            )
            log_cells = (
                torch.logsumexp(log_subcells, dim=1)
                - math.log(4)
            )
            log_cells = log_cells - torch.logsumexp(
                log_cells.flatten(1),
                dim=1,
            )[:, None, None]
            return log_cells[:, None]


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
