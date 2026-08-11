import math
from dataclasses import dataclass

import torch
import torch.nn as nn
import torch.nn.functional as F


def _subcell_polar_coordinates(output_hw):
    height, width = output_hw
    north = (height - 1) / 2 - torch.arange(height, dtype=torch.float32)
    east = torch.arange(width, dtype=torch.float32) - (width - 1) / 2
    north, east = torch.meshgrid(north, east, indexing="ij")
    east_offsets = torch.tensor([-0.25, -0.25, 0.25, 0.25])
    north_offsets = torch.tensor([-0.25, 0.25, -0.25, 0.25])
    subcell_east = east[None] + east_offsets[:, None, None]
    subcell_north = north[None] + north_offsets[:, None, None]
    radius = torch.sqrt(subcell_east.square() + subcell_north.square())
    return radius, radius.log(), torch.atan2(subcell_east, subcell_north)


def build_decoder(
    decoder_type,           # {linear, movement, categorical_movement, unet}
    d_model,                # model hidden dim
    output_hw,              # e.g. (101,101)
    *,
    classifier_weight=None, # for decoder_type='linear' only, if weight sharing with encoder
    input_channels=None,    # for decoder_type='unet' only
    num_filters=4,          # for movement decoders only
    movement_length_units="pixels",
    movement_length_parameterization="softplus",
    movement_initial_meters_per_pixel=1.0,
):
    if decoder_type == "linear":
        return LinearCellDecoder(
            d_model, output_hw, classifier_weight=classifier_weight
        )
    if decoder_type == "movement":
        return MovementKernelDecoder(
            d_model,
            output_hw,
            num_filters=num_filters,
            length_units=movement_length_units,
            length_parameterization=movement_length_parameterization,
            initial_meters_per_pixel=movement_initial_meters_per_pixel,
        )
    if decoder_type == "categorical_movement":
        return CategoricalMovementDecoder(
            d_model, output_hw, num_filters=num_filters
        )
    if decoder_type == "unet":
        return ViTCQueryConditionedUNetDecoder(d_model, input_channels, output_hw)
    raise ValueError(f"Unknown decoder: {decoder_type}")


@dataclass
class DecoderFeatures:
    query_hidden: torch.Tensor
    movement_features: torch.Tensor | None = None
    log_meters_per_pixel: torch.Tensor | None = None
    image_hidden: torch.Tensor | None = None
    spatial_skips: tuple[torch.Tensor, torch.Tensor, torch.Tensor] | None = None
    input_image: torch.Tensor | None = None


class LinearCellDecoder(nn.Module):
    """
    Treat every output cell (in e.g. a 101x101 array) as an independent output.
    """
    requires_spatial_features = False

    def __init__(
        self,
        d_model,
        output_hw,
        classifier_weight: nn.Parameter | None = None,
    ):
        """
        Args:
            d_model: hidden dim of model/encoder
            output_hw: logits output size (e.g. (101,101))
        """
        super().__init__()
        self.output_hw = tuple(output_hw)
        self.classifier = nn.Linear(d_model, self.output_hw[0] * self.output_hw[1])
        if classifier_weight is not None:
            with torch.no_grad():
                classifier_weight.copy_(self.classifier.weight)
            self.classifier.weight = classifier_weight

    def forward(self, features: DecoderFeatures) -> torch.Tensor:
        query_hidden = features.query_hidden
        logits = self.classifier(query_hidden)
        return logits.reshape(query_hidden.shape[0], 1, *self.output_hw)


class MovementKernelDecoder(nn.Module):
    """
    Predict next-step as a mixture of k gamma/von-mises distributions.
    """
    requires_spatial_features = False

    def __init__(
        self,
        d_model,
        output_hw,
        num_filters=4,
        *,
        length_units="pixels",
        length_parameterization="softplus",
        initial_meters_per_pixel=1.0,
    ):
        """
        Args:
            d_model: hidden dim of model/encoder
            output_hw: logits output size (e.g. (101,101))
        """
        super().__init__()
        self.output_hw = tuple(output_hw)
        self.num_filters = int(num_filters)
        self.length_units = str(length_units)
        self.length_parameterization = str(length_parameterization)
        if self.num_filters < 1:
            raise ValueError("num_filters must be positive")
        if self.length_units not in ("pixels", "meters"):
            raise ValueError(f"Unknown length units: {self.length_units}")
        if self.length_parameterization not in ("softplus", "log-mean"):
            raise ValueError(
                f"Unknown length parameterization: {self.length_parameterization}"
            )

        # 5 params per gamma/vonmises filter:
        # (mixture weight, gamma mean, gamma shape, von mises mean, von mises concentration)
        self.parameter_head = nn.Linear(d_model, 5 * self.num_filters) 

        height, width = self.output_hw
        subcell_radius, subcell_log_radius, subcell_bearing = (
            _subcell_polar_coordinates(self.output_hw)
        )
        self.register_buffer(
            "subcell_radius",
            subcell_radius,
            persistent=False,
        )
        self.register_buffer(
            "subcell_log_radius",
            subcell_log_radius,
            persistent=False,
        )
        self.register_buffer(
            "subcell_bearing",
            subcell_bearing,
            persistent=False,
        )

        # initialize filters with step lengths logarithmically spaced on the grid
        if self.num_filters == 1:
            mean_lengths = torch.ones(1)
        else:
            max_mean = (min(height, width) - 1) / 4
            mean_lengths = torch.logspace(
                0,
                math.log10(max_mean),
                self.num_filters,
            )
        if self.length_units == "meters":
            mean_lengths *= float(initial_meters_per_pixel)

        if self.length_parameterization == "softplus":
            mean_targets = mean_lengths - 1e-4
            mean_bias = mean_targets + torch.log(-torch.expm1(-mean_targets))
        else:
            mean_bias = mean_lengths.log()

        # initialize the bias for the different components of each filter to sensible priors
        bias = torch.stack(
            [
                torch.zeros(self.num_filters),                  # mixture weight - prior is uniform
                mean_bias,                                      # gamma mean
                torch.full(                                     # gamma shape = 2.0
                    (self.num_filters,),
                    math.log(math.expm1(2.0 - 1e-4)),
                ),
                torch.zeros(self.num_filters),                  # von mises direction - straight ahead
                torch.full(                                     # von mises concentration = 1.0
                    (self.num_filters,),
                    math.log(math.expm1(1.0)),
                ),
            ],
            dim=1,
        )
        nn.init.normal_(self.parameter_head.weight, std=0.01)
        with torch.no_grad():
            self.parameter_head.bias.copy_(bias.flatten())

    def _transform_parameters(self, logits):
        """
        Transform logits to filter (gamma/vonmises) parameter values.
        """
        raw = logits.reshape(
            -1,
            self.num_filters,
            5,
        )
        mean_parameter = raw[..., 1]
        if self.length_parameterization == "softplus":
            mean_parameter = F.softplus(mean_parameter) + 1e-4
        return (
            F.log_softmax(raw[..., 0], dim=-1),
            mean_parameter,
            F.softplus(raw[..., 2]) + 1e-4,
            raw[..., 3],
            F.softplus(raw[..., 4]),
        )

    def forward(
        self,
        features: DecoderFeatures,
        *,
        return_components=False,
        component_targets=None,
    ):
        query_hidden = features.query_hidden
        movement_features = features.movement_features
        with torch.autocast(
            device_type=query_hidden.device.type,
            enabled=False,
        ):
            logits = self.parameter_head(query_hidden.float())
            (
                log_mixture,
                mean_parameter,
                gamma_shape,
                mean_turn,
                concentration,
            ) = self._transform_parameters(logits)
            start_bearing = torch.atan2(
                movement_features[..., 0].float(),
                movement_features[..., 1].float(),
            )

            # filter values -> probability distribution over output grid
            radius = self.subcell_radius[None, None]
            log_radius = self.subcell_log_radius[None, None]
            bearing = self.subcell_bearing[None, None]
            if self.length_units == "meters":
                if features.log_meters_per_pixel is None:
                    raise ValueError(
                        "meter-space movement decoding requires meters per pixel"
                    )
                log_meters_per_pixel = (
                    features.log_meters_per_pixel.float().reshape(-1, 1, 1, 1, 1)
                )
                radius = radius * log_meters_per_pixel.exp()
                log_radius = log_radius + log_meters_per_pixel
            shape = gamma_shape[..., None, None, None]
            if self.length_parameterization == "softplus":
                rate = (gamma_shape / mean_parameter)[..., None, None, None]
                log_rate = rate.log()
                rate_radius = rate * radius
            else:
                log_rate = (
                    gamma_shape.log() - mean_parameter
                )[..., None, None, None]
                rate_radius = (log_rate + log_radius).exp()
            direction = (start_bearing[:, None] + mean_turn)[..., None, None, None]
            concentration = concentration[..., None, None, None]

            # don't use torch.distributions.VonMises - NaN gradient issue near 0
            log_i0 = (
                torch.special.i0e(concentration).log()
                + concentration.abs()
            )
            log_density = (
                shape * log_rate
                - torch.lgamma(shape)
                + (shape - 2.0) * log_radius
                - rate_radius
                + concentration * (bearing - direction).cos()
                - math.log(2 * math.pi)
                - log_i0
            )
            if return_components or component_targets is not None:
                component_log_cells = (
                    torch.logsumexp(log_density, dim=2)
                    - math.log(4)
                ).flatten(2)
                if component_targets is not None:
                    target_log_probs = component_log_cells.gather(
                        2,
                        component_targets[:, None, None].expand(
                            -1, self.num_filters, 1
                        ),
                    ).squeeze(2)
                    return (
                        target_log_probs
                        - torch.logsumexp(component_log_cells, dim=2),
                        log_mixture,
                    )
                component_log_probs = F.log_softmax(component_log_cells, dim=2)

            log_cells = (
                torch.logsumexp(
                    log_mixture[..., None, None, None] + log_density,
                    dim=(1, 2),
                )
                - math.log(4)
            )
            heatmaps = F.log_softmax(
                log_cells.flatten(1),
                dim=1,
            ).reshape(-1, 1, *self.output_hw)
            if return_components:
                return heatmaps, component_log_probs, log_mixture
            return heatmaps


class CategoricalMovementDecoder(nn.Module):
    """Predict a mixture of factorized categorical polar distributions."""

    requires_spatial_features = False

    def __init__(self, d_model, output_hw, num_filters=4):
        super().__init__()
        self.output_hw = tuple(output_hw)
        self.num_filters = int(num_filters)
        if self.num_filters < 1:
            raise ValueError("num_filters must be positive")

        height, width = self.output_hw
        max_radius_px = math.hypot(height / 2, width / 2)
        self.num_length_bins = math.ceil(max_radius_px) + 1
        self.num_turn_bins = math.ceil(2 * math.pi * max_radius_px)
        component_size = 1 + self.num_length_bins + self.num_turn_bins
        self.parameter_head = nn.Linear(
            d_model,
            self.num_filters * component_size,
        )

        radius, log_radius, bearing = _subcell_polar_coordinates(self.output_hw)
        length_low = radius.floor().long()
        length_fraction = radius - length_low
        self.register_buffer(
            "subcell_log_radius",
            log_radius,
            persistent=False,
        )
        self.register_buffer(
            "subcell_bearing",
            bearing,
            persistent=False,
        )
        self.register_buffer(
            "length_low",
            length_low,
            persistent=False,
        )
        self.register_buffer(
            "length_high",
            length_low + 1,
            persistent=False,
        )
        self.register_buffer(
            "length_log_fraction",
            length_fraction.log(),
            persistent=False,
        )
        self.register_buffer(
            "length_log_one_minus_fraction",
            torch.log1p(-length_fraction),
            persistent=False,
        )

    def _transform_logits(self, logits):
        component_size = 1 + self.num_length_bins + self.num_turn_bins
        raw = logits.reshape(-1, self.num_filters, component_size)
        length_end = 1 + self.num_length_bins
        return (
            F.log_softmax(raw[..., 0], dim=-1),
            F.log_softmax(raw[..., 1:length_end], dim=-1),
            F.log_softmax(raw[..., length_end:], dim=-1),
        )

    def forward(self, features: DecoderFeatures) -> torch.Tensor:
        query_hidden = features.query_hidden
        movement_features = features.movement_features
        with torch.autocast(
            device_type=query_hidden.device.type,
            enabled=False,
        ):
            logits = self.parameter_head(query_hidden.float())
            log_mixture, log_lengths, log_turns = self._transform_logits(logits)
            start_bearing = torch.atan2(
                movement_features[..., 0].float(),
                movement_features[..., 1].float(),
            )

            num_rows = query_hidden.shape[0]
            geometry_shape = self.length_low.shape
            length_low = log_lengths.gather(
                2,
                self.length_low.flatten()[None, None].expand(
                    num_rows,
                    self.num_filters,
                    -1,
                ),
            ).reshape(num_rows, self.num_filters, *geometry_shape)
            length_high = log_lengths.gather(
                2,
                self.length_high.flatten()[None, None].expand(
                    num_rows,
                    self.num_filters,
                    -1,
                ),
            ).reshape(num_rows, self.num_filters, *geometry_shape)
            log_length = torch.logaddexp(
                length_low + self.length_log_one_minus_fraction[None, None],
                length_high + self.length_log_fraction[None, None],
            )

            turn_position = torch.remainder(
                self.subcell_bearing[None]
                - start_bearing[:, None, None, None],
                2 * math.pi,
            ) * (self.num_turn_bins / (2 * math.pi))
            turn_floor = turn_position.floor()
            turn_fraction = turn_position - turn_floor
            turn_low_indices = turn_floor.long() % self.num_turn_bins
            turn_high_indices = (turn_low_indices + 1) % self.num_turn_bins
            turn_low = log_turns.gather(
                2,
                turn_low_indices.flatten(1)[:, None].expand(
                    -1,
                    self.num_filters,
                    -1,
                ),
            ).reshape(num_rows, self.num_filters, *geometry_shape)
            turn_high = log_turns.gather(
                2,
                turn_high_indices.flatten(1)[:, None].expand(
                    -1,
                    self.num_filters,
                    -1,
                ),
            ).reshape(num_rows, self.num_filters, *geometry_shape)
            log_turn = torch.logaddexp(
                turn_low + torch.log1p(-turn_fraction)[:, None],
                turn_high + turn_fraction.log()[:, None],
            )

            component_log_cells = torch.logsumexp(
                log_length
                + log_turn
                - self.subcell_log_radius[None, None],
                dim=2,
            ) - math.log(4)
            cell_logits = torch.logsumexp(
                log_mixture[..., None, None] + component_log_cells,
                dim=1,
            )
            return cell_logits[:, None]


class _ConditionedResidualBlock(nn.Module):
    def __init__(self, channels, d_model):
        super().__init__()
        self.norm1 = nn.GroupNorm(32, channels)
        self.film = nn.Linear(d_model, 2 * channels)
        self.conv1 = nn.Conv2d(channels, channels, kernel_size=3, padding=1)
        self.norm2 = nn.GroupNorm(32, channels)
        self.conv2 = nn.Conv2d(channels, channels, kernel_size=3, padding=1)
        nn.init.zeros_(self.conv2.weight)
        nn.init.zeros_(self.conv2.bias)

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


class ViTCQueryConditionedUNetDecoder(nn.Module):
    requires_spatial_features = True

    def __init__(self, d_model, input_channels, output_hw):
        super().__init__()
        self.output_hw = tuple(output_hw)
        self.bottleneck = _DecoderStage(d_model, 256, 0, d_model)
        self.stage_8x = _DecoderStage(256, 256, 256, d_model)
        self.stage_4x = _DecoderStage(256, 128, 128, d_model)
        self.stage_2x = _DecoderStage(128, 64, 64, d_model)
        self.stage_input = _DecoderStage(64, 32, input_channels, d_model)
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

    def forward(self, features: DecoderFeatures) -> torch.Tensor:
        image_hidden = features.image_hidden
        query_hidden = features.query_hidden
        image_skips = features.spatial_skips
        image = features.input_image
        skip_2x, skip_4x, skip_8x = image_skips
        x = self.bottleneck(
            image_hidden,
            query_hidden,
            self._coordinates(image_hidden.shape[-2:]),
        )
        x = self.stage_8x(
            x, query_hidden, self._coordinates(skip_8x.shape[-2:]), skip_8x
        )
        x = self.stage_4x(
            x, query_hidden, self._coordinates(skip_4x.shape[-2:]), skip_4x
        )
        x = self.stage_2x(
            x, query_hidden, self._coordinates(skip_2x.shape[-2:]), skip_2x
        )
        x = self.stage_input(x, query_hidden, self.coordinate_grid, image)
        return self.output(x)
