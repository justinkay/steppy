import math
from dataclasses import dataclass

import torch
import torch.nn as nn
import torch.nn.functional as F


_POSITIVE_EPS = 1e-4
_LENGTH_PARAMETERS = {
    "gamma": 2,
    "weibull": 2,
    "exponential": 1,
    "lognormal": 2,
}
_TURN_PARAMETERS = {
    "von_mises": 2,
    "wrapped_cauchy": 2,
    "uniform": 0,
}
_JOINT_PARAMETERS = {
    "gaussian": 5,
    "student_t": 6,
    "stay": 0,
}


def _subcell_coordinates(output_hw):
    height, width = output_hw
    north = (height - 1) / 2 - torch.arange(height, dtype=torch.float32)
    east = torch.arange(width, dtype=torch.float32) - (width - 1) / 2
    north, east = torch.meshgrid(north, east, indexing="ij")
    east_offsets = torch.tensor([-0.25, -0.25, 0.25, 0.25])
    north_offsets = torch.tensor([-0.25, 0.25, -0.25, 0.25])
    return (
        east[None] + east_offsets[:, None, None],
        north[None] + north_offsets[:, None, None],
    )


def _subcell_polar_coordinates(output_hw):
    subcell_east, subcell_north = _subcell_coordinates(output_hw)
    radius = torch.sqrt(subcell_east.square() + subcell_north.square())
    return radius, radius.log(), torch.atan2(subcell_east, subcell_north)


@dataclass(frozen=True)
class MovementFilterGroup:
    kind: str
    count: int
    length_distribution: str | None = None
    turn_distribution: str | None = None

    @property
    def name(self):
        if self.kind == "polar":
            return f"{self.length_distribution}/{self.turn_distribution}"
        return self.kind

    @property
    def num_distribution_parameters(self):
        if self.kind == "polar":
            return (
                _LENGTH_PARAMETERS[self.length_distribution]
                + _TURN_PARAMETERS[self.turn_distribution]
            )
        return _JOINT_PARAMETERS[self.kind]


def parse_movement_filter_bank(specifications):
    if isinstance(specifications, str):
        specifications = [specifications]
    groups = []
    for specification in specifications:
        try:
            name, count_text = specification.rsplit("=", 1)
            count = int(count_text)
        except (AttributeError, TypeError, ValueError):
            raise ValueError(
                f"Invalid movement filter specification: {specification!r}"
            ) from None
        name = name.strip()
        if count < 1:
            raise ValueError("movement filter counts must be positive")
        if "/" in name:
            parts = name.split("/")
            if (
                len(parts) != 2
                or parts[0] not in _LENGTH_PARAMETERS
                or parts[1] not in _TURN_PARAMETERS
            ):
                raise ValueError(f"Unknown movement filter: {name}")
            groups.append(
                MovementFilterGroup(
                    "polar",
                    count,
                    length_distribution=parts[0],
                    turn_distribution=parts[1],
                )
            )
        elif name in _JOINT_PARAMETERS:
            groups.append(MovementFilterGroup(name, count))
        else:
            raise ValueError(f"Unknown movement filter: {name}")
    if not groups:
        raise ValueError("movement filter bank must not be empty")
    return tuple(groups)


def build_decoder(
    decoder_type,           # {linear, movement, categorical_movement, unet}
    d_model,                # model hidden dim
    output_hw,              # e.g. (101,101)
    *,
    classifier_weight=None, # for decoder_type='linear' only, if weight sharing with encoder
    input_channels=None,    # for decoder_type='unet' only
    num_filters=4,          # for categorical_movement only
    movement_filter_bank=("gamma/von_mises=4",),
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
            filter_bank=movement_filter_bank,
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
    """Predict next-step as a configurable mixture of movement kernels."""
    requires_spatial_features = False

    def __init__(
        self,
        d_model,
        output_hw,
        filter_bank=("gamma/von_mises=4",),
        *,
        length_units="pixels",
        length_parameterization="softplus",
        initial_meters_per_pixel=1.0,
    ):
        super().__init__()
        self.output_hw = tuple(output_hw)
        self.filter_bank = parse_movement_filter_bank(filter_bank)
        self.num_filters = sum(group.count for group in self.filter_bank)
        self.length_units = str(length_units)
        self.length_parameterization = str(length_parameterization)
        if self.length_units not in ("pixels", "meters"):
            raise ValueError(f"Unknown length units: {self.length_units}")
        if self.length_parameterization not in ("softplus", "log-mean"):
            raise ValueError(
                f"Unknown length parameterization: {self.length_parameterization}"
            )

        num_outputs = sum(
            group.count * (1 + group.num_distribution_parameters)
            for group in self.filter_bank
        )
        self.parameter_head = nn.Linear(d_model, num_outputs)

        height, width = self.output_hw
        subcell_east, subcell_north = _subcell_coordinates(self.output_hw)
        subcell_radius = torch.sqrt(subcell_east.square() + subcell_north.square())
        subcell_bearing = torch.atan2(subcell_east, subcell_north)
        self.register_buffer(
            "subcell_east",
            subcell_east,
            persistent=False,
        )
        self.register_buffer(
            "subcell_north",
            subcell_north,
            persistent=False,
        )
        self.register_buffer(
            "subcell_log_radius",
            subcell_radius.log(),
            persistent=False,
        )
        self.register_buffer(
            "subcell_bearing",
            subcell_bearing,
            persistent=False,
        )

        num_continuous = sum(
            group.count for group in self.filter_bank if group.kind != "stay"
        )
        if num_continuous == 1:
            mean_lengths = torch.ones(1)
        elif num_continuous:
            max_mean = (min(height, width) - 1) / 4
            mean_lengths = torch.logspace(
                0,
                math.log10(max_mean),
                num_continuous,
            )
        else:
            mean_lengths = torch.empty(0)
        if self.length_units == "meters":
            mean_lengths *= float(initial_meters_per_pixel)

        def inverse_softplus(value):
            return value + math.log(-math.expm1(-value))

        bias = []
        mean_index = 0
        for group in self.filter_bank:
            for _ in range(group.count):
                values = [0.0]
                if group.kind == "stay":
                    bias.extend(values)
                    continue
                mean = float(mean_lengths[mean_index])
                mean_index += 1
                if group.kind == "polar":
                    mean_bias = (
                        inverse_softplus(mean - _POSITIVE_EPS)
                        if self.length_parameterization == "softplus"
                        else math.log(mean)
                    )
                    values.append(mean_bias)
                    if group.length_distribution in ("gamma", "weibull"):
                        values.append(inverse_softplus(2.0 - _POSITIVE_EPS))
                    elif group.length_distribution == "lognormal":
                        values.append(inverse_softplus(0.5 - _POSITIVE_EPS))
                    if group.turn_distribution == "von_mises":
                        values.extend([0.0, inverse_softplus(1.0)])
                    elif group.turn_distribution == "wrapped_cauchy":
                        values.extend([0.0, 0.0])
                else:
                    scale = mean / 2
                    values.extend(
                        [
                            mean,
                            0.0,
                            inverse_softplus(scale - _POSITIVE_EPS),
                            0.0,
                            inverse_softplus(scale - _POSITIVE_EPS),
                        ]
                    )
                    if group.kind == "student_t":
                        values.append(inverse_softplus(3.0))
                bias.extend(values)
        nn.init.normal_(self.parameter_head.weight, std=0.01)
        with torch.no_grad():
            self.parameter_head.bias.copy_(torch.tensor(bias))

    def _log_mean(self, raw_mean):
        if self.length_parameterization == "softplus":
            return (F.softplus(raw_mean) + _POSITIVE_EPS).log()
        return raw_mean

    def _length_log_prob(self, distribution, raw, log_radius):
        log_mean = self._log_mean(raw[..., 0])[..., None, None, None]
        if distribution == "gamma":
            shape = (F.softplus(raw[..., 1]) + _POSITIVE_EPS)[
                ..., None, None, None
            ]
            log_rate = shape.log() - log_mean
            return (
                shape * log_rate
                - torch.lgamma(shape)
                + (shape - 1) * log_radius
                - (log_rate + log_radius).exp()
            )
        if distribution == "weibull":
            shape = (F.softplus(raw[..., 1]) + _POSITIVE_EPS)[
                ..., None, None, None
            ]
            log_scale = log_mean - torch.lgamma(1 + shape.reciprocal())
            log_scaled_radius = log_radius - log_scale
            return (
                shape.log()
                - log_scale
                + (shape - 1) * log_scaled_radius
                - (shape * log_scaled_radius).exp()
            )
        if distribution == "exponential":
            return -log_mean - (log_radius - log_mean).exp()
        sigma = (F.softplus(raw[..., 1]) + _POSITIVE_EPS)[
            ..., None, None, None
        ]
        location = log_mean - sigma.square() / 2
        return (
            -log_radius
            - sigma.log()
            - 0.5 * math.log(2 * math.pi)
            - 0.5 * ((log_radius - location) / sigma).square()
        )

    def _turn_log_prob(self, distribution, raw, bearing, start_bearing):
        if distribution == "uniform":
            return bearing.new_full(
                (raw.shape[0], raw.shape[1], *bearing.shape[1:]),
                -math.log(2 * math.pi),
            )
        mean_turn = raw[..., 0]
        direction = (start_bearing[:, None] + mean_turn)[..., None, None, None]
        delta = bearing[:, None] - direction
        if distribution == "von_mises":
            concentration = F.softplus(raw[..., 1])[..., None, None, None]
            log_i0 = (
                torch.special.i0e(concentration).log() + concentration.abs()
            )
            return (
                concentration * delta.cos()
                - math.log(2 * math.pi)
                - log_i0
            )
        rho = ((1 - _POSITIVE_EPS) * raw[..., 1].sigmoid())[
            ..., None, None, None
        ]
        denominator = (1 - rho).square() + 2 * rho * (1 - delta.cos())
        return (
            torch.log1p(-rho.square())
            - math.log(2 * math.pi)
            - denominator.log()
        )

    def _joint_log_prob(
        self,
        distribution,
        raw,
        east,
        north,
        start_bearing,
    ):
        sine = start_bearing.sin()[:, None, None, None]
        cosine = start_bearing.cos()[:, None, None, None]
        forward = east * sine + north * cosine
        lateral = east * cosine - north * sine
        centered_forward = forward[:, None] - raw[..., 0, None, None, None]
        centered_lateral = lateral[:, None] - raw[..., 1, None, None, None]
        diagonal_1 = (F.softplus(raw[..., 2]) + _POSITIVE_EPS)[
            ..., None, None, None
        ]
        lower_21 = raw[..., 3, None, None, None]
        diagonal_2 = (F.softplus(raw[..., 4]) + _POSITIVE_EPS)[
            ..., None, None, None
        ]
        standardized_1 = centered_forward / diagonal_1
        standardized_2 = (
            centered_lateral - lower_21 * standardized_1
        ) / diagonal_2
        squared_distance = standardized_1.square() + standardized_2.square()
        log_determinant = diagonal_1.log() + diagonal_2.log()
        if distribution == "gaussian":
            return (
                -math.log(2 * math.pi)
                - log_determinant
                - squared_distance / 2
            )
        degrees_of_freedom = (2 + F.softplus(raw[..., 5]))[
            ..., None, None, None
        ]
        return (
            torch.lgamma((degrees_of_freedom + 2) / 2)
            - torch.lgamma(degrees_of_freedom / 2)
            - torch.log(degrees_of_freedom * math.pi)
            - log_determinant
            - (degrees_of_freedom + 2)
            / 2
            * torch.log1p(squared_distance / degrees_of_freedom)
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
            start_bearing = torch.atan2(
                movement_features[..., 0].float(),
                movement_features[..., 1].float(),
            )
            num_rows = query_hidden.shape[0]
            east = self.subcell_east[None]
            north = self.subcell_north[None]
            log_radius = self.subcell_log_radius[None]
            bearing = self.subcell_bearing[None]
            log_cell_area = logits.new_zeros(1, 1, 1, 1)
            if self.length_units == "meters":
                if features.log_meters_per_pixel is None:
                    raise ValueError(
                        "meter-space movement decoding requires meters per pixel"
                    )
                log_meters_per_pixel = features.log_meters_per_pixel.float().reshape(
                    -1, 1, 1, 1
                )
                scale = log_meters_per_pixel.exp()
                east = east * scale
                north = north * scale
                log_radius = log_radius + log_meters_per_pixel
                log_cell_area = 2 * log_meters_per_pixel

            log_cells = None
            component_log_probs = []
            target_log_probs = []
            effective_mixture_logits = []
            offset = 0
            for group in self.filter_bank:
                component_size = 1 + group.num_distribution_parameters
                group_size = group.count * component_size
                raw = logits[:, offset : offset + group_size].reshape(
                    num_rows,
                    group.count,
                    component_size,
                )
                offset += group_size
                mixture_logits = raw[..., 0]
                parameters = raw[..., 1:]
                if group.kind == "polar":
                    length_size = _LENGTH_PARAMETERS[group.length_distribution]
                    log_density = self._length_log_prob(
                        group.length_distribution,
                        parameters[..., :length_size],
                        log_radius[:, None],
                    )
                    log_density += self._turn_log_prob(
                        group.turn_distribution,
                        parameters[..., length_size:],
                        bearing,
                        start_bearing,
                    ) - log_radius[:, None]
                    group_log_cells = (
                        torch.logsumexp(log_density, dim=2)
                        - math.log(4)
                        + log_cell_area
                    )
                elif group.kind == "stay":
                    group_log_cells = logits.new_full(
                        (num_rows, group.count, *self.output_hw),
                        -torch.inf,
                    )
                    group_log_cells[
                        :,
                        :,
                        self.output_hw[0] // 2,
                        self.output_hw[1] // 2,
                    ] = 0
                else:
                    log_density = self._joint_log_prob(
                        group.kind,
                        parameters,
                        east,
                        north,
                        start_bearing,
                    )
                    group_log_cells = (
                        torch.logsumexp(log_density, dim=2)
                        - math.log(4)
                        + log_cell_area
                    )

                if component_targets is None:
                    if group.kind == "stay":
                        group_mixture = group_log_cells[:, 0] + torch.logsumexp(
                            mixture_logits,
                            dim=1,
                        )[:, None, None]
                    else:
                        group_mixture = torch.logsumexp(
                            mixture_logits[..., None, None] + group_log_cells,
                            dim=1,
                        )
                    log_cells = (
                        group_mixture
                        if log_cells is None
                        else torch.logaddexp(log_cells, group_mixture)
                    )
                if return_components or component_targets is not None:
                    flat_group_cells = group_log_cells.flatten(2)
                    log_mass = torch.logsumexp(flat_group_cells, dim=2)
                    effective_mixture_logits.append(mixture_logits + log_mass)
                    if component_targets is not None:
                        target_log_probs.append(
                            flat_group_cells.gather(
                                2,
                                component_targets[:, None, None].expand(
                                    -1,
                                    group.count,
                                    1,
                                ),
                            ).squeeze(2)
                            - log_mass
                        )
                    else:
                        component_log_probs.append(
                            flat_group_cells - log_mass[..., None]
                        )

            if component_targets is not None:
                return (
                    torch.cat(target_log_probs, dim=1),
                    F.log_softmax(
                        torch.cat(effective_mixture_logits, dim=1),
                        dim=1,
                    ),
                )
            heatmaps = F.log_softmax(log_cells.flatten(1), dim=1).reshape(
                -1, 1, *self.output_hw
            )
            if return_components:
                return (
                    heatmaps,
                    torch.cat(component_log_probs, dim=1),
                    F.log_softmax(
                        torch.cat(effective_mixture_logits, dim=1),
                        dim=1,
                    ),
                )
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
